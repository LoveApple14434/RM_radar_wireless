"""RoboMaster 2026 radar wireless protocol.

Implements the air interface described in the RoboMaster 2026 competition rule
manual (section 5.6.6, "雷达解析电磁波", and appendix 1, "雷达信息波特性"):

* 2-GFSK, sample rate 1 MS/s, 52 samples/symbol, BT = 0.35
* 64-bit access code + 32-bit length header + 15-byte payload per air packet
* bit order is MSB-first for every section

The referee data frames inside the payload use the standard RoboMaster
variable-length frame format (SOF 0xA5, uint16 length, uint8 sequence, CRC8,
uint16 command id, payload, CRC16).  The frame stream is sliced into 15-byte
air payloads without any whitening or FEC.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Radio parameters from the rule manual (table 5-23 and appendix 1)
# ---------------------------------------------------------------------------

SAMPLE_RATE = 1_000_000
SPS = 52
BT = 0.35
SYMBOL_RATE = SAMPLE_RATE / SPS  # 19230.769... bit/s (2-GFSK: 1 bit/symbol)

INFO_SENSITIVITY = 1.5756
INFO_FREQUENCIES = {"red": 433_200_000, "blue": 433_920_000}
INFO_RF_BANDWIDTH = 540_000

# The rule table gives the frequency/sensitivity for the source and the
# jammer level.  "red" means the source is placed on the red radar base and
# broadcasts information about the blue team, and vice versa.
JAM_PROFILES = {
    "red": {
        1: {"center_freq": 432_200_000, "rf_bandwidth": 940_000, "sensitivity": 2.8323},
        2: {"center_freq": 432_500_000, "rf_bandwidth": 860_000, "sensitivity": 2.5809},
        3: {"center_freq": 432_800_000, "rf_bandwidth": 250_000, "sensitivity": 0.6646},
    },
    "blue": {
        1: {"center_freq": 434_920_000, "rf_bandwidth": 940_000, "sensitivity": 2.8323},
        2: {"center_freq": 434_620_000, "rf_bandwidth": 860_000, "sensitivity": 2.5809},
        3: {"center_freq": 434_320_000, "rf_bandwidth": 250_000, "sensitivity": 0.6646},
    },
}

AIR_PAYLOAD_LEN = 15
AIR_HEADER = struct.pack(">HH", AIR_PAYLOAD_LEN, AIR_PAYLOAD_LEN)
AIR_PACKET_LEN = 8 + 4 + AIR_PAYLOAD_LEN  # 27 bytes on air
AIR_PACKET_BITS = AIR_PACKET_LEN * 8  # 216 bits

INFO_ACCESS_CODE = bytes.fromhex("2F6F4C74B914492E")
JAM_ACCESS_CODE = bytes.fromhex("16E8D377151C712D")
ACCESS_CODES = {"info": INFO_ACCESS_CODE, "jam": JAM_ACCESS_CODE}

REF_SOF = 0xA5
ROUND_BYTES = 135  # 5 information frames, or 1 key frame + 120 random bytes

CMD_INFO_POSITION = 0x0A01
CMD_INFO_HP = 0x0A02
CMD_INFO_BULLET = 0x0A03
CMD_INFO_MACRO = 0x0A04
CMD_INFO_BUFF = 0x0A05
CMD_JAM_KEY = 0x0A06

POSITION_ORDER = ("hero", "engineer", "infantry_3", "infantry_4", "aerial", "sentry")
HP_ORDER = ("hero", "engineer", "infantry_3", "infantry_4", "reserved", "sentry")
BULLET_ORDER = ("hero", "infantry_3", "infantry_4", "aerial", "sentry")
BUFF_ORDER = ("hero", "engineer", "infantry_3", "infantry_4", "sentry")

CRC8_REFLECTED = "reflected"
CRC8_LEGACY = "legacy"
CRC8_AUTO = "auto"
DEFAULT_CRC8_MODE = CRC8_REFLECTED


# ---------------------------------------------------------------------------
# CRC helpers
# ---------------------------------------------------------------------------


def _reflect_bits(value: int, width: int) -> int:
    out = 0
    for bit in range(width):
        out = (out << 1) | ((value >> bit) & 1)
    return out


def crc8_dji(data: bytes, init: int = 0xFF) -> int:
    """CRC8 used by RoboMaster referee frames, MSB-first variant."""
    crc = init & 0xFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x31) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def crc8_dji_reflected(data: bytes, init: int = 0xFF) -> int:
    """Byte-reflected CRC8.  Official 2026 captures use this variant."""
    crc = init & 0xFF
    for byte in data:
        crc ^= _reflect_bits(byte, 8)
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x31) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return _reflect_bits(crc, 8)


def crc8_for_mode(data: bytes, mode: str = DEFAULT_CRC8_MODE, init: int = 0xFF) -> int:
    if mode == CRC8_REFLECTED:
        return crc8_dji_reflected(data, init)
    if mode == CRC8_LEGACY:
        return crc8_dji(data, init)
    raise ValueError(f"invalid CRC8 mode: {mode}")


def detect_crc8_mode(header: bytes, mode: str = CRC8_AUTO) -> Optional[str]:
    if len(header) != 5:
        return None
    expected = header[-1]
    if mode in (CRC8_AUTO, CRC8_REFLECTED) and crc8_dji_reflected(header[:4]) == expected:
        return CRC8_REFLECTED
    if mode in (CRC8_AUTO, CRC8_LEGACY) and crc8_dji(header[:4]) == expected:
        return CRC8_LEGACY
    return None


def crc16_dji(data: bytes, init: int = 0xFFFF) -> int:
    crc = init & 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x0001:
                crc = (crc >> 1) ^ 0x8408
            else:
                crc >>= 1
    return crc & 0xFFFF


# ---------------------------------------------------------------------------
# Referee frame format (the bytes carried inside the air payload stream)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RefereeFrame:
    seq: int
    cmd_id: int
    payload: bytes
    raw: bytes
    crc8_mode: str


def build_referee_frame(
    cmd_id: int,
    payload: bytes,
    seq: int,
    crc8_mode: str = DEFAULT_CRC8_MODE,
) -> bytes:
    header = bytearray(5)
    header[0] = REF_SOF
    struct.pack_into("<H", header, 1, len(payload))
    header[3] = seq & 0xFF
    header[4] = crc8_for_mode(bytes(header[:4]), mode=crc8_mode)

    frame = bytearray(5 + 2 + len(payload) + 2)
    frame[:5] = header
    struct.pack_into("<H", frame, 5, cmd_id)
    frame[7:7 + len(payload)] = payload
    struct.pack_into("<H", frame, len(frame) - 2, crc16_dji(bytes(frame[:-2])))
    return bytes(frame)


def parse_referee_frame(raw: bytes, crc8_mode: str = CRC8_AUTO) -> RefereeFrame:
    if len(raw) < 9 or raw[0] != REF_SOF:
        raise ValueError("invalid frame start")
    mode = detect_crc8_mode(raw[:5], mode=crc8_mode)
    if mode is None:
        raise ValueError("CRC8 mismatch")
    payload_len = struct.unpack_from("<H", raw, 1)[0]
    if len(raw) != 9 + payload_len:
        raise ValueError("frame length mismatch")
    expected_crc16 = struct.unpack_from("<H", raw, len(raw) - 2)[0]
    if crc16_dji(raw[:-2]) != expected_crc16:
        raise ValueError("CRC16 mismatch")
    cmd_id = struct.unpack_from("<H", raw, 5)[0]
    return RefereeFrame(
        seq=raw[3],
        cmd_id=cmd_id,
        payload=raw[7:-2],
        raw=bytes(raw),
        crc8_mode=mode,
    )


def scan_referee_frames(byte_stream: bytes, crc8_mode: str = CRC8_AUTO) -> List[RefereeFrame]:
    """Find all CRC-valid frames in a reassembled payload byte stream."""
    frames: List[RefereeFrame] = []
    cursor = 0
    while cursor + 9 <= len(byte_stream):
        sof = byte_stream.find(bytes([REF_SOF]), cursor)
        if sof < 0 or sof + 9 > len(byte_stream):
            break
        payload_len = struct.unpack_from("<H", byte_stream, sof + 1)[0]
        frame_len = 9 + payload_len
        if sof + frame_len > len(byte_stream):
            # The frame may continue in the next receive window.  Try later
            # SOF positions inside this window instead of dropping everything.
            cursor = sof + 1
            continue
        try:
            frame = parse_referee_frame(byte_stream[sof:sof + frame_len], crc8_mode)
        except ValueError:
            cursor = sof + 1
            continue
        frames.append(frame)
        cursor = sof + frame_len
    return frames


# ---------------------------------------------------------------------------
# Information-wave payloads (command IDs 0x0A01 - 0x0A06)
# ---------------------------------------------------------------------------


def _pair_payload(values: Mapping[str, Sequence[int]], order: Sequence[str]) -> bytes:
    out = bytearray()
    for name in order:
        pair = values.get(name, (0, 0))
        out += struct.pack("<HH", int(pair[0]), int(pair[1]))
    return bytes(out)


def _u16_payload(values: Mapping[str, int], order: Sequence[str]) -> bytes:
    return b"".join(struct.pack("<H", int(values.get(name, 0))) for name in order)


def _buff_payload(state: Mapping[str, object]) -> bytes:
    out = bytearray()
    buffs = state.get("buffs", {})
    for name in BUFF_ORDER:
        item = buffs.get(name, {}) if isinstance(buffs, dict) else {}
        out += struct.pack(
            "<BHBBH",
            int(item.get("heal_pct", 0)),
            int(item.get("cooling", 0)),
            int(item.get("defense_pct", 0)),
            int(item.get("negative_defense_pct", 0)),
            int(item.get("attack_pct", 0)),
        )
    out += struct.pack("<B", int(state.get("sentry_posture", 0)))
    return bytes(out)


def build_information_round(state: Mapping[str, object], seq_start: int = 0) -> bytes:
    """Build the five 0x0A01-0x0A05 frames that make one 135-byte round."""
    frames = [
        build_referee_frame(
            CMD_INFO_POSITION,
            _pair_payload(state["positions_cm"], POSITION_ORDER),
            seq_start + 0,
        ),
        build_referee_frame(
            CMD_INFO_HP,
            _u16_payload(state["hp"], HP_ORDER),
            seq_start + 1,
        ),
        build_referee_frame(
            CMD_INFO_BULLET,
            _u16_payload(state["bullet_allowance"], BULLET_ORDER),
            seq_start + 2,
        ),
        build_referee_frame(
            CMD_INFO_MACRO,
            struct.pack(
                "<HHI",
                int(state["coins_remaining"]),
                int(state["coins_total"]),
                int(state["occupancy_status_bits"]),
            ),
            seq_start + 3,
        ),
        build_referee_frame(CMD_INFO_BUFF, _buff_payload(state), seq_start + 4),
    ]
    stream = b"".join(frames)
    if len(stream) != ROUND_BYTES:
        raise AssertionError(f"information round must be {ROUND_BYTES} bytes, got {len(stream)}")
    return stream


def build_jamming_round(
    key: str,
    seq: int = 0,
    fill_seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> bytes:
    if len(key) != 6 or not key.isalnum():
        raise ValueError("jamming key must be exactly 6 ASCII letters/digits")
    frame = build_referee_frame(CMD_JAM_KEY, key.encode("ascii"), seq)
    if len(frame) != AIR_PAYLOAD_LEN:
        raise AssertionError("0x0A06 frame must be exactly 15 bytes")
    if rng is None:
        rng = np.random.default_rng(fill_seed)
    filler = rng.integers(0, 256, size=ROUND_BYTES - AIR_PAYLOAD_LEN, dtype=np.uint8).tobytes()
    return frame + filler


def decode_payload(cmd_id: int, payload: bytes) -> Dict[str, object]:
    if cmd_id == CMD_INFO_POSITION:
        values = struct.unpack("<" + "H" * 12, payload)
        return {
            name: {"x_cm": values[2 * i], "y_cm": values[2 * i + 1]}
            for i, name in enumerate(POSITION_ORDER)
        }
    if cmd_id == CMD_INFO_HP:
        values = struct.unpack("<" + "H" * 6, payload)
        return {name: values[i] for i, name in enumerate(HP_ORDER)}
    if cmd_id == CMD_INFO_BULLET:
        values = struct.unpack("<" + "H" * 5, payload)
        return {name: values[i] for i, name in enumerate(BULLET_ORDER)}
    if cmd_id == CMD_INFO_MACRO:
        remaining, total, bits = struct.unpack("<HHI", payload)
        return {
            "coins_remaining": remaining,
            "coins_total": total,
            "occupancy_status_bits": bits,
        }
    if cmd_id == CMD_INFO_BUFF:
        cursor = 0
        result: Dict[str, object] = {}
        for name in BUFF_ORDER:
            heal, cooling, defense, negative, attack = struct.unpack_from(
                "<BHBBH", payload, cursor
            )
            result[name] = {
                "heal_pct": heal,
                "cooling": cooling,
                "defense_pct": defense,
                "negative_defense_pct": negative,
                "attack_pct": attack,
            }
            cursor += 7
        result["sentry_posture"] = payload[cursor]
        return result
    if cmd_id == CMD_JAM_KEY:
        return {"jam_key": payload.decode("ascii", errors="replace")}
    return {"payload_hex": payload.hex(" ")}


# ---------------------------------------------------------------------------
# Air interface helpers
# ---------------------------------------------------------------------------


def profile_for(mode: str, side: str, level: int = 1) -> Dict[str, float]:
    side = side.lower()
    if side not in INFO_FREQUENCIES:
        raise ValueError("side must be 'red' or 'blue'")
    if mode == "info":
        return {
            "center_freq": float(INFO_FREQUENCIES[side]),
            "rf_bandwidth": float(INFO_RF_BANDWIDTH),
            "sensitivity": float(INFO_SENSITIVITY),
        }
    if mode == "jam":
        try:
            profile = JAM_PROFILES[side][int(level)]
        except KeyError as exc:
            raise ValueError("jam level must be 1, 2 or 3") from exc
        return {
            "center_freq": float(profile["center_freq"]),
            "rf_bandwidth": float(profile["rf_bandwidth"]),
            "sensitivity": float(profile["sensitivity"]),
        }
    raise ValueError("mode must be 'info' or 'jam'")


def _packets_to_air_bytes(payload_stream: bytes, access_code: bytes) -> bytes:
    if len(payload_stream) % AIR_PAYLOAD_LEN:
        raise ValueError("payload stream must be a multiple of 15 bytes")
    return b"".join(
        access_code + AIR_HEADER + payload_stream[i:i + AIR_PAYLOAD_LEN]
        for i in range(0, len(payload_stream), AIR_PAYLOAD_LEN)
    )


def _information_payload_stream(
    state: Mapping[str, object], rounds: int, seq_start: int
) -> bytes:
    return b"".join(
        build_information_round(state, seq_start + 5 * index)
        for index in range(rounds)
    )


def _jamming_payload_stream(
    key: str, rounds: int, seq_start: int, seed: int
) -> bytes:
    rng = np.random.default_rng(seed)
    return b"".join(
        build_jamming_round(key, seq_start + index, rng=rng)
        for index in range(rounds)
    )


def build_info_air_bits(
    state: Mapping[str, object],
    rounds: int,
    seq_start: int = 0,
    repeat: int = 1,
) -> np.ndarray:
    period = _information_payload_stream(state, rounds, seq_start)
    stream = period * int(repeat)
    air = _packets_to_air_bytes(stream, INFO_ACCESS_CODE)
    return np.unpackbits(np.frombuffer(air, dtype=np.uint8))


def build_jam_air_bits(
    key: str,
    rounds: int,
    seq_start: int = 0,
    seed: int = 0,
    repeat: int = 1,
) -> np.ndarray:
    period = _jamming_payload_stream(key, rounds, seq_start, seed)
    stream = period * int(repeat)
    air = _packets_to_air_bytes(stream, JAM_ACCESS_CODE)
    return np.unpackbits(np.frombuffer(air, dtype=np.uint8))


# ---------------------------------------------------------------------------
# Default simulation state
# ---------------------------------------------------------------------------


def default_state() -> Dict[str, object]:
    return {
        "positions_cm": {
            "hero": [212, 876],
            "engineer": [161, 630],
            "infantry_3": [400, 900],
            "infantry_4": [346, 678],
            "aerial": [160, 1332],
            "sentry": [398, 806],
        },
        "hp": {
            "hero": 750,
            "engineer": 1000,
            "infantry_3": 500,
            "infantry_4": 500,
            "reserved": 0,
            "sentry": 800,
        },
        "bullet_allowance": {
            "hero": 0,
            "infantry_3": 0,
            "infantry_4": 0,
            "aerial": 750,
            "sentry": 300,
        },
        "coins_remaining": 0,
        "coins_total": 0,
        "occupancy_status_bits": 0x0100,
        "buffs": {
            "hero": {"heal_pct": 0, "cooling": 80, "defense_pct": 0, "negative_defense_pct": 0, "attack_pct": 0},
            "engineer": {"heal_pct": 0, "cooling": 0, "defense_pct": 0, "negative_defense_pct": 0, "attack_pct": 0},
            "infantry_3": {"heal_pct": 0, "cooling": 0, "defense_pct": 0, "negative_defense_pct": 0, "attack_pct": 0},
            "infantry_4": {"heal_pct": 0, "cooling": 95, "defense_pct": 0, "negative_defense_pct": 0, "attack_pct": 0},
            "sentry": {"heal_pct": 0, "cooling": 70, "defense_pct": 0, "negative_defense_pct": 0, "attack_pct": 0},
        },
        "sentry_posture": 3,
    }


def load_state(path: Optional[str] = None) -> Dict[str, object]:
    state = default_state()
    if path:
        with Path(path).open("r", encoding="utf-8") as handle:
            user_state = json.load(handle)
        _merge_state(state, user_state)
    return state


def _merge_state(base: Dict[str, object], override: Mapping[str, object]) -> None:
    for key, value in override.items():
        current = base.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            _merge_state(current, value)  # type: ignore[arg-type]
        else:
            base[key] = value


def iter_frame_summaries(frames: Iterable[RefereeFrame]) -> List[Dict[str, object]]:
    summaries: List[Dict[str, object]] = []
    for frame in frames:
        summaries.append(
            {
                "seq": frame.seq,
                "cmd_id": f"0x{frame.cmd_id:04X}",
                "payload_len": len(frame.payload),
                "crc8_mode": frame.crc8_mode,
                "decoded": decode_payload(frame.cmd_id, frame.payload),
            }
        )
    return summaries
