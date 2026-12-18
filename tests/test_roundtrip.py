#!/usr/bin/env python3
"""Offline protocol and modem round-trip tests (no SDR required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rm_wireless.modem import (  # noqa: E402
    build_info_waveform,
    build_jam_waveform,
    decode_iq_chunk,
)
from rm_wireless.protocol import (  # noqa: E402
    CMD_INFO_POSITION,
    CMD_JAM_KEY,
    build_information_round,
    crc8_dji,
    crc8_dji_reflected,
    decode_payload,
    load_state,
    parse_referee_frame,
)


class ProtocolTest(unittest.TestCase):
    def test_crc8_variant_from_official_capture(self) -> None:
        header = bytes.fromhex("a5 06 00 21 6f")
        self.assertEqual(crc8_dji_reflected(header[:4]), header[4])
        self.assertNotEqual(crc8_dji(header[:4]), header[4])

    def test_information_round_size(self) -> None:
        state = load_state()
        round_bytes = build_information_round(state, seq_start=0)
        self.assertEqual(len(round_bytes), 135)
        self.assertEqual(len(round_bytes) / 15, 9)  # nine air packets per round

    def test_frame_roundtrip(self) -> None:
        state = load_state()
        round_bytes = build_information_round(state, seq_start=41)
        # The first frame starts at byte 0 and is 33 bytes long.
        frame = parse_referee_frame(round_bytes[:33])
        self.assertEqual(frame.seq, 41)
        self.assertEqual(frame.cmd_id, CMD_INFO_POSITION)
        decoded = decode_payload(frame.cmd_id, frame.payload)
        self.assertEqual(decoded["hero"], {"x_cm": 212, "y_cm": 876})


class ModemTest(unittest.TestCase):
    def test_information_wave_roundtrip(self) -> None:
        state = load_state()
        wave = build_info_waveform(state, "red", rounds=4, crop_edges=True)
        self.assertEqual(len(wave), 4 * 9 * 216 * 52)
        result = decode_iq_chunk(wave, sample_rate=1_000_000, mode="info", side="red")
        commands = {frame.cmd_id for frame in result.frames}
        self.assertEqual(commands, {0x0A01, 0x0A02, 0x0A03, 0x0A04, 0x0A05})
        position_frame = next(frame for frame in result.frames if frame.cmd_id == CMD_INFO_POSITION)
        decoded = decode_payload(position_frame.cmd_id, position_frame.payload)
        self.assertEqual(decoded["engineer"], {"x_cm": 161, "y_cm": 630})
        self.assertEqual(decoded["aerial"], {"x_cm": 160, "y_cm": 1332})

    def test_information_wave_with_noise(self) -> None:
        state = load_state()
        wave = build_info_waveform(state, "red", rounds=4)
        rng = np.random.default_rng(2026)
        noise = (rng.standard_normal(len(wave)) + 1j * rng.standard_normal(len(wave))) * (0.2 / np.sqrt(2.0))
        result = decode_iq_chunk(wave + noise, 1_000_000, mode="info", side="red")
        commands = {frame.cmd_id for frame in result.frames}
        self.assertTrue({0x0A01, 0x0A02, 0x0A03, 0x0A04, 0x0A05}.issubset(commands))

    def test_jammer_wave_roundtrip(self) -> None:
        key = "a1B2c3"
        wave = build_jam_waveform(key, "blue", level=1, rounds=4)
        result = decode_iq_chunk(wave, 1_000_000, mode="jam", level=1, side="blue")
        keys = [
            decode_payload(frame.cmd_id, frame.payload)["jam_key"]
            for frame in result.frames
            if frame.cmd_id == CMD_JAM_KEY
        ]
        self.assertIn(key, keys)


if __name__ == "__main__":
    unittest.main(verbosity=2)

