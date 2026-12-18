#!/usr/bin/env python3
"""Receive and demodulate the RM2026 radar information wave with a PlutoSDR.

Examples
--------
Red-side receiver listening to the 433.2 MHz information broadcaster:

    python3 info_rx.py --side red --mode info

Decode an offline complex64 recording:

    python3 info_rx.py --iq-in capture.c64 --sample-rate 2083333 --mode info --side blue
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from rm_wireless.modem import decode_iq_chunk, decode_iq_stream
from rm_wireless.protocol import (
    CMD_INFO_BULLET,
    CMD_INFO_BUFF,
    CMD_INFO_HP,
    CMD_INFO_MACRO,
    CMD_INFO_POSITION,
    CMD_JAM_KEY,
    SAMPLE_RATE,
    RefereeFrame,
    decode_payload,
    profile_for,
)


INFO_COMMANDS = (
    CMD_INFO_POSITION,
    CMD_INFO_HP,
    CMD_INFO_BULLET,
    CMD_INFO_MACRO,
    CMD_INFO_BUFF,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uri", default="ip:192.168.2.1", help="PlutoSDR IIO URI")
    parser.add_argument("--side", choices=("red", "blue"), default="red",
                        help="radar base being received; selects the center frequency")
    parser.add_argument("--mode", choices=("info", "jam"), default="info")
    parser.add_argument("--level", type=int, choices=(1, 2, 3), default=1,
                        help="jammer level (only used with --mode jam)")
    parser.add_argument("--freq", type=float, default=None, help="override center frequency in Hz")
    parser.add_argument("--rf-bandwidth", type=float, default=None, help="override RF bandwidth in Hz")
    parser.add_argument("--rx-gain-db", type=float, default=35.0, help="manual RX gain in dB")
    parser.add_argument("--gain-mode", default="manual",
                        choices=("manual", "slow_attack", "fast_attack", "hybrid"))
    parser.add_argument("--rx-buffer", type=int, default=1 << 18, help="Pluto RX buffer size in samples")
    parser.add_argument("--blocks", type=int, default=0, help="stop after N RX buffers (0 = unlimited)")
    parser.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = unlimited)")
    parser.add_argument("--print-interval", type=float, default=0.5,
                        help="minimum seconds between state summaries")
    parser.add_argument("--verbose", action="store_true", help="print every decoded frame")
    parser.add_argument("--json-out", default=None, help="append each decoded frame as JSON Lines")
    parser.add_argument("--iq-in", default=None, help="decode a .c64/.npy recording instead of the SDR")
    parser.add_argument("--sample-rate", type=float, default=float(SAMPLE_RATE),
                        help="sample rate of --iq-in recording")
    parser.add_argument("--chunk-seconds", type=float, default=1.0,
                        help="chunk size for offline decoding")
    return parser.parse_args(argv)


def load_iq(path: str) -> np.ndarray:
    file_path = Path(path)
    if file_path.suffix == ".npy":
        return np.load(file_path).astype(np.complex64, copy=False)
    return np.fromfile(file_path, dtype=np.complex64)


def format_state(frames_by_cmd: Dict[int, RefereeFrame]) -> str:
    lines: List[str] = []
    positions = frames_by_cmd.get(CMD_INFO_POSITION)
    if positions:
        values = decode_payload(positions.cmd_id, positions.payload)
        parts = [
            f"{name}=({item['x_cm']},{item['y_cm']})"
            for name, item in values.items()
            if isinstance(item, dict)
        ]
        lines.append("positions_cm: " + " ".join(parts))
    hp = frames_by_cmd.get(CMD_INFO_HP)
    if hp:
        values = decode_payload(hp.cmd_id, hp.payload)
        lines.append("hp: " + " ".join(f"{k}={v}" for k, v in values.items()))
    bullets = frames_by_cmd.get(CMD_INFO_BULLET)
    if bullets:
        values = decode_payload(bullets.cmd_id, bullets.payload)
        lines.append("bullets: " + " ".join(f"{k}={v}" for k, v in values.items()))
    macro = frames_by_cmd.get(CMD_INFO_MACRO)
    if macro:
        values = decode_payload(macro.cmd_id, macro.payload)
        lines.append(
            f"economy: remaining={values['coins_remaining']} total={values['coins_total']} "
            f"occupancy=0x{values['occupancy_status_bits']:08X}"
        )
    buff = frames_by_cmd.get(CMD_INFO_BUFF)
    if buff:
        values = decode_payload(buff.cmd_id, buff.payload)
        buff_parts = []
        for name in ("hero", "engineer", "infantry_3", "infantry_4", "sentry"):
            item = values.get(name, {})
            if isinstance(item, dict):
                buff_parts.append(
                    f"{name}(heal={item['heal_pct']},cool={item['cooling']},"
                    f"def={item['defense_pct']},neg={item['negative_defense_pct']},"
                    f"atk={item['attack_pct']})"
                )
        lines.append("buffs: " + " ".join(buff_parts) +
                     f" sentry_posture={values.get('sentry_posture')}")
    return "\n".join(lines)


class StatePrinter:
    def __init__(self, print_interval: float, verbose: bool, json_out: Optional[str]):
        self.print_interval = print_interval
        self.verbose = verbose
        self.latest: Dict[int, RefereeFrame] = {}
        self.last_print = 0.0
        self.dirty = False
        self.frame_counts: Dict[int, int] = {}
        self.json_handle = None
        self.json_out = json_out
        if json_out:
            path = Path(json_out)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.json_handle = path.open("a", encoding="utf-8")

    def close(self) -> None:
        if self.json_handle:
            self.json_handle.close()

    def add_frames(self, frames: Iterable[RefereeFrame]) -> None:
        for frame in frames:
            self.frame_counts[frame.cmd_id] = self.frame_counts.get(frame.cmd_id, 0) + 1
            self.latest[frame.cmd_id] = frame
            self.dirty = True
            if self.verbose:
                print(
                    f"frame seq={frame.seq:3d} cmd=0x{frame.cmd_id:04X} "
                    f"{decode_payload(frame.cmd_id, frame.payload)}"
                )
            if self.json_handle:
                record = {
                    "seq": frame.seq,
                    "cmd_id": f"0x{frame.cmd_id:04X}",
                    "decoded": decode_payload(frame.cmd_id, frame.payload),
                }
                self.json_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.json_handle:
            self.json_handle.flush()

    def maybe_print(self, air_packets: int, force: bool = False) -> None:
        now = time.monotonic()
        if not self.dirty:
            return
        if not force and now - self.last_print < self.print_interval:
            return
        self.last_print = now
        self.dirty = False
        if self.latest.get(CMD_JAM_KEY):
            key = decode_payload(CMD_JAM_KEY, self.latest[CMD_JAM_KEY].payload)["jam_key"]
            print(f"[{time.strftime('%H:%M:%S')}] jam key: {key}")
            return
        complete = all(cmd in self.latest for cmd in INFO_COMMANDS)
        print(f"[{time.strftime('%H:%M:%S')}] air_packets={air_packets} "
              f"state={'complete' if complete else 'partial'}")
        if self.latest:
            print(format_state(self.latest))


def run_offline(args) -> int:
    iq = load_iq(args.iq_in)
    print(f"decoding {len(iq)} samples at {args.sample_rate} S/s, "
          f"{len(iq)/args.sample_rate:.3f} s, mode={args.mode}, side={args.side}")
    if abs(args.sample_rate - SAMPLE_RATE) > 1.0:
        print("note: non-1 MS/s input is filtered and linearly resampled to 1 MS/s")
    result = decode_iq_stream(
        iq,
        args.sample_rate,
        mode=args.mode,
        level=args.level,
        side=args.side,
        chunk_seconds=args.chunk_seconds,
    )
    frames = result["frames"]
    printer = StatePrinter(args.print_interval, args.verbose, args.json_out)
    printer.add_frames(frames)
    printer.maybe_print(result["air_packets"], force=True)
    printer.close()
    counts: Dict[str, int] = {}
    for frame in frames:
        key = f"0x{frame.cmd_id:04X}"
        counts[key] = counts.get(key, 0) + 1
    print(
        f"summary: chunks={result['chunks']} air_packets={result['air_packets']} "
        f"frames={len(frames)} by_cmd={counts}"
    )
    return 0 if frames else 1


def run_live(args) -> int:
    try:
        import adi
    except ImportError:
        print("pyadi-iio is not installed; use the PlutoSDR virtual environment.", file=sys.stderr)
        return 1

    profile = profile_for(args.mode, args.side, args.level)
    freq = args.freq if args.freq is not None else profile["center_freq"]
    bandwidth = args.rf_bandwidth if args.rf_bandwidth is not None else profile["rf_bandwidth"]

    sdr = adi.Pluto(args.uri)
    sdr.sample_rate = SAMPLE_RATE
    sdr.rx_rf_bandwidth = int(bandwidth)
    sdr.rx_lo = int(freq)
    sdr.rx_buffer_size = int(args.rx_buffer)
    sdr.gain_control_mode_chan0 = args.gain_mode
    if args.gain_mode == "manual":
        sdr.rx_hardwaregain_chan0 = float(args.rx_gain_db)
    sdr.rx_enabled_channels = [0]

    print(f"listening on {freq/1e6:.3f} MHz, bw={bandwidth/1e3:.0f} kHz, "
          f"mode={args.mode}, side={args.side}, gain={args.rx_gain_db:g} dB ({args.gain_mode})")

    printer = StatePrinter(args.print_interval, args.verbose, args.json_out)
    started = time.monotonic()
    blocks = 0
    total_frames = 0
    try:
        while True:
            iq = sdr.rx()
            if not isinstance(iq, np.ndarray) or len(iq) == 0:
                continue
            result = decode_iq_chunk(
                iq,
                SAMPLE_RATE,
                mode=args.mode,
                level=args.level,
                side=args.side,
            )
            printer.add_frames(result.frames)
            printer.maybe_print(result.air_packets)
            total_frames += len(result.frames)
            blocks += 1
            if args.blocks and blocks >= args.blocks:
                break
            if args.duration > 0 and time.monotonic() - started >= args.duration:
                break
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        printer.maybe_print(0, force=True)
        printer.close()
        try:
            sdr.rx_destroy_buffer()
        except Exception:
            pass
    print(f"received blocks={blocks} frames={total_frames}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.iq_in:
        return run_offline(args)
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
