#!/usr/bin/env python3
"""Simulate the official radar information-wave transmitter on a PlutoSDR.

Examples
--------
Red-side broadcaster (433.2 MHz, information about the blue team):

    python3 referee_tx.py --side red --mode info

Blue-side level-3 jammer (434.32 MHz):

    python3 referee_tx.py --side blue --mode jam --level 3 --key a1B2c3

Generate an IQ file for offline tests instead of transmitting:

    python3 referee_tx.py --mode info --save-waveform /tmp/info.npy
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np

from rm_wireless.modem import build_info_waveform, build_jam_waveform
from rm_wireless.protocol import (
    SAMPLE_RATE,
    load_state,
    profile_for,
)


TX_INT16_SCALE = 16384.0


def parse_args(argv=None):
    default_state_path = Path(__file__).resolve().with_name("sample_state.json")
    default_state_arg = str(default_state_path) if default_state_path.exists() else None
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uri", default="ip:192.168.2.1", help="PlutoSDR IIO URI")
    parser.add_argument("--side", choices=("red", "blue"), default="red",
                        help="radar base on which the source is placed")
    parser.add_argument("--mode", choices=("info", "jam"), default="info",
                        help="information wave or jammer wave")
    parser.add_argument("--level", type=int, choices=(1, 2, 3), default=1,
                        help="jammer level (only used with --mode jam)")
    parser.add_argument("--key", default="a1B2c3", help="6-character jammer key")
    parser.add_argument("--rounds", type=int, default=8,
                        help="number of 135-byte rounds in one cyclic TX block")
    parser.add_argument("--tx-gain-db", type=float, default=None,
                        help="AD9361 TX gain in dB (0 .. -89.75); default -60 for info, -10 for jam")
    parser.add_argument("--state", default=default_state_arg,
                        help="JSON file overriding the simulated information state "
                             "(default: sample_state.json next to this script)")
    parser.add_argument("--seed", type=int, default=0, help="random seed for jammer filler bytes")
    parser.add_argument("--save-waveform", default=None,
                        help="write the normalized complex64 baseband block to a .npy file and exit")
    parser.add_argument("--no-transmit", action="store_true",
                        help="build/print the waveform but do not open the PlutoSDR")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="stop after this many seconds (0 = run until Ctrl+C)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.rounds < 1:
        print("--rounds must be >= 1", file=sys.stderr)
        return 2

    profile = profile_for(args.mode, args.side, args.level)
    if args.mode == "info":
        state = load_state(args.state)
        wave = build_info_waveform(state, args.side, rounds=args.rounds)
    else:
        if len(args.key) != 6 or not args.key.isalnum():
            print("--key must be exactly 6 ASCII letters/digits", file=sys.stderr)
            return 2
        wave = build_jam_waveform(
            args.key, args.side, args.level, rounds=args.rounds, seed=args.seed
        )

    tx_gain = args.tx_gain_db
    if tx_gain is None:
        tx_gain = -60.0 if args.mode == "info" else -10.0
    if not (-89.75 <= tx_gain <= 0.0):
        print("--tx-gain-db must be in [-89.75, 0]", file=sys.stderr)
        return 2

    seconds = len(wave) / SAMPLE_RATE
    payload_bytes = args.rounds * 135
    print(f"mode={args.mode} side={args.side} level={args.level} "
          f"center={profile['center_freq']/1e6:.3f} MHz "
          f"bw={profile['rf_bandwidth']/1e3:.0f} kHz "
          f"sensitivity={profile['sensitivity']:.4f}")
    print(f"block: {args.rounds} rounds, {len(wave)} samples, {seconds:.3f} s, "
          f"{payload_bytes} payload bytes, {payload_bytes/seconds:.0f} B/s")

    if args.save_waveform:
        path = Path(args.save_waveform)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, wave.astype(np.complex64))
        print(f"saved normalized waveform to {path}")
        return 0
    if args.no_transmit:
        print(f"peak amplitude {np.max(np.abs(wave)):.4f}; not opening the SDR")
        return 0

    try:
        import adi
    except ImportError:
        print("pyadi-iio is not installed; use the PlutoSDR virtual environment.", file=sys.stderr)
        return 1

    sdr = adi.Pluto(args.uri)
    sdr.sample_rate = SAMPLE_RATE
    sdr.tx_rf_bandwidth = int(profile["rf_bandwidth"])
    sdr.tx_lo = int(profile["center_freq"])
    sdr.tx_hardwaregain_chan0 = float(tx_gain)
    sdr.tx_enabled_channels = [0]
    sdr.tx_cyclic_buffer = True

    # pyadi-iio's Pluto interface converts complex values directly to int16
    # DAC words.  Scale the normalized waveform into that range.
    tx_samples = (wave * TX_INT16_SCALE).astype(np.complex64)
    sdr.tx(tx_samples)
    print(f"transmitting cyclically on {args.uri}, TX gain {tx_gain:g} dB, Ctrl+C to stop")

    stop = False

    def _stop(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    started = time.monotonic()
    try:
        while not stop:
            if args.duration > 0 and time.monotonic() - started >= args.duration:
                break
            time.sleep(0.1)
    finally:
        try:
            sdr.tx_destroy_buffer()
        except Exception:
            pass
        print("TX stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
