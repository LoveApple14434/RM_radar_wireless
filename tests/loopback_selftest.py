#!/usr/bin/env python3
"""Short PlutoSDR digital-loopback self test.

This enables the AD9361 digital loopback debug mode, transmits one simulated
information block, receives it through the same PlutoSDR, and decodes it.
It does not radiate on the antenna (digital loopback bypasses the RF path),
and it restores loopback mode to 0 before exiting.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rm_wireless.modem import build_info_waveform, decode_iq_chunk  # noqa: E402
from rm_wireless.protocol import SAMPLE_RATE, load_state, profile_for  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="ip:192.168.2.1")
    args = parser.parse_args()
    try:
        import adi
    except ImportError:
        print("pyadi-iio is not installed", file=sys.stderr)
        return 1

    profile = profile_for("info", "red")
    wave = build_info_waveform(load_state(), "red", rounds=3)
    sdr = adi.Pluto(args.uri)
    try:
        sdr.loopback = 1
        sdr.sample_rate = SAMPLE_RATE
        sdr.tx_rf_bandwidth = int(profile["rf_bandwidth"])
        sdr.rx_rf_bandwidth = int(profile["rf_bandwidth"])
        sdr.tx_lo = int(profile["center_freq"])
        sdr.rx_lo = int(profile["center_freq"])
        sdr.tx_enabled_channels = [0]
        sdr.rx_enabled_channels = [0]
        sdr.rx_buffer_size = 1 << 17
        sdr.gain_control_mode_chan0 = "manual"
        sdr.rx_hardwaregain_chan0 = 10.0
        sdr.tx_hardwaregain_chan0 = -20.0
        sdr.tx_cyclic_buffer = True
        sdr.tx((wave * 16384.0).astype(np.complex64))
        time.sleep(0.2)

        frames = []
        for _ in range(4):
            block = sdr.rx()
            result = decode_iq_chunk(block, SAMPLE_RATE, mode="info", side="red")
            frames.extend(result.frames)
            if len(frames) >= 5:
                break
        print(f"decoded {len(frames)} frames in digital loopback")
        if frames:
            print([(frame.seq, f"0x{frame.cmd_id:04X}") for frame in frames[:8]])
        return 0 if frames else 1
    finally:
        try:
            sdr.tx_destroy_buffer()
        except Exception:
            pass
        try:
            sdr.rx_destroy_buffer()
        except Exception:
            pass
        try:
            sdr.loopback = 0
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())

