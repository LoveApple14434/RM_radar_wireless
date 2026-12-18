"""2-GFSK modulator and information-wave demodulator.

The transmitter follows GNU Radio's ``digital.gfsk_mod`` construction:
symbols are mapped to +/-1, the NRZ stream is Gaussian filtered with
BT = 0.35 over four symbol periods, then integrated into phase with the
sensitivity from table 5-23.  The receiver is a plain numpy implementation
so it can run in the same pyadi-iio environment as the PlutoSDR driver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .protocol import (
    ACCESS_CODES,
    AIR_PACKET_BITS,
    BT,
    SAMPLE_RATE,
    SPS,
    RefereeFrame,
    build_info_air_bits,
    build_jam_air_bits,
    profile_for,
    scan_referee_frames,
)


# ---------------------------------------------------------------------------
# GFSK transmitter
# ---------------------------------------------------------------------------


def gaussian_taps(sps: int = SPS, bt: float = BT, ntaps: Optional[int] = None) -> np.ndarray:
    """Normalized Gaussian FIR taps, matching GNU Radio firdes::gaussian()."""
    if ntaps is None:
        ntaps = 4 * sps
    n = np.arange(ntaps, dtype=np.float64) - (ntaps - 1) / 2.0
    sigma = sps * math.sqrt(math.log(2.0)) / (2.0 * math.pi * bt)
    taps = np.exp(-0.5 * (n / sigma) ** 2)
    return taps / taps.sum()


def gfsk_modulate(
    bits: Sequence[int],
    sensitivity: float,
    sps: int = SPS,
    bt: float = BT,
    amplitude: float = 0.999,
) -> np.ndarray:
    """Generate a complex baseband 2-GFSK waveform.

    Bit 1 maps to +1 and bit 0 maps to -1.  Amplitude is normalized to roughly
    +/-0.999; the PlutoSDR int16 interface scale is applied by the caller.
    """
    symbols = np.where(np.asarray(bits, dtype=np.uint8) & 1, 1.0, -1.0)
    nrz = np.repeat(symbols, sps).astype(np.float64)
    shaped = np.convolve(nrz, gaussian_taps(sps, bt), mode="same")
    phase = np.cumsum(shaped) * float(sensitivity)
    return (amplitude * np.exp(1j * phase)).astype(np.complex64)


def _phase_continuous_loop(wave: np.ndarray, start: int, length: int) -> np.ndarray:
    """Crop one period and remove its net phase advance for seamless looping.

    The caller constructs three identical periods.  The middle period is in
    the filter's steady state, so the only loop discontinuity left is the
    accumulated carrier phase.  A tiny frequency offset (typically well below
    1 Hz) makes the phase advance over one period an exact multiple of 2*pi.
    """
    segment = wave[start:start + length + 1]
    if len(segment) < length + 1:
        raise ValueError("waveform is too short for the requested loop period")
    phase = np.unwrap(np.angle(segment.astype(np.complex128)))
    total = float(phase[-1] - phase[0])
    turns = round(total / (2.0 * math.pi))
    freq_offset = (turns * 2.0 * math.pi - total) / (2.0 * math.pi) * SAMPLE_RATE / length
    n = np.arange(length, dtype=np.float64)
    corrected = wave[start:start + length] * np.exp(
        1j * 2.0 * math.pi * freq_offset * n / SAMPLE_RATE
    )
    return corrected.astype(np.complex64)


def build_info_waveform(
    state: Dict[str, object],
    side: str,
    rounds: int = 8,
    seq_start: int = 0,
    crop_edges: bool = True,
) -> np.ndarray:
    """Build a loopable block containing an integer number of 10 Hz rounds."""
    repeat = 3 if crop_edges else 1
    bits = build_info_air_bits(state, rounds, seq_start, repeat=repeat)
    sensitivity = profile_for("info", side)["sensitivity"]
    wave = gfsk_modulate(bits, sensitivity)
    if crop_edges:
        # Each round is 9 air packets = 1944 bits = 101088 samples at 1 MS/s.
        round_samples = 9 * AIR_PACKET_BITS * SPS
        period_samples = rounds * round_samples
        wave = _phase_continuous_loop(wave, period_samples, period_samples)
    return wave


def build_jam_waveform(
    key: str,
    side: str,
    level: int = 1,
    rounds: int = 8,
    seq_start: int = 0,
    seed: int = 0,
    crop_edges: bool = True,
) -> np.ndarray:
    repeat = 3 if crop_edges else 1
    bits = build_jam_air_bits(key, rounds, seq_start, seed, repeat=repeat)
    sensitivity = profile_for("jam", side, level)["sensitivity"]
    wave = gfsk_modulate(bits, sensitivity)
    if crop_edges:
        round_samples = 9 * AIR_PACKET_BITS * SPS
        period_samples = rounds * round_samples
        wave = _phase_continuous_loop(wave, period_samples, period_samples)
    return wave


# ---------------------------------------------------------------------------
# GFSK receiver
# ---------------------------------------------------------------------------


def lowpass_fir(cutoff_hz: float, sample_rate: float, numtaps: int) -> np.ndarray:
    n = np.arange(numtaps, dtype=np.float64) - (numtaps - 1) / 2.0
    cutoff = min(cutoff_hz, 0.48 * sample_rate)
    taps = 2.0 * cutoff / sample_rate * np.sinc(2.0 * cutoff / sample_rate * n)
    taps *= np.kaiser(numtaps, 8.0)
    return taps / taps.sum()


def _resample_linear(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if abs(fs_in - fs_out) < 1.0:
        return x
    n_out = int(round(len(x) * fs_out / fs_in))
    positions = np.arange(n_out, dtype=np.float64) * (fs_in / fs_out)
    index = np.floor(positions).astype(np.int64)
    frac = positions - index
    index = np.clip(index, 0, len(x) - 2)
    return x[index] * (1.0 - frac) + x[index + 1] * frac


def channel_filter(
    iq: np.ndarray,
    sample_rate: float,
    mode: str,
    level: int = 1,
) -> Tuple[np.ndarray, int]:
    """Filter the channel and resample to 1 MS/s.

    The official info channel is only 400 kHz away from the level-3 jammer,
    so a narrow receive filter is important.  These cutoffs mirror the
    implementation that successfully decodes official field recordings.
    """
    if mode == "info":
        cutoff = 260_000.0
    elif mode == "jam":
        cutoff = 125_000.0 if int(level) == 3 else 500_000.0
    else:
        raise ValueError("mode must be 'info' or 'jam'")

    numtaps = 255 if (sample_rate > 1_500_000 or cutoff < 200_000) else 127
    if numtaps % 2 == 0:
        numtaps += 1
    x = iq.astype(np.complex128, copy=False)
    x = x - np.mean(x)
    taps = lowpass_fir(cutoff, sample_rate, numtaps)
    filtered = np.convolve(x, taps, mode="same")
    z = _resample_linear(filtered, sample_rate, float(SAMPLE_RATE))
    guard = int(round(numtaps * (SAMPLE_RATE / sample_rate)))
    guard = min(guard, max(0, (len(z) - SPS * 8) // 4))
    if guard > 0:
        z = z[guard:-guard]
    return z, numtaps


def fm_discriminate(z: np.ndarray, sensitivity: float) -> np.ndarray:
    if len(z) < 2:
        return np.zeros(0, dtype=np.float64)
    return np.angle(z[1:] * np.conj(z[:-1])) / float(sensitivity)


def extract_air_packets(bits: np.ndarray, access_code: bytes) -> List[Tuple[int, bytes]]:
    """Find access-code/header-valid 15-byte payloads in a sampled bit stream.

    The bit stream can start at any symbol inside an air packet.  Trying all
    eight bit alignments lets us use fast ``bytes.find`` even though the access
    code is not byte aligned with the sampling start.
    """
    packets: List[Tuple[int, bytes]] = []
    access_bytes = bytes(access_code)
    for shift in range(8):
        sub = bits[shift:]
        usable = (len(sub) // 8) * 8
        if usable <= 0:
            continue
        packed = np.packbits(sub[:usable]).tobytes()
        start = 0
        while True:
            pos = packed.find(access_bytes, start)
            if pos < 0:
                break
            if pos + 27 <= len(packed):
                header = packed[pos + 8:pos + 12]
                if header == b"\x00\x0f\x00\x0f":
                    payload = packed[pos + 12:pos + 27]
                    bit_position = shift + 8 * (pos + 12)
                    packets.append((bit_position, payload))
                    start = pos + 27
                    continue
            start = pos + 1
    packets.sort(key=lambda item: item[0])
    # Remove exact duplicates (normally impossible, but harmless protection).
    unique: List[Tuple[int, bytes]] = []
    last_bit = None
    for bit_position, payload in packets:
        if bit_position != last_bit:
            unique.append((bit_position, payload))
            last_bit = bit_position
    return unique


@dataclass
class DecodeResult:
    frames: List[RefereeFrame]
    air_packets: int
    phase: int
    inverted: bool
    bit_count: int

    @property
    def frame_count(self) -> int:
        return len(self.frames)


def decode_iq_chunk(
    iq: np.ndarray,
    sample_rate: float = float(SAMPLE_RATE),
    mode: str = "info",
    level: int = 1,
    side: str = "red",
) -> DecodeResult:
    """Demodulate one contiguous IQ block and decode its referee frames."""
    profile = profile_for(mode, side, level)
    z, _ = channel_filter(iq, sample_rate, mode, level)
    d = fm_discriminate(z, float(profile["sensitivity"]))
    if len(d) < SPS:
        return DecodeResult([], 0, 0, False, 0)

    access = ACCESS_CODES[mode]
    best: Optional[Tuple[int, int, bool, np.ndarray, List[Tuple[int, bytes]]]] = None

    # Normal polarity is expected for a Pluto-to-Pluto link.  Try it first and
    # fall back to an I/Q-swapped (complemented bit) stream if nothing is found.
    for inverted in (False, True):
        for phase in range(SPS):
            sampled = d[phase::SPS]
            bits = (sampled > 0).astype(np.uint8)
            if inverted:
                bits = bits ^ 1
            packets = extract_air_packets(bits, access)
            count = len(packets)
            if best is None or count > best[0]:
                best = (count, phase, inverted, bits, packets)
        if best is not None and best[0] > 0 and not inverted:
            # A clean normal-polarity decode is almost always the right one.
            break

    if best is None or best[0] == 0:
        return DecodeResult([], 0, 0, False, len(d))

    count, phase, inverted, bits, packets = best
    payload_stream = b"".join(payload for _, payload in packets)
    frames = scan_referee_frames(payload_stream)
    return DecodeResult(
        frames=frames,
        air_packets=count,
        phase=phase,
        inverted=inverted,
        bit_count=len(bits),
    )


def decode_iq_stream(
    iq: np.ndarray,
    sample_rate: float,
    mode: str = "info",
    level: int = 1,
    side: str = "red",
    chunk_seconds: float = 0.5,
) -> Dict[str, object]:
    """Decode a longer recording in independent phase-tracked chunks."""
    chunk_samples = max(1, int(round(sample_rate * chunk_seconds)))
    all_frames: List[RefereeFrame] = []
    total_packets = 0
    total_bits = 0
    chunks = 0
    for start in range(0, len(iq), chunk_samples):
        chunk = iq[start:start + chunk_samples]
        if len(chunk) < SPS * 64:
            break
        result = decode_iq_chunk(chunk, sample_rate, mode, level, side)
        all_frames.extend(result.frames)
        total_packets += result.air_packets
        total_bits += result.bit_count
        chunks += 1
    return {
        "frames": all_frames,
        "air_packets": total_packets,
        "bit_count": total_bits,
        "chunks": chunks,
    }
