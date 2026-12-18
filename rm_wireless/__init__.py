"""RoboMaster 2026 radar information-wave tools.

The package is intentionally dependency-light: only numpy is required for the
protocol/modem code.  pyadi-iio is imported lazily by the two command line
programs when a PlutoSDR is actually used.
"""

from .protocol import (  # noqa: F401
    ACCESS_CODES,
    INFO_ACCESS_CODE,
    JAM_ACCESS_CODE,
    SAMPLE_RATE,
    SPS,
    BT,
    INFO_SENSITIVITY,
    JAM_PROFILES,
    INFO_FREQUENCIES,
    build_info_air_bits,
    build_jam_air_bits,
    build_information_round,
    build_jamming_round,
    decode_payload,
    load_state,
    scan_referee_frames,
)

