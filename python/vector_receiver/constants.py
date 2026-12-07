import numpy as np
from numpy.typing import NDArray

GPS_L1_FREQUENCY = 1.57542e9
GPS_CA_CHIP_RATE = 1.023e6
GPS_CA_CODE_LENGTH = 1023
GPS_CA_CODE_PERIOD = GPS_CA_CODE_LENGTH / GPS_CA_CHIP_RATE
TRACKING_CORRELATION_DURATION = 0.02
DOPPLER_PREINTEGRATION_DURATION = 0.0001
DOPPLER_SEARCH_LIMIT = 50.0

CODE_TAP_OFFSETS: NDArray[np.int16] = np.arange(-10, 11, dtype=np.int16)
DOPPLER_OFFSETS: NDArray[np.float32] = np.arange(-50.0, 50.1, 5.0, dtype=np.float32)
NOISE_TAP_OFFSETS: NDArray[np.int32] = np.array([-512, -256, -128, -64, 64, 128, 256, 512], dtype=np.int32)
MAXIMUM_TRACKING_TAP = int(max(np.max(np.abs(CODE_TAP_OFFSETS)), np.max(np.abs(NOISE_TAP_OFFSETS))))


def correlation_interval_bit_count(interval: float) -> int:
    interval = float(interval)
    if not np.isfinite(interval) or interval < TRACKING_CORRELATION_DURATION:
        raise ValueError("correlation interval must be finite and at least 20 ms")
    bit_count = int(round(interval / TRACKING_CORRELATION_DURATION))
    expected = bit_count * TRACKING_CORRELATION_DURATION
    if not np.isclose(interval, expected, rtol=0.0, atol=1.0e-12):
        raise ValueError("correlation interval must be an integer multiple of 20 ms")
    return bit_count


def signal_tow_bit_index(signal_tow: float, bit_period: float) -> int:
    if not np.isfinite(signal_tow):
        raise ValueError("signal TOW must be finite")
    if not np.isfinite(bit_period) or bit_period <= 0.0:
        raise ValueError("bit period must be finite and positive")
    quotient = float(signal_tow / bit_period)
    nearest = round(quotient)
    if abs(quotient - nearest) <= 2.0 * abs(np.spacing(quotient)):
        return int(nearest)
    return int(np.floor(quotient))


def tracking_doppler_offsets(interval: float) -> NDArray[np.float32]:
    bit_count = correlation_interval_bit_count(interval)
    return np.linspace(-DOPPLER_SEARCH_LIMIT, DOPPLER_SEARCH_LIMIT, 10 * bit_count + 1, dtype=np.float32)
