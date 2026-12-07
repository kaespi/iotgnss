import numpy as np
from numpy.typing import NDArray

from .codes import gps_l1_ca
from .constants import (
    CODE_TAP_OFFSETS,
    GPS_CA_CHIP_RATE,
    GPS_CA_CODE_LENGTH,
    GPS_CA_CODE_PERIOD,
    GPS_L1_FREQUENCY,
    MAXIMUM_TRACKING_TAP,
    NOISE_TAP_OFFSETS,
    TRACKING_CORRELATION_DURATION,
    tracking_doppler_offsets,
)
from .models import TrackingMeasurement
from .settings import CorrelationSettings, resolve_correlation_settings


def _interpolate_peak(values: NDArray[np.float32], coordinates: NDArray[np.float32]) -> tuple[float, float]:
    index = int(np.argmax(values))
    lower = max(0, index - 2)
    upper = min(values.size, index + 3)
    if upper - lower < 3:
        return float(values[index]), float(coordinates[index])

    x = np.asarray(coordinates[lower:upper], dtype=np.float64)
    y = np.asarray(values[lower:upper], dtype=np.float64)
    coefficients = np.polyfit(x, y, 2)
    if coefficients[0] >= 0.0:
        return float(values[index]), float(coordinates[index])

    location = float(-coefficients[1] / (2.0 * coefficients[0]))
    if location < x[0] or location > x[-1]:
        return float(values[index]), float(coordinates[index])
    magnitude = float(np.polyval(coefficients, location))
    return magnitude, location


def _code_samples(
    prn: int,
    relative_time: NDArray[np.float64],
    code_phase: float,
    doppler: float,
    sample_rate: float,
    tap_samples: float = 0.0,
    satellite_code: NDArray[np.int8] | None = None,
    doppler_rate: float = 0.0,
) -> NDArray[np.int8]:
    code_rate = GPS_CA_CHIP_RATE * (1.0 + doppler / GPS_L1_FREQUENCY)
    code_acceleration = GPS_CA_CHIP_RATE * doppler_rate / GPS_L1_FREQUENCY
    time = relative_time + tap_samples / sample_rate
    phase = code_phase * GPS_CA_CHIP_RATE + time * code_rate + 0.5 * time**2 * code_acceleration
    code_indices = np.mod(np.floor(phase), GPS_CA_CODE_LENGTH).astype(np.int32)
    code = gps_l1_ca(prn)[0] if satellite_code is None else satellite_code
    return code[code_indices]


def _detection_threshold(hypothesis_count: int) -> float:
    false_alarm_probability = 1.0e-5
    log_no_hit = np.log1p(-false_alarm_probability) / hypothesis_count
    return float(np.sqrt(-2.0 * np.log(-np.expm1(log_no_hit))))


def _doppler_preintegration_sample_count(sample_rate: float, duration: float) -> int:
    return CorrelationSettings(duration).block_sample_count(sample_rate)


def _preintegrate_doppler(
    despread: NDArray[np.complex64], relative_time: NDArray[np.float64], block_samples: int
) -> tuple[NDArray[np.complex64], NDArray[np.float64]]:
    if block_samples == 1:
        return despread, relative_time
    starts = np.arange(0, despread.size, block_samples, dtype=np.intp)
    integrated = np.add.reduceat(despread, starts, dtype=np.complex64)
    ends = np.minimum(starts + block_samples, despread.size) - 1
    # Include a short final block at its own sample-time midpoint.
    midpoints = 0.5 * (relative_time[starts] + relative_time[ends])
    return integrated, midpoints


def _wipe_navigation_bits(
    baseband: NDArray[np.complex64],
    relative_time: NDArray[np.float64],
    predicted_tow: float,
    bit_edge_tow: float,
    predicted_doppler: float,
    predicted_doppler_rate: float,
    navigation_bits: NDArray[np.int8],
    navigation_bit_period: float = TRACKING_CORRELATION_DURATION,
) -> None:
    if not np.isfinite(navigation_bit_period) or navigation_bit_period <= 0.0:
        raise ValueError("navigation bit period must be finite and positive")
    bit_phase_rate = 1.0 + predicted_doppler / GPS_L1_FREQUENCY
    bit_acceleration = predicted_doppler_rate / GPS_L1_FREQUENCY
    sample_signal_tow = predicted_tow + relative_time * bit_phase_rate + 0.5 * relative_time**2 * bit_acceleration
    if np.any(np.diff(sample_signal_tow) <= 0.0):
        raise ValueError("predicted signal TOW does not increase during the tracking correlation")

    transition_signal_tow = bit_edge_tow + np.arange(1, navigation_bits.size, dtype=np.float64) * navigation_bit_period
    transitions = np.searchsorted(sample_signal_tow, transition_signal_tow, side="left")
    boundaries = (0, *(int(index) for index in transitions), baseband.size)
    for index, bit in enumerate(navigation_bits):
        baseband[boundaries[index] : boundaries[index + 1]] *= 1.0 - 2.0 * int(bit)


def correlate_tracking_window(
    samples: NDArray[np.float32],
    sample_rate: float,
    intermediate_frequency: float,
    prn: int,
    predicted_tow: float,
    predicted_doppler: float,
    retain_correlations: bool = False,
    sample_tow_origin: float = 0.0,
    predicted_doppler_rate: float = 0.0,
    navigation_bits: NDArray[np.int8] | None = None,
    bit_edge_tow: float | None = None,
    navigation_bit_period: float = TRACKING_CORRELATION_DURATION,
    *,
    doppler_preintegration_duration: float | None = None,
    correlation_interval: float | None = None,
    settings: CorrelationSettings | None = None,
) -> TrackingMeasurement:
    """Measure code phase and Doppler over one or more bit-aligned intervals."""
    sample_count = samples.size
    if sample_count < 2:
        raise ValueError("tracking correlation needs at least two samples")
    correlation_settings = resolve_correlation_settings(settings, doppler_preintegration_duration, correlation_interval)
    block_samples = correlation_settings.block_sample_count(sample_rate)
    if block_samples >= sample_count:
        raise ValueError("Doppler pre-integration duration needs at least two blocks")
    bits: NDArray[np.int8] | None = None
    if navigation_bits is not None:
        bits = np.asarray(navigation_bits, dtype=np.int8)
        expected_signal_tows = correlation_settings.correlation_interval / navigation_bit_period
        if not np.isclose(expected_signal_tows, round(expected_signal_tows)):
            raise ValueError("correlation interval must contain a whole number of navigation-bit periods")
        if bits.ndim != 1 or bits.size != round(expected_signal_tows):
            raise ValueError("navigation bits must contain one value per correlation interval bit")
        if np.any((bits != 0) & (bits != 1)):
            raise ValueError("navigation bits must contain only zero and one")
    elif correlation_settings.bit_count > 1:
        raise ValueError("long tracking correlation requires navigation bits")

    satellite_code = gps_l1_ca(prn)[0]
    replica_code_phase = np.mod(predicted_tow - sample_tow_origin + 1.0 / GPS_CA_CHIP_RATE, GPS_CA_CODE_PERIOD)
    code_margin = MAXIMUM_TRACKING_TAP
    code_time = (np.arange(sample_count + 2 * code_margin) - code_margin) / sample_rate
    extended_code = _code_samples(
        prn,
        code_time,
        replica_code_phase,
        predicted_doppler,
        sample_rate,
        satellite_code=satellite_code,
        doppler_rate=predicted_doppler_rate,
    ).astype(np.complex64)

    baseband_time = np.arange(sample_count, dtype=np.float64) / sample_rate
    extended_baseband: NDArray[np.complex64] = np.asarray(samples, dtype=np.complex64)
    extended_baseband *= np.exp(
        1j
        * 2.0
        * np.pi
        * (
            baseband_time * (intermediate_frequency + predicted_doppler)
            + 0.5 * baseband_time**2 * predicted_doppler_rate
        )
    ).astype(np.complex64)
    if bits is not None:
        _wipe_navigation_bits(
            extended_baseband,
            baseband_time,
            predicted_tow,
            predicted_tow if bit_edge_tow is None else bit_edge_tow,
            predicted_doppler,
            predicted_doppler_rate,
            bits,
            navigation_bit_period,
        )

    def tap_code(tap: int) -> NDArray[np.complex64]:
        start = code_margin + tap
        return extended_code[start : start + sample_count]

    prompt_data = extended_baseband
    prompt_code = tap_code(0)

    code_correlation = np.empty(CODE_TAP_OFFSETS.size, dtype=np.float32)
    for index, tap in enumerate(CODE_TAP_OFFSETS):
        code_correlation[index] = abs(np.dot(prompt_data, tap_code(int(tap))))

    noise_correlation = np.empty(NOISE_TAP_OFFSETS.size, dtype=np.float32)
    for index, tap in enumerate(NOISE_TAP_OFFSETS):
        noise_correlation[index] = abs(np.dot(prompt_data, tap_code(int(tap))))

    prompt_data *= prompt_code
    despread, doppler_time = _preintegrate_doppler(prompt_data, baseband_time, block_samples)
    doppler_phase_rate = 1j * 2.0 * np.pi * doppler_time
    doppler_offsets = tracking_doppler_offsets(correlation_settings.correlation_interval)
    doppler_correlation = np.empty(doppler_offsets.size, dtype=np.float32)
    mixer = np.exp(float(doppler_offsets[0]) * doppler_phase_rate).astype(np.complex64)
    mixer_step = np.exp(float(doppler_offsets[1] - doppler_offsets[0]) * doppler_phase_rate).astype(np.complex64)
    doppler_correlation[0] = abs(np.dot(despread, mixer))
    for index in range(1, doppler_offsets.size):
        mixer *= mixer_step
        doppler_correlation[index] = abs(np.dot(despread, mixer))

    post_correlation_sigma = float(np.median(noise_correlation) / np.sqrt(2.0 * np.log(2.0)))
    code_peak, code_location = _interpolate_peak(code_correlation, CODE_TAP_OFFSETS.astype(np.float32))
    doppler_peak, doppler_location = _interpolate_peak(doppler_correlation, doppler_offsets)
    code_ratio = code_peak / post_correlation_sigma if post_correlation_sigma > 0.0 else 0.0
    doppler_ratio = doppler_peak / post_correlation_sigma if post_correlation_sigma > 0.0 else 0.0
    peak_ratio = min(code_ratio, doppler_ratio)
    threshold = _detection_threshold(CODE_TAP_OFFSETS.size + doppler_offsets.size)
    valid = peak_ratio > threshold
    duration = sample_count / sample_rate
    cn0 = 10.0 * np.log10(peak_ratio**2 / (2.0 * duration)) if peak_ratio > 0.0 else -np.inf
    chip_time_scale = 1.0 + predicted_doppler / GPS_L1_FREQUENCY
    chip_acceleration_scale = predicted_doppler_rate / GPS_L1_FREQUENCY
    tap_time = code_location / sample_rate
    code_phase = np.mod(
        replica_code_phase
        + tap_time * chip_time_scale
        + 0.5 * tap_time**2 * chip_acceleration_scale
        - 1.0 / GPS_CA_CHIP_RATE,
        GPS_CA_CODE_PERIOD,
    )
    return TrackingMeasurement(
        prn=prn,
        code_phase=float(code_phase),
        doppler=float(predicted_doppler + doppler_location),
        cn0=float(cn0),
        peak_ratio=float(peak_ratio),
        valid=bool(valid),
        code_correlation=code_correlation if retain_correlations else None,
        doppler_correlation=doppler_correlation if retain_correlations else None,
        doppler_offsets=doppler_offsets.copy(),
    )
