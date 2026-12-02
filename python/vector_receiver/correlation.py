import numpy as np
from numpy.typing import NDArray

from .codes import gps_l1_ca
from .constants import (
    CODE_TAP_OFFSETS,
    DOPPLER_OFFSETS,
    DOPPLER_PREINTEGRATION_DURATION,
    GPS_CA_CHIP_RATE,
    GPS_CA_CODE_LENGTH,
    GPS_CA_CODE_PERIOD,
    GPS_L1_FREQUENCY,
    MAXIMUM_TRACKING_TAP,
    NOISE_TAP_OFFSETS,
)
from .models import TrackingMeasurement


def _interpolate_peak(
    values: NDArray[np.float32],
    coordinates: NDArray[np.float32],
) -> tuple[float, float]:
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
    phase = (
        code_phase * GPS_CA_CHIP_RATE
        + time * code_rate
        + 0.5 * time**2 * code_acceleration
    )
    code_indices = np.mod(np.floor(phase), GPS_CA_CODE_LENGTH).astype(np.int32)
    code = gps_l1_ca(prn)[0] if satellite_code is None else satellite_code
    return code[code_indices]


def _detection_threshold(hypothesis_count: int) -> float:
    false_alarm_probability = 1.0e-5
    log_no_hit = np.log1p(-false_alarm_probability) / hypothesis_count
    return float(np.sqrt(-2.0 * np.log(-np.expm1(log_no_hit))))


def _doppler_preintegration_sample_count(
    sample_rate: float,
    duration: float,
) -> int:
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample rate must be finite and positive")
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError("Doppler pre-integration duration must be finite and non-negative")
    maximum_duration = 0.5 / float(np.max(np.abs(DOPPLER_OFFSETS)))
    if duration >= maximum_duration:
        raise ValueError("Doppler pre-integration duration must be below 5 ms")
    block_samples = max(1, round(sample_rate * duration))
    if block_samples > 1 and block_samples / sample_rate >= maximum_duration:
        raise ValueError("rounded Doppler pre-integration duration must be below 5 ms")
    return block_samples


def _preintegrate_doppler(
    despread: NDArray[np.complex64],
    relative_time: NDArray[np.float64],
    block_samples: int,
) -> tuple[NDArray[np.complex64], NDArray[np.float64]]:
    if block_samples == 1:
        return despread, relative_time
    starts = np.arange(0, despread.size, block_samples, dtype=np.intp)
    integrated = np.add.reduceat(despread, starts, dtype=np.complex64)
    ends = np.minimum(starts + block_samples, despread.size) - 1
    # Include a short final block at its own sample-time midpoint.
    midpoints = 0.5 * (relative_time[starts] + relative_time[ends])
    return integrated, midpoints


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
    *,
    doppler_preintegration_duration: float = DOPPLER_PREINTEGRATION_DURATION,
) -> TrackingMeasurement:
    """Measure code phase and Doppler over one bit-aligned sample interval."""
    sample_count = samples.size
    if sample_count < 2:
        raise ValueError("tracking correlation needs at least two samples")
    block_samples = _doppler_preintegration_sample_count(
        sample_rate, doppler_preintegration_duration
    )
    if block_samples >= sample_count:
        raise ValueError("Doppler pre-integration needs at least two blocks")

    satellite_code = gps_l1_ca(prn)[0]
    replica_code_phase = np.mod(
        predicted_tow - sample_tow_origin + 1.0 / GPS_CA_CHIP_RATE,
        GPS_CA_CODE_PERIOD,
    )
    code_margin = MAXIMUM_TRACKING_TAP
    code_time = (
        np.arange(sample_count + 2 * code_margin)
        - code_margin
        - sample_count // 2
    ) / sample_rate
    extended_code = _code_samples(
        prn,
        code_time,
        replica_code_phase,
        predicted_doppler,
        sample_rate,
        satellite_code=satellite_code,
        doppler_rate=predicted_doppler_rate,
    ).astype(np.complex64)

    baseband_time = (
        np.arange(sample_count, dtype=np.float64) - sample_count // 2
    ) / sample_rate
    extended_baseband: NDArray[np.complex64] = np.asarray(
        samples,
        dtype=np.complex64,
    )
    extended_baseband *= np.exp(
        1j
        * 2.0
        * np.pi
        * (
            baseband_time * (intermediate_frequency + predicted_doppler)
            + 0.5 * baseband_time**2 * predicted_doppler_rate
        )
    ).astype(np.complex64)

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
    despread, doppler_time = _preintegrate_doppler(
        prompt_data, baseband_time, block_samples
    )
    doppler_phase_rate = 1j * 2.0 * np.pi * doppler_time
    doppler_correlation = np.empty(DOPPLER_OFFSETS.size, dtype=np.float32)
    mixer = np.exp(
        float(DOPPLER_OFFSETS[0]) * doppler_phase_rate
    ).astype(np.complex64)
    mixer_step = np.exp(
        float(DOPPLER_OFFSETS[1] - DOPPLER_OFFSETS[0]) * doppler_phase_rate
    ).astype(np.complex64)
    doppler_correlation[0] = abs(np.dot(despread, mixer))
    for index in range(1, DOPPLER_OFFSETS.size):
        mixer *= mixer_step
        doppler_correlation[index] = abs(np.dot(despread, mixer))

    post_correlation_sigma = float(
        np.median(noise_correlation) / np.sqrt(2.0 * np.log(2.0))
    )
    code_peak, code_location = _interpolate_peak(
        code_correlation, CODE_TAP_OFFSETS.astype(np.float32)
    )
    doppler_peak, doppler_location = _interpolate_peak(
        doppler_correlation, DOPPLER_OFFSETS
    )
    code_ratio = (
        code_peak / post_correlation_sigma
        if post_correlation_sigma > 0.0
        else 0.0
    )
    doppler_ratio = (
        doppler_peak / post_correlation_sigma if post_correlation_sigma > 0.0 else 0.0
    )
    peak_ratio = min(code_ratio, doppler_ratio)
    threshold = _detection_threshold(CODE_TAP_OFFSETS.size + DOPPLER_OFFSETS.size)
    valid = peak_ratio > threshold
    duration = sample_count / sample_rate
    cn0 = (
        10.0 * np.log10(peak_ratio**2 / (2.0 * duration))
        if peak_ratio > 0.0
        else -np.inf
    )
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
    )
