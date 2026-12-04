import numpy as np
from numpy.typing import NDArray

from vector_receiver.codes import gps_l1_ca
from vector_receiver.constants import (
    CODE_TAP_OFFSETS,
    DOPPLER_OFFSETS,
    GPS_CA_CHIP_RATE,
    GPS_CA_CODE_LENGTH,
    GPS_CA_CODE_PERIOD,
    MAXIMUM_TRACKING_TAP,
    NOISE_TAP_OFFSETS,
)

from .models import BitCorrelation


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
    return float(np.polyval(coefficients, location)), location


def _code_samples(
    code: NDArray[np.int8],
    relative_time: NDArray[np.float64],
    code_phase: float,
    doppler: float,
    sample_rate: float,
    tap_samples: float = 0.0,
    doppler_rate: float = 0.0,
) -> NDArray[np.int8]:
    from vector_receiver.constants import GPS_L1_FREQUENCY

    code_rate = GPS_CA_CHIP_RATE * (1.0 + doppler / GPS_L1_FREQUENCY)
    code_acceleration = GPS_CA_CHIP_RATE * doppler_rate / GPS_L1_FREQUENCY
    time = relative_time + tap_samples / sample_rate
    phase = (
        code_phase * GPS_CA_CHIP_RATE
        + time * code_rate
        + 0.5 * time**2 * code_acceleration
    )
    return code[np.mod(np.floor(phase), GPS_CA_CODE_LENGTH).astype(np.int32)]


def _preintegrate(
    despread: NDArray[np.complex64],
    relative_time: NDArray[np.float64],
    block_samples: int,
) -> tuple[NDArray[np.complex64], NDArray[np.float64]]:
    if block_samples == 1:
        return despread, relative_time
    starts = np.arange(0, despread.size, block_samples, dtype=np.intp)
    integrated = np.add.reduceat(despread, starts, dtype=np.complex64)
    ends = np.minimum(starts + block_samples, despread.size) - 1
    return integrated, 0.5 * (relative_time[starts] + relative_time[ends])


def correlate_navigation_bit(
    samples: NDArray[np.float32],
    sample_rate: float,
    intermediate_frequency: float,
    prn: int,
    predicted_tow: float,
    predicted_doppler: float,
    sample_tow_origin: float,
    first_sample_time: float,
    predicted_doppler_rate: float = 0.0,
    doppler_preintegration_duration: float = 0.0001,
    carrier_phase_offset: float = 0.0,
    code_phase_offset_samples: float = 0.0,
) -> BitCorrelation:
    """Correlate one complete 20 ms bit and retain its complex prompt value."""
    if samples.size < 2:
        raise ValueError("navigation-bit correlation needs at least two samples")
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample rate must be finite and positive")
    if not np.isfinite(doppler_preintegration_duration):
        raise ValueError("Doppler pre-integration duration must be finite")
    block_samples = max(1, round(sample_rate * doppler_preintegration_duration))
    maximum_duration = 0.5 / float(np.max(np.abs(DOPPLER_OFFSETS)))
    if doppler_preintegration_duration < 0.0:
        raise ValueError("Doppler pre-integration duration must be non-negative")
    if (
        doppler_preintegration_duration >= maximum_duration
        or block_samples >= samples.size
        or (block_samples > 1 and block_samples / sample_rate >= maximum_duration)
    ):
        raise ValueError("Doppler pre-integration duration is too long")

    sample_count = samples.size
    code = gps_l1_ca(prn)[0]
    margin = MAXIMUM_TRACKING_TAP
    replica_code_phase = np.mod(
        predicted_tow
        - sample_tow_origin
        + 1.0 / GPS_CA_CHIP_RATE
        + code_phase_offset_samples / sample_rate,
        GPS_CA_CODE_PERIOD,
    )
    relative_time = (
        np.arange(sample_count, dtype=np.float64) - sample_count // 2
    ) / sample_rate
    extended_time = (
        np.arange(sample_count + 2 * margin, dtype=np.float64)
        - margin
        - sample_count // 2
    ) / sample_rate
    extended_code = _code_samples(
        code,
        extended_time,
        replica_code_phase,
        predicted_doppler,
        sample_rate,
        doppler_rate=predicted_doppler_rate,
    ).astype(np.complex64)
    sample_time = first_sample_time + np.arange(
        sample_count, dtype=np.float64
    ) / sample_rate
    carrier_cycles = np.remainder(
        intermediate_frequency * sample_time
        + predicted_doppler * relative_time
        + carrier_phase_offset / (2.0 * np.pi),
        1.0,
    )
    carrier_cycles += 0.5 * predicted_doppler_rate * relative_time**2
    baseband = np.asarray(samples, dtype=np.complex64).copy()
    baseband *= np.exp(2j * np.pi * carrier_cycles).astype(np.complex64)

    def tap_code(tap: int) -> NDArray[np.complex64]:
        start = margin + tap
        return extended_code[start : start + sample_count]

    code_correlation = np.asarray(
        [abs(np.dot(baseband, tap_code(int(tap)))) for tap in CODE_TAP_OFFSETS],
        dtype=np.float32,
    )
    code_peak, code_location = _interpolate_peak(
        code_correlation, CODE_TAP_OFFSETS.astype(np.float32)
    )
    code_tap = int(round(code_location))
    despread = baseband * tap_code(code_tap)
    integrated, doppler_time = _preintegrate(
        despread, relative_time, block_samples
    )
    doppler_complex = np.empty(DOPPLER_OFFSETS.size, dtype=np.complex64)
    for index, offset in enumerate(DOPPLER_OFFSETS):
        doppler_complex[index] = np.dot(
            integrated,
            np.exp(
                2j * np.pi * float(offset) * doppler_time,
            ).astype(np.complex64),
        )
    doppler_magnitude = np.abs(doppler_complex).astype(np.float32)
    _, residual_doppler = _interpolate_peak(doppler_magnitude, DOPPLER_OFFSETS)
    prompt = np.dot(
        integrated,
        np.exp(
            2j * np.pi * residual_doppler * doppler_time,
        ).astype(np.complex64),
    )

    noise_magnitude = float(
        np.median(
            [abs(np.dot(baseband, tap_code(int(tap)))) for tap in NOISE_TAP_OFFSETS]
        )
    )
    post_correlation_sigma = noise_magnitude / np.sqrt(2.0 * np.log(2.0))
    doppler_peak = float(np.max(doppler_magnitude))
    code_ratio = (
        code_peak / post_correlation_sigma if post_correlation_sigma > 0.0 else 0.0
    )
    doppler_ratio = (
        doppler_peak / post_correlation_sigma
        if post_correlation_sigma > 0.0
        else 0.0
    )
    peak_ratio = min(code_ratio, doppler_ratio)
    false_alarm_probability = 1.0e-5
    hypothesis_count = CODE_TAP_OFFSETS.size + DOPPLER_OFFSETS.size
    log_no_hit = np.log1p(-false_alarm_probability) / hypothesis_count
    threshold = float(np.sqrt(-2.0 * np.log(-np.expm1(log_no_hit))))
    cn0 = (
        10.0 * np.log10(peak_ratio**2 / (2.0 * (sample_count / sample_rate)))
        if peak_ratio > 0.0
        else -np.inf
    )
    return BitCorrelation(
        prompt=complex(prompt),
        noise_magnitude=noise_magnitude,
        residual_doppler=float(residual_doppler),
        code_phase_error=float(code_location),
        cn0=float(cn0),
        peak_ratio=float(peak_ratio),
        valid=bool(peak_ratio > threshold),
    )
