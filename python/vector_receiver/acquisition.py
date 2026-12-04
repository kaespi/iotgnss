from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .codes import gps_l1_ca
from .constants import GPS_CA_CHIP_RATE, GPS_L1_FREQUENCY


REAL = np.float32
COMPLEX = np.complex64


@dataclass(frozen=True)
class Acquisition:
    prn: NDArray[np.int16]
    code_phase: NDArray[np.float32]
    ambiguity: NDArray[np.float32]
    doppler: NDArray[np.float32]
    cn0: NDArray[np.float32]
    doppler_bins: NDArray[np.float32] | None = None
    correlation: NDArray[np.float32] | None = None

    def __len__(self) -> int:
        return int(self.prn.size)


def downsample_mix(
    samples: NDArray[np.float32 | np.float64],
    sample_rate: float,
    frequency: float,
    chip_rate: float = 1.023e6,
) -> tuple[NDArray[np.complex64], int]:
    """Mix to baseband and pre-integrate samples into one-sample-per-chip bins."""
    if samples.size == 0:
        return np.empty(0, dtype=COMPLEX), 0

    carrier_phase = (
        np.arange(samples.size, dtype=np.float64)
        * (2.0 * np.pi * frequency / sample_rate)
    )
    mixer = np.exp(1j * carrier_phase).astype(COMPLEX)
    return _integrate_code_bins(
        np.asarray(samples, dtype=COMPLEX) * mixer, sample_rate, chip_rate
    )


def _integrate_code_bins(
    baseband: NDArray[np.complex64],
    sample_rate: float,
    chip_rate: float,
) -> tuple[NDArray[np.complex64], int]:
    if baseband.size == 0:
        return np.empty(0, dtype=COMPLEX), 0
    code_phase = np.floor(
        np.arange(baseband.size, dtype=np.float64) * (chip_rate / sample_rate)
    ).astype(np.int64)
    num_codes = int(np.ceil((int(code_phase[-1]) + 1) / 1023))
    output_length = num_codes * 1023
    low_rate = np.empty(output_length, dtype=COMPLEX)
    low_rate.real = np.bincount(
        code_phase, weights=baseband.real, minlength=output_length
    ).astype(REAL, copy=False)
    low_rate.imag = np.bincount(
        code_phase, weights=baseband.imag, minlength=output_length
    ).astype(REAL, copy=False)
    return low_rate, num_codes


def _interpolate_max3(values: NDArray[np.float64], index: int) -> tuple[float, float]:
    magnitude = float(values[index])
    location = float(index + 1)
    if 0 < index < values.size - 1:
        b = 0.5 * (values[index + 1] - values[index - 1])
        c = 0.5 * (values[index - 1] + values[index + 1]) - magnitude
        if c != 0.0:
            offset = -b / (2.0 * c)
            magnitude += offset * b + offset * offset * c
            location += offset
    return magnitude, location


def _acquisition_correlations(
    low_rate: NDArray[np.complex64],
    num_codes: int,
    doppler: float,
    chip_rate: float,
    codes_fft: NDArray[np.complex64],
) -> NDArray[np.float64]:
    chip_time = (
        np.arange(low_rate.size, dtype=np.float64) + 0.5
    ) / chip_rate
    mixed = low_rate * np.exp(
        1j * 2.0 * np.pi * doppler * chip_time
    ).astype(COMPLEX)
    coherent = np.sum(
        mixed.reshape(num_codes, 1023), axis=0, dtype=COMPLEX
    )
    return np.abs(
        np.fft.ifft(
            np.fft.fft(coherent)[None, :] * codes_fft,
            axis=1,
        )
    )


def acquire(
    samples: NDArray[np.float32 | np.float64],
    sample_rate: float,
    intermediate_frequency: float,
    doppler_max: float = 4_300.0,
    doppler_batch_size: int = 24,
    retain_correlations: bool = False,
) -> Acquisition:
    """Acquire all GPS C/A signals using batched FFT circular correlations."""
    if samples.size == 0:
        raise ValueError("Cannot acquire an empty sample stream")
    centered = np.asarray(samples, dtype=REAL)
    centered = centered - centered.mean()

    code_length = 1023
    sample_time = np.arange(samples.size, dtype=np.float64) / sample_rate
    baseband = np.asarray(centered, dtype=REAL) * np.exp(
        1j * 2.0 * np.pi * intermediate_frequency * sample_time
    ).astype(COMPLEX)

    duration = (samples.size - 1) / sample_rate
    doppler_step = max(1.0, round(1.0 / duration))
    positive_bins = np.arange(doppler_step, abs(doppler_max), doppler_step)
    doppler_bins = np.concatenate(
        ([0.0], np.column_stack((positive_bins, -positive_bins)).ravel())
    ).astype(REAL)

    codes_fft = np.conjugate(np.fft.fft(gps_l1_ca().astype(COMPLEX), axis=1))
    best_magnitude = np.zeros(32, dtype=np.float64)
    best_peak_power = np.zeros(32, dtype=np.float64)
    noise_power = np.zeros(32, dtype=np.float64)
    noise_samples = 0
    best_doppler = np.zeros(32, dtype=REAL)
    best_phase = np.zeros(32, dtype=REAL)
    best_bin = np.zeros(32, dtype=np.int32)
    correlation_search = (
        np.empty((doppler_bins.size, 32, code_length), dtype=REAL)
        if retain_correlations
        else None
    )

    if doppler_batch_size <= 0:
        raise ValueError("Doppler batch size must be positive")
    nominal_low_rate, num_codes = _integrate_code_bins(
        baseband, sample_rate, GPS_CA_CHIP_RATE
    )
    for bin_index, doppler in enumerate(doppler_bins):
        correlations = _acquisition_correlations(
            nominal_low_rate,
            num_codes,
            float(doppler),
            GPS_CA_CHIP_RATE,
            codes_fft,
        )
        if correlation_search is not None:
            doppler_rate = GPS_CA_CHIP_RATE * (
                1.0 + float(doppler) / GPS_L1_FREQUENCY
            )
            corrected_low_rate, corrected_num_codes = _integrate_code_bins(
                baseband, sample_rate, doppler_rate
            )
            correlations = _acquisition_correlations(
                corrected_low_rate,
                corrected_num_codes,
                float(doppler),
                doppler_rate,
                codes_fft,
            )
            correlation_search[bin_index] = correlations
        peaks = correlations.max(axis=1)
        peak_indices = correlations.argmax(axis=1)
        noise_power += np.square(correlations, dtype=np.float64).sum(axis=1)
        noise_samples += code_length
        for satellite in range(32):
            magnitude, location = _interpolate_max3(
                correlations[satellite],
                peak_indices[satellite],
            )
            if magnitude > best_magnitude[satellite]:
                best_magnitude[satellite] = magnitude
                best_peak_power[satellite] = peaks[satellite] ** 2
                best_phase[satellite] = location
                best_doppler[satellite] = doppler
                best_bin[satellite] = bin_index

    # Rayleigh magnitudes have E[|x|^2] = 2*sigma^2; exclude the winning peak.
    satellite_sigma = np.sqrt(
        (noise_power - best_peak_power) / (2.0 * (noise_samples - 1))
    )
    peak_ratios = np.divide(
        best_magnitude,
        satellite_sigma,
        out=np.zeros_like(best_magnitude),
        where=satellite_sigma > 0.0,
    )
    search_size = doppler_bins.size * code_length
    # Correct the false-alarm probability for every Doppler/code hypothesis.
    false_alarm_probability = 1.0e-5
    log_no_hit = np.log1p(-false_alarm_probability) / search_size
    detection_threshold = np.sqrt(-2.0 * np.log(-np.expm1(log_no_hit)))
    hits = np.flatnonzero(peak_ratios > detection_threshold)
    if correlation_search is None and hits.size:
        refinements: dict[int, list[int]] = {}
        for satellite in hits:
            for bin_index in range(
                max(0, int(best_bin[satellite]) - 1),
                min(doppler_bins.size, int(best_bin[satellite]) + 2),
            ):
                refinements.setdefault(bin_index, []).append(int(satellite))

        for satellite in hits:
            best_magnitude[satellite] = 0.0
            best_peak_power[satellite] = 0.0
        for bin_index, satellites in refinements.items():
            doppler = float(doppler_bins[bin_index])
            doppler_rate = GPS_CA_CHIP_RATE * (
                1.0 + doppler / GPS_L1_FREQUENCY
            )
            corrected_low_rate, corrected_num_codes = _integrate_code_bins(
                baseband, sample_rate, doppler_rate
            )
            correlations = _acquisition_correlations(
                corrected_low_rate,
                corrected_num_codes,
                doppler,
                doppler_rate,
                codes_fft,
            )
            peaks = correlations.max(axis=1)
            peak_indices = correlations.argmax(axis=1)
            for satellite in satellites:
                magnitude, location = _interpolate_max3(
                    correlations[satellite],
                    peak_indices[satellite],
                )
                if magnitude > best_magnitude[satellite]:
                    best_magnitude[satellite] = magnitude
                    best_peak_power[satellite] = peaks[satellite] ** 2
                    best_phase[satellite] = location
                    best_doppler[satellite] = doppler

        satellite_sigma = np.sqrt(
            (noise_power - best_peak_power) / (2.0 * (noise_samples - 1))
        )
        peak_ratios = np.divide(
            best_magnitude,
            satellite_sigma,
            out=np.zeros_like(best_magnitude),
            where=satellite_sigma > 0.0,
        )
        hits = np.flatnonzero(peak_ratios > detection_threshold)

    code_phase = (
        code_length / GPS_CA_CHIP_RATE
        - best_phase[hits] / GPS_CA_CHIP_RATE
    )
    ambiguity = np.full(
        hits.size, code_length / GPS_CA_CHIP_RATE, dtype=REAL
    )
    cn0 = 10.0 * np.log10((peak_ratios[hits] ** 2) / (2.0 * duration))
    return Acquisition(
        prn=(hits + 1).astype(np.int16),
        code_phase=code_phase.astype(REAL),
        ambiguity=ambiguity,
        doppler=best_doppler[hits],
        cn0=cn0.astype(REAL, copy=False),
        doppler_bins=doppler_bins if retain_correlations else None,
        correlation=(
            correlation_search.transpose(1, 0, 2).copy()
            if correlation_search is not None
            else None
        ),
    )
