from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .codes import gps_l1_ca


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
    sample_count = samples.size
    if sample_count == 0:
        return np.empty(0, dtype=COMPLEX), 0

    # Float64 is intentionally used here: a float32 sample index cannot
    # represent every entry of a multi-million-sample recording exactly.
    code_phase = np.floor(
        np.arange(sample_count, dtype=REAL) * (chip_rate / sample_rate)
    ).astype(np.int64)
    num_codes = int(np.ceil((int(code_phase[-1]) + 1) / 1023))
    output_length = num_codes * 1023

    carrier_phase = (
        np.arange(sample_count, dtype=REAL) * (2.0 * np.pi * frequency / sample_rate)
    )
    mixer = np.exp(1j * carrier_phase)
    mixed = np.asarray(samples, dtype=REAL) * mixer
    low_rate = np.empty(output_length, dtype=COMPLEX)
    low_rate.real = np.bincount(
        code_phase, weights=mixed.real, minlength=output_length
    ).astype(REAL, copy=False)
    low_rate.imag = np.bincount(
        code_phase, weights=mixed.imag, minlength=output_length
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


def acquire(
    samples: NDArray[np.float32 | np.float64],
    sample_rate: float,
    intermediate_frequency: float,
    doppler_max: float = 4_300.0,
    doppler_batch_size: int = 24,
    retain_correlations: bool = False,
) -> Acquisition:
    """Acquire all GPS C/A signals using batched FFT circular correlations."""
    centered = np.asarray(samples, dtype=REAL)
    centered = centered - centered.mean()

    chip_rate = 1.023e6
    code_length = 1023
    low_rate, num_codes = downsample_mix(
        centered, sample_rate, intermediate_frequency, chip_rate
    )
    if num_codes == 0:
        raise ValueError("Cannot acquire an empty sample stream")

    duration = (samples.size - 1) / sample_rate
    doppler_step = max(1.0, round(1.0 / duration))
    positive_bins = np.arange(doppler_step, abs(doppler_max), doppler_step)
    doppler_bins = np.concatenate(
        ([0.0], np.column_stack((positive_bins, -positive_bins)).ravel())
    ).astype(REAL)

    codes_fft = np.conjugate(np.fft.fft(gps_l1_ca().astype(COMPLEX), axis=1))
    time = np.arange(low_rate.size, dtype=REAL) / chip_rate
    best_magnitude = np.zeros(32, dtype=np.float64)
    best_peak_power = np.zeros(32, dtype=np.float64)
    noise_power = np.zeros(32, dtype=np.float64)
    noise_samples = 0
    best_doppler = np.zeros(32, dtype=REAL)
    best_phase = np.zeros(32, dtype=REAL)
    correlation_search = (
        np.empty((doppler_bins.size, 32, code_length), dtype=REAL)
        if retain_correlations
        else None
    )

    for start in range(0, doppler_bins.size, doppler_batch_size):
        batch = doppler_bins[start : start + doppler_batch_size]
        doppler_mixer = np.exp(
            1j * (2.0 * np.pi * batch[:, None] * time[None, :])
        ).astype(COMPLEX)
        mixed = low_rate[None, :] * doppler_mixer
        coherent = np.sum(
            mixed.reshape(batch.size, num_codes, code_length), axis=1, dtype=COMPLEX
        )
        signal_fft = np.fft.fft(coherent, axis=1)
        correlations = np.abs(
            np.fft.ifft(
                signal_fft[:, None, :] * codes_fft[None, :, :],
                axis=2,
            )
        )
        if correlation_search is not None:
            correlation_search[start : start + batch.size] = correlations

        peaks = correlations.max(axis=2)
        peak_indices = correlations.argmax(axis=2)
        noise_power += np.square(correlations, dtype=np.float64).sum(axis=(0, 2))
        noise_samples += batch.size * code_length
        for bin_index in range(batch.size):
            for satellite in range(32):
                magnitude, location = _interpolate_max3(
                    correlations[bin_index, satellite],
                    peak_indices[bin_index, satellite],
                )
                if magnitude > best_magnitude[satellite]:
                    best_magnitude[satellite] = magnitude
                    best_peak_power[satellite] = peaks[bin_index, satellite] ** 2
                    best_phase[satellite] = location
                    best_doppler[satellite] = batch[bin_index]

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
    code_phase = code_length / chip_rate - best_phase[hits] / chip_rate
    ambiguity = np.full(hits.size, code_length / chip_rate, dtype=REAL)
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
