import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .constants import (
    DOPPLER_PREINTEGRATION_DURATION,
    GPS_L1_FREQUENCY,
    TRACKING_CORRELATION_DURATION,
)
from .correlation import (
    _doppler_preintegration_sample_count,
    correlate_tracking_window,
)
from .io import load_samples_sxnsr_at_sample
from .kalman import EkfState, propagate_ekf, update_ekf
from .models import SnapshotSolution, TrackingEpoch, TrackingResult
from .navigation import SPEED_OF_LIGHT
from .prediction import (
    bit_aligned_tracking_window,
    predict_satellite,
    project_measurement_to_sample_time,
)


ProgressCallback = Callable[[float, float], None]


def _sample_count(filename: str | Path) -> int:
    return int(Path(filename).stat().st_size * 4)


def _initial_ekf_state(initial: SnapshotSolution) -> EkfState:
    return EkfState(
        value=np.concatenate(
            (
                initial.position,
                initial.velocity,
                np.array([initial.clock_bias, initial.clock_drift]),
            )
        ).astype(np.float64),
        covariance=np.diag(
            [
                100.0**2,
                100.0**2,
                100.0**2,
                10.0**2,
                10.0**2,
                10.0**2,
                100.0**2,
                10.0**2,
            ]
        ),
    )


def _validate_tracking_request(
    sample_rate: float,
    intermediate_frequency: float,
    duration: float,
    update_interval: float,
    initial: SnapshotSolution,
    doppler_preintegration_duration: float,
) -> None:
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError("tracking duration must be finite and non-negative")
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample rate must be finite and positive")
    if not np.isfinite(intermediate_frequency):
        raise ValueError("intermediate frequency must be finite")
    if not np.isfinite(update_interval) or update_interval <= 0.0:
        raise ValueError("update interval must be finite and positive")
    if not initial.ephemerides:
        raise ValueError("initial solution contains no tracked satellites")
    if round(sample_rate * TRACKING_CORRELATION_DURATION) < 2:
        raise ValueError("sample rate is too low for 20 ms tracking correlation")
    _doppler_preintegration_sample_count(sample_rate, doppler_preintegration_duration)


def track_vector(
    filename: str | Path,
    sample_rate: float,
    intermediate_frequency: float,
    initial: SnapshotSolution,
    initial_sample_time: float,
    duration: float,
    update_interval: float = 0.1,
    retain_correlations: bool = False,
    progress_callback: ProgressCallback | None = None,
    *,
    doppler_preintegration_duration: float = DOPPLER_PREINTEGRATION_DURATION,
) -> TrackingResult:
    """Run streaming vector tracking from a snapshot-derived initial fix."""
    _validate_tracking_request(
        sample_rate,
        intermediate_frequency,
        duration,
        update_interval,
        initial,
        doppler_preintegration_duration,
    )
    if duration == 0.0:
        return TrackingResult(initial, initial_sample_time, ())

    available_samples = _sample_count(filename)
    state = _initial_ekf_state(initial)
    epoch_count = int(np.floor(duration / update_interval))
    epochs: list[TrackingEpoch] = []
    previous_tow = initial.tow
    sample_tow_origin = initial.tow - initial_sample_time
    worker_count = min(len(initial.ephemerides), os.cpu_count() or 1, 8)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for epoch_index in range(1, epoch_count + 1):
            elapsed = epoch_index * update_interval
            if progress_callback is not None:
                progress_callback(elapsed, duration)

            desired_sample_time = initial_sample_time + elapsed
            center_sample = int(round(desired_sample_time * sample_rate))
            sample_time = center_sample / sample_rate
            tow = initial.tow + sample_time - initial_sample_time
            propagate_ekf(state, tow - previous_tow)
            predictions = [
                predict_satellite(
                    state.value,
                    tow,
                    ephemeris,
                    initial.alpha,
                    initial.beta,
                    initial.day_of_year,
                )
                for ephemeris in initial.ephemerides
            ]
            windows = [
                bit_aligned_tracking_window(
                    sample_time,
                    prediction,
                    sample_rate,
                    sample_tow_origin=sample_tow_origin,
                )
                for prediction in predictions
            ]
            buffer_starts = [
                window.first_sample for window in windows
            ]
            buffer_ends = [
                window.first_sample + window.sample_count
                for window in windows
            ]
            epoch_buffer_start = min(buffer_starts)
            epoch_buffer_end = max(buffer_ends)
            if epoch_buffer_start < 0 or epoch_buffer_end > available_samples:
                raise ValueError(
                    "tracking duration exceeds the available samples file range"
                )
            epoch_samples = load_samples_sxnsr_at_sample(
                filename,
                epoch_buffer_start,
                epoch_buffer_end - epoch_buffer_start,
            )
            futures = [
                executor.submit(
                    correlate_tracking_window,
                    epoch_samples[
                        buffer_start - epoch_buffer_start :
                        buffer_end - epoch_buffer_start
                    ],
                    sample_rate,
                    intermediate_frequency,
                    ephemeris.prn,
                    window.center_tow,
                    -GPS_L1_FREQUENCY
                    / SPEED_OF_LIGHT
                    * (
                        prediction.range_rate
                        + prediction.range_acceleration
                        * (window.center_sample_time - sample_time)
                    ),
                    retain_correlations,
                    sample_tow_origin=sample_tow_origin,
                    predicted_doppler_rate=(
                        -GPS_L1_FREQUENCY
                        / SPEED_OF_LIGHT
                        * prediction.range_acceleration
                    ),
                    doppler_preintegration_duration=doppler_preintegration_duration,
                )
                for ephemeris, prediction, window, buffer_start, buffer_end in zip(
                    initial.ephemerides,
                    predictions,
                    windows,
                    buffer_starts,
                    buffer_ends,
                )
            ]
            measurements = [
                project_measurement_to_sample_time(
                    future.result(),
                    prediction,
                    window,
                    sample_time,
                    doppler_rate=(
                        -GPS_L1_FREQUENCY
                        / SPEED_OF_LIGHT
                        * prediction.range_acceleration
                    ),
                )
                for future, prediction, window in zip(
                    futures, predictions, windows
                )
            ]
            valid_predictions = [
                prediction
                for prediction, measurement in zip(predictions, measurements)
                if measurement.valid
            ]
            valid_measurements = [
                measurement for measurement in measurements if measurement.valid
            ]
            update_ekf(
                state,
                valid_predictions,
                valid_measurements,
                sample_rate,
                sample_tow_origin=sample_tow_origin,
            )
            epochs.append(
                TrackingEpoch(
                    sample_time=sample_time,
                    tow=tow,
                    position=state.value[:3].copy(),
                    velocity=state.value[3:6].copy(),
                    clock_bias=float(state.value[6]),
                    clock_drift=float(state.value[7]),
                    measurements=tuple(measurements),
                )
            )
            previous_tow = tow

    return TrackingResult(initial, initial_sample_time, tuple(epochs))
