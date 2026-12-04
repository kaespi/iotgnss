import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .constants import GPS_L1_FREQUENCY, TRACKING_CORRELATION_DURATION
from .correlation import correlate_tracking_window
from .io import load_samples_sxnsr_at_sample
from .kalman import EkfState, propagate_ekf, update_ekf
from .models import SnapshotSolution, TrackingEpoch, TrackingResult
from .navigation import SPEED_OF_LIGHT
from .prediction import bit_aligned_tracking_window, predict_satellite, project_measurement_to_sample_time
from .settings import CorrelationSettings, TrackingSettings

ProgressCallback = Callable[[float, float], None]


def _sample_count(filename: str | Path) -> int:
    return int(Path(filename).stat().st_size * 4)


def _initial_ekf_state(initial: SnapshotSolution) -> EkfState:
    return EkfState(
        value=np.concatenate(
            (initial.position, initial.velocity, np.array([initial.clock_bias, initial.clock_drift]))
        ).astype(np.float64),
        covariance=np.diag([100.0**2, 100.0**2, 100.0**2, 10.0**2, 10.0**2, 10.0**2, 100.0**2, 10.0**2]),
    )


def _validate_tracking_request(
    sample_rate: float,
    intermediate_frequency: float,
    duration: float,
    initial: SnapshotSolution,
    settings: TrackingSettings,
) -> None:
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError("tracking duration must be finite and non-negative")
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample rate must be finite and positive")
    if not np.isfinite(intermediate_frequency):
        raise ValueError("intermediate frequency must be finite")
    if not initial.tracking_ephemerides:
        raise ValueError("initial solution contains no tracking ephemerides")
    if round(sample_rate * TRACKING_CORRELATION_DURATION) < 2:
        raise ValueError("sample rate is too low for 20 ms tracking correlation")
    settings.correlation.block_sample_count(sample_rate)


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
    doppler_preintegration_duration: float | None = None,
    settings: TrackingSettings | None = None,
) -> TrackingResult:
    """Run streaming vector tracking from a snapshot-derived initial fix."""
    if settings is None:
        settings = TrackingSettings(
            update_interval=update_interval,
            retain_correlations=retain_correlations,
            correlation=(
                CorrelationSettings()
                if doppler_preintegration_duration is None
                else CorrelationSettings(doppler_preintegration_duration)
            ),
        )
    elif update_interval != 0.1 or retain_correlations or doppler_preintegration_duration is not None:
        raise ValueError("provide either tracking settings or individual tracking options")
    _validate_tracking_request(sample_rate, intermediate_frequency, duration, initial, settings)
    if duration == 0.0:
        return TrackingResult(initial, initial_sample_time, ())

    available_samples = _sample_count(filename)
    state = _initial_ekf_state(initial)
    epoch_count = int(np.floor(duration / settings.update_interval))
    epochs: list[TrackingEpoch] = []
    previous_tow = initial.tow
    sample_tow_origin = initial.tow - initial_sample_time
    tracking_ephemerides = initial.tracking_ephemerides
    elevation_mask = np.deg2rad(settings.elevation_mask_degrees)
    worker_count = min(len(tracking_ephemerides), os.cpu_count() or 1, 8)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for epoch_index in range(1, epoch_count + 1):
            elapsed = epoch_index * settings.update_interval
            if progress_callback is not None:
                progress_callback(elapsed, duration)

            desired_sample_time = initial_sample_time + elapsed
            epoch_sample = int(round(desired_sample_time * sample_rate))
            sample_time = epoch_sample / sample_rate
            tow = initial.tow + sample_time - initial_sample_time
            propagate_ekf(state, tow - previous_tow)
            candidate_predictions = [
                predict_satellite(state.value, tow, ephemeris, initial.alpha, initial.beta, initial.day_of_year)
                for ephemeris in tracking_ephemerides
            ]
            visible = [
                (ephemeris, prediction)
                for ephemeris, prediction in zip(tracking_ephemerides, candidate_predictions)
                if prediction.elevation >= elevation_mask
            ]
            visible_ephemerides = [entry[0] for entry in visible]
            predictions = [entry[1] for entry in visible]
            if not predictions:
                epochs.append(
                    TrackingEpoch(
                        sample_time=sample_time,
                        tow=tow,
                        position=state.value[:3].copy(),
                        velocity=state.value[3:6].copy(),
                        clock_bias=float(state.value[6]),
                        clock_drift=float(state.value[7]),
                        measurements=(),
                    )
                )
                previous_tow = tow
                continue
            windows = [
                bit_aligned_tracking_window(sample_time, prediction, sample_rate, sample_tow_origin=sample_tow_origin)
                for prediction in predictions
            ]
            buffer_starts = [window.first_sample for window in windows]
            buffer_ends = [window.first_sample + window.sample_count for window in windows]
            epoch_buffer_start = min(buffer_starts)
            epoch_buffer_end = max(buffer_ends)
            if epoch_buffer_start < 0 or epoch_buffer_end > available_samples:
                raise ValueError("tracking duration exceeds the available samples file range")
            epoch_samples = load_samples_sxnsr_at_sample(
                filename, epoch_buffer_start, epoch_buffer_end - epoch_buffer_start
            )
            futures = [
                executor.submit(
                    correlate_tracking_window,
                    epoch_samples[buffer_start - epoch_buffer_start : buffer_end - epoch_buffer_start],
                    sample_rate,
                    intermediate_frequency,
                    ephemeris.prn,
                    window.tow,
                    -GPS_L1_FREQUENCY
                    / SPEED_OF_LIGHT
                    * (prediction.range_rate + prediction.range_acceleration * (window.sample_time - sample_time)),
                    settings.retain_correlations,
                    sample_tow_origin=sample_tow_origin,
                    predicted_doppler_rate=(-GPS_L1_FREQUENCY / SPEED_OF_LIGHT * prediction.range_acceleration),
                    settings=settings.correlation,
                )
                for ephemeris, prediction, window, buffer_start, buffer_end in zip(
                    visible_ephemerides, predictions, windows, buffer_starts, buffer_ends
                )
            ]
            measurements = [
                project_measurement_to_sample_time(
                    future.result(),
                    prediction,
                    window,
                    sample_time,
                    doppler_rate=(-GPS_L1_FREQUENCY / SPEED_OF_LIGHT * prediction.range_acceleration),
                )
                for future, prediction, window in zip(futures, predictions, windows)
            ]
            valid_predictions = [
                prediction for prediction, measurement in zip(predictions, measurements) if measurement.valid
            ]
            valid_measurements = [measurement for measurement in measurements if measurement.valid]
            update_ekf(state, valid_predictions, valid_measurements, sample_rate, sample_tow_origin=sample_tow_origin)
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
