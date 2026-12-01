import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .codes import gps_l1_ca
from .io import load_samples_sxnsr_at_sample
from .navigation import (
    SPEED_OF_LIGHT,
    Ephemeris,
    _azimuth_elevation,
    _mops_mapping_function,
    _mops_zenith_delay,
    earth_rotation_compensation,
    ecef_to_geodetic,
    ionospheric_delay,
    satellite_position,
)
from .receiver import InitialReceiverSolution


GPS_L1_FREQUENCY = 1.57542e9
GPS_CA_CHIP_RATE = 1.023e6
GPS_CA_CODE_LENGTH = 1023
GPS_CA_CODE_PERIOD = GPS_CA_CODE_LENGTH / GPS_CA_CHIP_RATE
TRACKING_CORRELATION_DURATION = 0.02
CODE_TAP_OFFSETS = np.arange(-10, 11, dtype=np.int16)
DOPPLER_OFFSETS = np.arange(-100.0, 100.1, 5.0, dtype=np.float32)
NOISE_TAP_OFFSETS = np.array(
    [-512, -256, -128, -64, 64, 128, 256, 512],
    dtype=np.int32,
)
MAXIMUM_TRACKING_TAP = int(
    max(np.max(np.abs(CODE_TAP_OFFSETS)), np.max(np.abs(NOISE_TAP_OFFSETS)))
)


@dataclass(frozen=True)
class SatellitePrediction:
    pseudorange: float
    doppler: float
    code_phase: float
    unit_los: NDArray[np.float64]
    elevation: float


@dataclass(frozen=True)
class TrackingMeasurement:
    prn: int
    code_phase: float
    doppler: float
    cn0: float
    peak_ratio: float
    valid: bool
    code_correlation: NDArray[np.float32] | None = None
    doppler_correlation: NDArray[np.float32] | None = None


@dataclass(frozen=True)
class TrackingEpoch:
    sample_time: float
    tow: float
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]
    clock_bias: float
    clock_drift: float
    measurements: tuple[TrackingMeasurement, ...]


@dataclass(frozen=True)
class TrackingResult:
    initial: InitialReceiverSolution
    initial_sample_time: float
    epochs: tuple[TrackingEpoch, ...]

    @property
    def prns(self) -> NDArray[np.int16]:
        return np.asarray([eph.prn for eph in self.initial.ephemerides], dtype=np.int16)


@dataclass
class _EkfState:
    value: NDArray[np.float64]
    covariance: NDArray[np.float64]


@dataclass(frozen=True)
class _TrackingWindow:
    first_sample: int
    sample_count: int
    center_sample_time: float
    center_code_phase: float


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
) -> NDArray[np.int8]:
    code_rate = GPS_CA_CHIP_RATE * (1.0 + doppler / GPS_L1_FREQUENCY)
    time = relative_time + tap_samples / sample_rate
    phase = code_phase * GPS_CA_CHIP_RATE + time * code_rate
    code_indices = np.mod(np.floor(phase), GPS_CA_CODE_LENGTH).astype(np.int32)
    code = gps_l1_ca(prn)[0] if satellite_code is None else satellite_code
    return code[code_indices]


def correlate_tracking_window(
    samples: NDArray[np.float32],
    sample_rate: float,
    intermediate_frequency: float,
    prn: int,
    predicted_code_phase: float,
    predicted_doppler: float,
    retain_correlations: bool = False,
    correlation_sample_count: int | None = None,
) -> TrackingMeasurement:
    """Measure code phase and Doppler around a single predicted PRN.

    When ``correlation_sample_count`` is supplied, ``samples`` must contain
    that many correlation samples plus ``MAXIMUM_TRACKING_TAP`` samples on
    both sides. Each tap then starts on its own replica edge by using a data
    window shifted in the opposite direction.
    """
    if correlation_sample_count is None:
        sample_count = samples.size
        tap_margin = 0
    else:
        sample_count = correlation_sample_count
        tap_margin = MAXIMUM_TRACKING_TAP
        expected_samples = sample_count + 2 * tap_margin
        if samples.size != expected_samples:
            raise ValueError(
                "extended tracking samples must include the full tap margin"
            )
    if sample_count < 2:
        raise ValueError("tracking correlation needs at least two samples")

    satellite_code = gps_l1_ca(prn)[0]
    replica_code_phase = np.mod(
        predicted_code_phase + 1.0 / GPS_CA_CHIP_RATE,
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
    )

    baseband_time = (
        np.arange(samples.size) - tap_margin - sample_count // 2
    ) / sample_rate
    extended_baseband = np.asarray(samples, dtype=np.float32) * np.exp(
        1j
        * 2.0
        * np.pi
        * baseband_time
        * (intermediate_frequency + predicted_doppler)
    ).astype(np.complex64)

    def tap_data(tap: int) -> NDArray[np.complex64]:
        if tap_margin == 0:
            return extended_baseband
        start = tap_margin - tap
        return extended_baseband[start : start + sample_count]

    def tap_code(tap: int) -> NDArray[np.int8]:
        start = code_margin if tap_margin > 0 else code_margin + tap
        return extended_code[start : start + sample_count]

    prompt_data = tap_data(0)
    prompt_code = tap_code(0)
    relative_time = (
        np.arange(sample_count, dtype=np.float64) - sample_count // 2
    ) / sample_rate
    doppler_phase_rate = 1j * 2.0 * np.pi * relative_time

    code_correlation = np.empty(CODE_TAP_OFFSETS.size, dtype=np.float32)
    for index, tap in enumerate(CODE_TAP_OFFSETS):
        code_correlation[index] = abs(
            np.dot(tap_data(int(tap)), tap_code(int(tap)))
        )

    doppler_correlation = np.empty(DOPPLER_OFFSETS.size, dtype=np.float32)
    for index, offset in enumerate(DOPPLER_OFFSETS):
        frequency_mixer = np.exp(
            float(offset) * doppler_phase_rate
        ).astype(np.complex64)
        doppler_correlation[index] = abs(
            np.dot(prompt_data * frequency_mixer, prompt_code)
        )

    noise_correlation = np.empty(NOISE_TAP_OFFSETS.size, dtype=np.float32)
    for index, tap in enumerate(NOISE_TAP_OFFSETS):
        noise_correlation[index] = abs(
            np.dot(tap_data(int(tap)), tap_code(int(tap)))
        )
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
        code_peak / post_correlation_sigma if post_correlation_sigma > 0.0 else 0.0
    )
    doppler_ratio = (
        doppler_peak / post_correlation_sigma
        if post_correlation_sigma > 0.0
        else 0.0
    )
    peak_ratio = min(code_ratio, doppler_ratio)
    hypotheses = CODE_TAP_OFFSETS.size + DOPPLER_OFFSETS.size
    false_alarm_probability = 1.0e-5
    log_no_hit = np.log1p(-false_alarm_probability) / hypotheses
    detection_threshold = np.sqrt(-2.0 * np.log(-np.expm1(log_no_hit)))
    valid = peak_ratio > detection_threshold
    duration = sample_count / sample_rate
    cn0 = (
        10.0 * np.log10(peak_ratio**2 / (2.0 * duration))
        if peak_ratio > 0.0
        else -np.inf
    )
    chip_time_scale = 1.0 + predicted_doppler / GPS_L1_FREQUENCY
    code_phase = np.mod(
        replica_code_phase
        + code_location * chip_time_scale / sample_rate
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


def _atmospheric_delay(
    tow: float,
    receiver: NDArray[np.float64],
    line_of_sight: NDArray[np.float64],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    day_of_year: int,
) -> tuple[float, float]:
    latitude, longitude, altitude = ecef_to_geodetic(receiver)
    azimuth, elevation = _azimuth_elevation(receiver, -line_of_sight)
    ionosphere = ionospheric_delay(
        tow, alpha, beta, azimuth, elevation, latitude, longitude
    )
    wet, dry = _mops_zenith_delay(latitude, altitude, day_of_year)
    troposphere = _mops_mapping_function(elevation) * (wet + dry)
    return ionosphere + troposphere, elevation


def _predict_satellite(
    state: NDArray[np.float64],
    tow: float,
    ephemeris: Ephemeris,
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    day_of_year: int,
    sample_elapsed: float = 0.0,
) -> SatellitePrediction:
    position = state[:3]
    velocity = state[3:6]
    clock_bias = state[6]
    clock_drift = state[7]
    transmit_time = tow - 0.075
    satellite = None
    satellite_clock_bias = 0.0
    satellite_velocity = np.zeros(3)
    satellite_clock_drift = 0.0
    line_of_sight = np.zeros(3)

    for _ in range(4):
        (
            satellite,
            satellite_clock_bias,
            satellite_velocity,
            satellite_clock_drift,
        ) = satellite_position(transmit_time, ephemeris)
        satellite = earth_rotation_compensation(
            satellite, np.linalg.norm(position - satellite) / SPEED_OF_LIGHT
        )
        line_of_sight = position - satellite
        geometric_range = float(np.linalg.norm(line_of_sight))
        transmit_time = tow - (
            geometric_range + clock_bias - SPEED_OF_LIGHT * satellite_clock_bias
        ) / SPEED_OF_LIGHT

    geometric_range = float(np.linalg.norm(line_of_sight))
    unit_los = line_of_sight / geometric_range
    atmospheric_delay, elevation = _atmospheric_delay(
        tow,
        position,
        line_of_sight,
        alpha,
        beta,
        day_of_year,
    )
    pseudorange = (
        geometric_range
        + clock_bias
        - SPEED_OF_LIGHT * satellite_clock_bias
        + atmospheric_delay
    )
    range_rate = (
        unit_los @ (velocity - satellite_velocity)
        + clock_drift
        - SPEED_OF_LIGHT * satellite_clock_drift
    )
    doppler = -GPS_L1_FREQUENCY / SPEED_OF_LIGHT * range_rate
    code_phase = np.mod(
        sample_elapsed - pseudorange / SPEED_OF_LIGHT,
        GPS_CA_CODE_PERIOD,
    )
    return SatellitePrediction(
        pseudorange=float(pseudorange),
        doppler=float(doppler),
        code_phase=float(code_phase),
        unit_los=unit_los,
        elevation=float(elevation),
    )


def _propagate_ekf(state: _EkfState, elapsed: float) -> None:
    transition = np.eye(8)
    transition[:3, 3:6] = np.eye(3) * elapsed
    transition[6, 7] = elapsed
    process_noise = np.zeros((8, 8))
    acceleration_noise = 2.0**2
    clock_acceleration_noise = 1.0**2
    process_noise[0:3, 0:3] = np.eye(3) * (
        acceleration_noise * elapsed**4 / 4.0
    )
    process_noise[0:3, 3:6] = np.eye(3) * (
        acceleration_noise * elapsed**3 / 2.0
    )
    process_noise[3:6, 0:3] = process_noise[0:3, 3:6]
    process_noise[3:6, 3:6] = np.eye(3) * acceleration_noise * elapsed**2
    process_noise[6, 6] = clock_acceleration_noise * elapsed**4 / 4.0
    process_noise[6, 7] = clock_acceleration_noise * elapsed**3 / 2.0
    process_noise[7, 6] = process_noise[6, 7]
    process_noise[7, 7] = clock_acceleration_noise * elapsed**2
    state.value = transition @ state.value
    state.covariance = (
        transition @ state.covariance @ transition.T + process_noise
    )


def _update_ekf(
    state: _EkfState,
    predictions: list[SatellitePrediction],
    measurements: list[TrackingMeasurement],
    sample_rate: float,
    sample_elapsed: float,
) -> None:
    if not measurements:
        return

    residuals: list[float] = []
    rows: list[NDArray[np.float64]] = []
    variances: list[float] = []
    for prediction, measurement in zip(predictions, measurements):
        cycle = np.round(
            (
                sample_elapsed
                - measurement.code_phase
                - prediction.pseudorange / SPEED_OF_LIGHT
            )
            / GPS_CA_CODE_PERIOD
        )
        measured_pseudorange = (
            sample_elapsed - cycle * GPS_CA_CODE_PERIOD - measurement.code_phase
        ) * SPEED_OF_LIGHT
        residuals.append(measured_pseudorange - prediction.pseudorange)
        pseudorange_row = np.zeros(8)
        pseudorange_row[:3] = prediction.unit_los
        pseudorange_row[6] = 1.0
        rows.append(pseudorange_row)
        ratio = max(measurement.peak_ratio, 1.0)
        variances.append(
            max((SPEED_OF_LIGHT / sample_rate / ratio) ** 2, 5.0**2)
        )

        residuals.append(measurement.doppler - prediction.doppler)
        doppler_row = np.zeros(8)
        doppler_row[3:6] = (
            -GPS_L1_FREQUENCY / SPEED_OF_LIGHT * prediction.unit_los
        )
        doppler_row[7] = -GPS_L1_FREQUENCY / SPEED_OF_LIGHT
        rows.append(doppler_row)
        variances.append(max((5.0 / ratio) ** 2, 0.01**2))

    observation = np.asarray(rows)
    residual = np.asarray(residuals)
    covariance = np.diag(variances)
    innovation_covariance = (
        observation @ state.covariance @ observation.T + covariance
    )
    gain = np.linalg.solve(
        innovation_covariance,
        observation @ state.covariance,
    ).T
    correction = gain @ residual
    state.value += correction
    identity = np.eye(8) - gain @ observation
    state.covariance = (
        identity @ state.covariance @ identity.T
        + gain @ covariance @ gain.T
    )


def _sample_count(filename: str | Path) -> int:
    size = Path(filename).stat().st_size
    return int(size * 4)


def _bit_aligned_tracking_window(
    desired_sample_time: float,
    desired_tow: float,
    prediction: SatellitePrediction,
    sample_rate: float,
) -> _TrackingWindow:
    code_time_scale = 1.0 + prediction.doppler / GPS_L1_FREQUENCY
    transmit_time = desired_tow - prediction.pseudorange / SPEED_OF_LIGHT
    bit_phase = np.mod(transmit_time, TRACKING_CORRELATION_DURATION)
    edge_time = desired_sample_time - bit_phase / code_time_scale
    next_edge_time = edge_time + TRACKING_CORRELATION_DURATION / code_time_scale
    first_sample = ceil(edge_time * sample_rate - 1.0e-9)
    stop_sample = ceil(next_edge_time * sample_rate - 1.0e-9)
    sample_count = stop_sample - first_sample
    if sample_count < 2:
        raise ValueError("sample rate is too low for 20 ms tracking correlation")
    center_sample_time = (first_sample + sample_count // 2) / sample_rate
    center_code_phase = np.mod(
        prediction.code_phase
        + (center_sample_time - desired_sample_time) * code_time_scale,
        GPS_CA_CODE_PERIOD,
    )
    return _TrackingWindow(
        first_sample=first_sample,
        sample_count=sample_count,
        center_sample_time=center_sample_time,
        center_code_phase=float(center_code_phase),
    )


def _project_measurement_to_sample_time(
    measurement: TrackingMeasurement,
    prediction: SatellitePrediction,
    window: _TrackingWindow,
    sample_time: float,
) -> TrackingMeasurement:
    code_time_scale = 1.0 + prediction.doppler / GPS_L1_FREQUENCY
    projected_code_phase = np.mod(
        measurement.code_phase
        + (sample_time - window.center_sample_time) * code_time_scale,
        GPS_CA_CODE_PERIOD,
    )
    return replace(measurement, code_phase=float(projected_code_phase))


def track_receiver(
    filename: str | Path,
    sample_rate: float,
    intermediate_frequency: float,
    initial: InitialReceiverSolution,
    initial_sample_time: float,
    duration: float,
    update_interval: float = 0.1,
    retain_correlations: bool = False,
) -> TrackingResult:
    """Run a streaming 20 ms vector-tracking loop from an initial fix."""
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
    if duration == 0.0:
        return TrackingResult(initial, initial_sample_time, ())

    minimum_correlation_samples = int(
        round(sample_rate * TRACKING_CORRELATION_DURATION)
    )
    if minimum_correlation_samples < 2:
        raise ValueError("sample rate is too low for 20 ms tracking correlation")
    available_samples = _sample_count(filename)
    state = _EkfState(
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
    epoch_count = int(np.floor(duration / update_interval))
    epochs: list[TrackingEpoch] = []
    previous_tow = initial.tow
    worker_count = min(len(initial.ephemerides), os.cpu_count() or 1, 8)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        next_epoch_progress_update = 1
        for epoch_index in range(1, epoch_count + 1):
            if epoch_index >= next_epoch_progress_update:
                print(f"Progress: {(epoch_index-1) * update_interval:.1f}s/{duration:.1f}s")
                next_epoch_progress_update += round(1.0 / update_interval)

            desired_sample_time = initial_sample_time + epoch_index * update_interval
            center_sample = int(round(desired_sample_time * sample_rate))
            sample_time = center_sample / sample_rate
            tow = initial.tow + sample_time - initial_sample_time
            _propagate_ekf(state, tow - previous_tow)
            predictions = [
                _predict_satellite(
                    state.value,
                    tow,
                    ephemeris,
                    initial.alpha,
                    initial.beta,
                    initial.day_of_year,
                    sample_time - initial_sample_time,
                )
                for ephemeris in initial.ephemerides
            ]
            windows = [
                _bit_aligned_tracking_window(
                    sample_time,
                    tow,
                    prediction,
                    sample_rate,
                )
                for prediction in predictions
            ]
            buffer_starts = [
                window.first_sample - MAXIMUM_TRACKING_TAP
                for window in windows
            ]
            buffer_ends = [
                (
                    window.first_sample
                    + window.sample_count
                    + MAXIMUM_TRACKING_TAP
                )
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
                        buffer_start
                        - epoch_buffer_start : buffer_end
                        - epoch_buffer_start
                    ],
                    sample_rate,
                    intermediate_frequency,
                    ephemeris.prn,
                    window.center_code_phase,
                    prediction.doppler,
                    retain_correlations,
                    window.sample_count,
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
                _project_measurement_to_sample_time(
                    future.result(),
                    prediction,
                    window,
                    sample_time,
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

            _update_ekf(
                state,
                valid_predictions,
                valid_measurements,
                sample_rate,
                sample_time - initial_sample_time,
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


def save_tracking_solutions(
    tracking: TrackingResult,
    filename: str | Path,
) -> Path:
    """Write tracking navigation epochs and receiver clock state as CSV."""
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample_time_s",
                "tow_s",
                "ecef_x_m",
                "ecef_y_m",
                "ecef_z_m",
                "velocity_x_m_s",
                "velocity_y_m_s",
                "velocity_z_m_s",
                "clock_offset_s",
                "clock_drift",
                "valid_prns",
            ]
        )
        for epoch in tracking.epochs:
            writer.writerow(
                [
                    epoch.sample_time,
                    epoch.tow,
                    *epoch.position,
                    *epoch.velocity,
                    epoch.clock_bias / SPEED_OF_LIGHT,
                    epoch.clock_drift / SPEED_OF_LIGHT,
                    " ".join(
                        str(measurement.prn)
                        for measurement in epoch.measurements
                        if measurement.valid
                    ),
                ]
            )
    return destination


def save_tracking_geojson(
    tracking: TrackingResult,
    filename: str | Path,
) -> Path:
    """Write the tracked trajectory as a WGS84 GeoJSON feature collection."""
    if not tracking.epochs:
        raise ValueError("No tracking epochs are available")

    features: list[dict] = []
    coordinates: list[list[float]] = []
    for epoch_index, epoch in enumerate(tracking.epochs):
        latitude, longitude, altitude = ecef_to_geodetic(epoch.position)
        coordinate = [
            float(np.degrees(longitude)),
            float(np.degrees(latitude)),
            float(altitude),
        ]
        coordinates.append(coordinate)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "epoch": epoch_index,
                    "sample_time_s": float(epoch.sample_time),
                    "tow_s": float(epoch.tow),
                    "ecef_position_m": [float(value) for value in epoch.position],
                    "ecef_velocity_m_s": [float(value) for value in epoch.velocity],
                    "speed_m_s": float(np.linalg.norm(epoch.velocity)),
                    "clock_offset_s": float(epoch.clock_bias / SPEED_OF_LIGHT),
                    "clock_drift": float(epoch.clock_drift / SPEED_OF_LIGHT),
                    "valid_prns": [
                        int(measurement.prn)
                        for measurement in epoch.measurements
                        if measurement.valid
                    ],
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": coordinate,
                },
            }
        )

    if len(coordinates) >= 2:
        features.insert(
            0,
            {
                "type": "Feature",
                "properties": {
                    "name": "GNSS trajectory",
                    "coordinate_reference_system": "WGS84",
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": coordinates,
                },
            },
        )

    document = {"type": "FeatureCollection", "features": features}
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination
