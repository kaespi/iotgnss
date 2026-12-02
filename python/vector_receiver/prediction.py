from dataclasses import dataclass, replace
from math import ceil

import numpy as np
from numpy.typing import NDArray

from .constants import (
    GPS_CA_CODE_PERIOD,
    TRACKING_CORRELATION_DURATION,
)
from .models import SatellitePrediction, TrackingMeasurement
from .navigation import (
    SPEED_OF_LIGHT,
    Ephemeris,
    azimuth_elevation,
    earth_rotation_compensation,
    ecef_to_geodetic,
    ionospheric_delay,
    mops_mapping_function,
    mops_zenith_delay,
    satellite_position,
)


@dataclass(frozen=True)
class TrackingWindow:
    first_sample: int
    sample_count: int
    center_sample_time: float
    center_tow: float


def _atmospheric_delay(
    tow: float,
    receiver: NDArray[np.float64],
    line_of_sight: NDArray[np.float64],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    day_of_year: int,
) -> tuple[float, float]:
    latitude, longitude, altitude = ecef_to_geodetic(receiver)
    azimuth, elevation = azimuth_elevation(receiver, -line_of_sight)
    ionosphere = ionospheric_delay(
        tow, alpha, beta, azimuth, elevation, latitude, longitude
    )
    wet, dry = mops_zenith_delay(latitude, altitude, day_of_year)
    troposphere = mops_mapping_function(elevation) * (wet + dry)
    return ionosphere + troposphere, elevation


def predict_satellite(
    state: NDArray[np.float64],
    tow: float,
    ephemeris: Ephemeris,
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    day_of_year: int,
) -> SatellitePrediction:
    pseudorange, range_rate, unit_los, elevation = _prediction_components(
        state, tow, ephemeris, alpha, beta, day_of_year
    )
    acceleration_interval = 1.0
    previous_state = state.copy()
    previous_state[:3] -= state[3:6] * acceleration_interval
    previous_state[6] -= state[7] * acceleration_interval
    next_state = state.copy()
    next_state[:3] += state[3:6] * acceleration_interval
    next_state[6] += state[7] * acceleration_interval
    _, previous_range_rate, _, _ = _prediction_components(
        previous_state,
        tow - acceleration_interval,
        ephemeris,
        alpha,
        beta,
        day_of_year,
    )
    _, next_range_rate, _, _ = _prediction_components(
        next_state,
        tow + acceleration_interval,
        ephemeris,
        alpha,
        beta,
        day_of_year,
    )
    range_acceleration = (
        next_range_rate - previous_range_rate
    ) / (2.0 * acceleration_interval)
    return SatellitePrediction(
        tow=float(tow - pseudorange / SPEED_OF_LIGHT),
        range_rate=float(range_rate),
        unit_los=unit_los,
        elevation=float(elevation),
        range_acceleration=float(range_acceleration),
    )


def _prediction_components(
    state: NDArray[np.float64],
    tow: float,
    ephemeris: Ephemeris,
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    day_of_year: int,
) -> tuple[float, float, NDArray[np.float64], float]:
    position = state[:3]
    velocity = state[3:6]
    clock_bias = state[6]
    clock_drift = state[7]
    transmit_time = tow - 0.075
    satellite = np.zeros(3, dtype=np.float64)
    satellite_clock_bias = 0.0
    satellite_velocity = np.zeros(3, dtype=np.float64)
    satellite_clock_drift = 0.0
    line_of_sight = np.zeros(3, dtype=np.float64)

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
        tow, position, line_of_sight, alpha, beta, day_of_year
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
    return float(pseudorange), float(range_rate), unit_los, float(elevation)


def _signal_tow_offset(
    prediction: SatellitePrediction,
    sample_offset: float,
) -> float:
    code_time_scale = 1.0 - prediction.range_rate / SPEED_OF_LIGHT
    acceleration_time_scale = -prediction.range_acceleration / SPEED_OF_LIGHT
    return (
        sample_offset * code_time_scale
        + 0.5 * acceleration_time_scale * sample_offset**2
    )


def _sample_offset_for_signal_tow(
    prediction: SatellitePrediction,
    signal_tow_offset: float,
) -> float:
    code_time_scale = 1.0 - prediction.range_rate / SPEED_OF_LIGHT
    acceleration_time_scale = -prediction.range_acceleration / SPEED_OF_LIGHT
    sample_offset = signal_tow_offset / code_time_scale
    for _ in range(4):
        error = (
            _signal_tow_offset(prediction, sample_offset) - signal_tow_offset
        )
        derivative = code_time_scale + acceleration_time_scale * sample_offset
        if derivative <= 0.0:
            raise ValueError("predicted signal TOW does not increase with sample time")
        sample_offset -= error / derivative
    return float(sample_offset)


def bit_aligned_tracking_window(
    desired_sample_time: float,
    prediction: SatellitePrediction,
    sample_rate: float,
    sample_tow_origin: float = 0.0,
) -> TrackingWindow:
    sample_tow = prediction.tow - sample_tow_origin
    bit_phase = np.mod(sample_tow, TRACKING_CORRELATION_DURATION)
    edge_time = desired_sample_time + _sample_offset_for_signal_tow(
        prediction, -bit_phase
    )
    next_edge_time = desired_sample_time + _sample_offset_for_signal_tow(
        prediction, TRACKING_CORRELATION_DURATION - bit_phase
    )
    first_sample = ceil(edge_time * sample_rate - 1.0e-9)
    stop_sample = ceil(next_edge_time * sample_rate - 1.0e-9)
    sample_count = stop_sample - first_sample
    if sample_count < 2:
        raise ValueError("sample rate is too low for 20 ms tracking correlation")
    center_sample_time = (first_sample + sample_count // 2) / sample_rate
    center_tow = (
        prediction.tow
        + _signal_tow_offset(
            prediction, center_sample_time - desired_sample_time
        )
    )
    return TrackingWindow(
        first_sample=first_sample,
        sample_count=sample_count,
        center_sample_time=center_sample_time,
        center_tow=float(center_tow),
    )


def project_measurement_to_sample_time(
    measurement: TrackingMeasurement,
    prediction: SatellitePrediction,
    window: TrackingWindow,
    sample_time: float,
    doppler_rate: float = 0.0,
) -> TrackingMeasurement:
    center_offset = window.center_sample_time - sample_time
    projected_code_phase = np.mod(
        measurement.code_phase
        - _signal_tow_offset(prediction, center_offset),
        GPS_CA_CODE_PERIOD,
    )
    projected_doppler = (
        measurement.doppler
        + doppler_rate * (sample_time - window.center_sample_time)
    )
    return replace(
        measurement,
        code_phase=float(projected_code_phase),
        doppler=float(projected_doppler),
    )
