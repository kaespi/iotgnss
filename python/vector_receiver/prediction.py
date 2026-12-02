from dataclasses import dataclass, replace
from math import ceil

import numpy as np
from numpy.typing import NDArray

from .constants import (
    GPS_CA_CODE_PERIOD,
    GPS_L1_FREQUENCY,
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
    center_code_phase: float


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
    sample_elapsed: float = 0.0,
) -> SatellitePrediction:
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


def bit_aligned_tracking_window(
    desired_sample_time: float,
    desired_tow: float,
    prediction: SatellitePrediction,
    sample_rate: float,
) -> TrackingWindow:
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
    return TrackingWindow(
        first_sample=first_sample,
        sample_count=sample_count,
        center_sample_time=center_sample_time,
        center_code_phase=float(center_code_phase),
    )


def project_measurement_to_sample_time(
    measurement: TrackingMeasurement,
    prediction: SatellitePrediction,
    window: TrackingWindow,
    sample_time: float,
) -> TrackingMeasurement:
    code_time_scale = 1.0 + prediction.doppler / GPS_L1_FREQUENCY
    projected_code_phase = np.mod(
        measurement.code_phase
        + (sample_time - window.center_sample_time) * code_time_scale,
        GPS_CA_CODE_PERIOD,
    )
    return replace(measurement, code_phase=float(projected_code_phase))
