from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .constants import GPS_CA_CODE_PERIOD, GPS_L1_FREQUENCY, TRACKING_CORRELATION_DURATION
from .models import SatellitePrediction, TrackingMeasurement
from .navigation import SPEED_OF_LIGHT


@dataclass
class EkfState:
    value: NDArray[np.float64]
    covariance: NDArray[np.float64]


def _correlation_signal_ratio(measurement: TrackingMeasurement) -> float:
    if np.isfinite(measurement.cn0):
        carrier_to_noise = 10.0 ** (measurement.cn0 / 10.0)
        ratio = np.sqrt(2.0 * TRACKING_CORRELATION_DURATION * carrier_to_noise)
    else:
        ratio = measurement.peak_ratio
    return float(max(ratio, np.finfo(np.float64).tiny))


def propagate_ekf(state: EkfState, elapsed: float) -> None:
    transition = np.eye(8)
    transition[:3, 3:6] = np.eye(3) * elapsed
    transition[6, 7] = elapsed

    process_noise = np.zeros((8, 8))
    acceleration_noise = 2.0**2
    clock_acceleration_noise = 1.0**2
    process_noise[0:3, 0:3] = np.eye(3) * (acceleration_noise * elapsed**4 / 4.0)
    process_noise[0:3, 3:6] = np.eye(3) * (acceleration_noise * elapsed**3 / 2.0)
    process_noise[3:6, 0:3] = process_noise[0:3, 3:6]
    process_noise[3:6, 3:6] = np.eye(3) * acceleration_noise * elapsed**2
    process_noise[6, 6] = clock_acceleration_noise * elapsed**4 / 4.0
    process_noise[6, 7] = clock_acceleration_noise * elapsed**3 / 2.0
    process_noise[7, 6] = process_noise[6, 7]
    process_noise[7, 7] = clock_acceleration_noise * elapsed**2

    state.value = transition @ state.value
    state.covariance = transition @ state.covariance @ transition.T + process_noise


def update_ekf(
    state: EkfState,
    predictions: list[SatellitePrediction],
    measurements: list[TrackingMeasurement],
    sample_rate: float,
    sample_tow_origin: float = 0.0,
) -> None:
    if not measurements:
        return

    residuals: list[float] = []
    rows: list[NDArray[np.float64]] = []
    variances: list[float] = []
    for prediction, measurement in zip(predictions, measurements):
        predicted_code_phase = np.mod(prediction.tow - sample_tow_origin, GPS_CA_CODE_PERIOD)
        code_residual = (
            np.mod(predicted_code_phase - measurement.code_phase + GPS_CA_CODE_PERIOD / 2.0, GPS_CA_CODE_PERIOD)
            - GPS_CA_CODE_PERIOD / 2.0
        )
        residuals.append(code_residual * SPEED_OF_LIGHT)
        pseudorange_row = np.zeros(8)
        pseudorange_row[:3] = prediction.unit_los
        pseudorange_row[6] = 1.0
        rows.append(pseudorange_row)
        ratio = _correlation_signal_ratio(measurement)
        reference_ratio = np.sqrt(2.0 * TRACKING_CORRELATION_DURATION * 10.0 ** (40.0 / 10.0))
        code_sigma = max(SPEED_OF_LIGHT / sample_rate, 5.0 * reference_ratio) / ratio
        variances.append(code_sigma**2)

        measured_range_rate = -SPEED_OF_LIGHT / GPS_L1_FREQUENCY * measurement.doppler
        residuals.append(measured_range_rate - prediction.range_rate)
        range_rate_row = np.zeros(8)
        range_rate_row[3:6] = prediction.unit_los
        range_rate_row[7] = 1.0
        rows.append(range_rate_row)
        range_rate_sigma = SPEED_OF_LIGHT / GPS_L1_FREQUENCY * 5.0 / ratio
        variances.append(range_rate_sigma**2)

    observation = np.asarray(rows)
    residual = np.asarray(residuals)
    measurement_covariance = np.diag(variances)
    innovation_covariance = observation @ state.covariance @ observation.T + measurement_covariance
    gain = np.linalg.solve(innovation_covariance, observation @ state.covariance).T
    state.value += gain @ residual
    identity = np.eye(8) - gain @ observation
    state.covariance = identity @ state.covariance @ identity.T + gain @ measurement_covariance @ gain.T
