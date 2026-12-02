from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .constants import GPS_CA_CODE_PERIOD, GPS_L1_FREQUENCY
from .models import SatellitePrediction, TrackingMeasurement
from .navigation import SPEED_OF_LIGHT


@dataclass
class EkfState:
    value: NDArray[np.float64]
    covariance: NDArray[np.float64]


def propagate_ekf(state: EkfState, elapsed: float) -> None:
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
    state.covariance = transition @ state.covariance @ transition.T + process_noise


def update_ekf(
    state: EkfState,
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
        variances.append(max((SPEED_OF_LIGHT / sample_rate / ratio) ** 2, 5.0**2))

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
    measurement_covariance = np.diag(variances)
    innovation_covariance = (
        observation @ state.covariance @ observation.T + measurement_covariance
    )
    gain = np.linalg.solve(
        innovation_covariance,
        observation @ state.covariance,
    ).T
    state.value += gain @ residual
    identity = np.eye(8) - gain @ observation
    state.covariance = (
        identity @ state.covariance @ identity.T
        + gain @ measurement_covariance @ gain.T
    )
