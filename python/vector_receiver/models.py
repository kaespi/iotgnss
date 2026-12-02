from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .acquisition import Acquisition
from .navigation import Ephemeris


@dataclass(frozen=True)
class SnapshotSolution:
    """Receiver state estimated from the short initial acquisition snapshot."""

    tow: float
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]
    clock_bias: float
    clock_drift: float
    acquisition: Acquisition
    ephemerides: list[Ephemeris]
    alpha: NDArray[np.float64]
    beta: NDArray[np.float64]
    day_of_year: int


InitialReceiverSolution = SnapshotSolution


@dataclass(frozen=True)
class SatellitePrediction:
    tow: float
    range_rate: float
    unit_los: NDArray[np.float64]
    elevation: float
    range_acceleration: float = 0.0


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
    initial: SnapshotSolution
    initial_sample_time: float
    epochs: tuple[TrackingEpoch, ...]

    @property
    def prns(self) -> NDArray[np.int16]:
        return np.asarray(
            [entry.prn for entry in self.initial.ephemerides],
            dtype=np.int16,
        )
