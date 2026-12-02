"""Compatibility API for the former snapshot receiver function."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vector_receiver.acquisition import Acquisition
from vector_receiver.initialization import (
    _consistent_measurement_score,
    _robust_coarse_pvt,
    initialize_snapshot,
)
from vector_receiver.models import InitialReceiverSolution

initialize_receiver = initialize_snapshot


def snapshot_receiver(
    samples: NDArray[np.float32 | np.float64],
    sample_rate: float,
    intermediate_frequency: float,
    tow: float,
    initial_position: NDArray[np.float64],
    rinex_navigation: str | Path,
    retain_correlations: bool = False,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64], Acquisition]:
    """Return the legacy snapshot-only tuple for older callers."""
    solution = initialize_snapshot(
        samples,
        sample_rate,
        intermediate_frequency,
        tow,
        initial_position,
        rinex_navigation,
        retain_correlations,
    )
    return solution.tow, solution.position, solution.velocity, solution.acquisition


__all__ = [
    "InitialReceiverSolution",
    "_consistent_measurement_score",
    "_robust_coarse_pvt",
    "initialize_receiver",
    "snapshot_receiver",
]
