from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .constants import DOPPLER_PREINTEGRATION_DURATION
from .initialization import initialize_snapshot
from .models import SnapshotSolution, TrackingResult
from .tracking import ProgressCallback, track_vector


@dataclass(frozen=True)
class VectorReceiver:
    """Facade for snapshot initialization followed by vector tracking."""

    sample_rate: float
    intermediate_frequency: float
    navigation_file: str | Path
    initial_position: NDArray[np.float64]

    def initialize(
        self,
        samples: NDArray[np.float32 | np.float64],
        tow: float,
        retain_correlations: bool = False,
    ) -> SnapshotSolution:
        return initialize_snapshot(
            samples,
            self.sample_rate,
            self.intermediate_frequency,
            tow,
            self.initial_position,
            self.navigation_file,
            retain_correlations,
        )

    def track(
        self,
        sample_file: str | Path,
        initial: SnapshotSolution,
        initial_sample_time: float,
        duration: float,
        update_interval: float = 0.1,
        retain_correlations: bool = False,
        progress_callback: ProgressCallback | None = None,
        *,
        doppler_preintegration_duration: float = DOPPLER_PREINTEGRATION_DURATION,
    ) -> TrackingResult:
        return track_vector(
            sample_file,
            self.sample_rate,
            self.intermediate_frequency,
            initial,
            initial_sample_time,
            duration,
            update_interval,
            retain_correlations,
            progress_callback,
            doppler_preintegration_duration=doppler_preintegration_duration,
        )
