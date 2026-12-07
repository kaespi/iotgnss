from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .constants import TRACKING_CORRELATION_DURATION
from .initialization import initialize_snapshot
from .models import SnapshotSolution, TrackingResult
from .settings import AcquisitionSettings, CorrelationSettings, ReceiverSettings, TrackingSettings
from .tracking import ProgressCallback, track_vector


@dataclass(frozen=True, init=False)
class VectorReceiver:
    """Facade for snapshot initialization followed by vector tracking."""

    settings: ReceiverSettings

    def __init__(
        self,
        sample_rate: float | None = None,
        intermediate_frequency: float | None = None,
        navigation_file: str | Path | None = None,
        initial_position: NDArray[np.float64] | tuple[float, float, float] | None = None,
        *,
        settings: ReceiverSettings | None = None,
    ) -> None:
        if settings is not None:
            if any(
                value is not None for value in (sample_rate, intermediate_frequency, navigation_file, initial_position)
            ):
                raise ValueError("provide either receiver settings or individual receiver options")
            resolved = settings
        else:
            if (
                sample_rate is None
                or intermediate_frequency is None
                or navigation_file is None
                or initial_position is None
            ):
                raise TypeError("receiver configuration is incomplete")
            position = np.asarray(initial_position, dtype=np.float64)
            if position.shape != (3,):
                raise ValueError("initial position must contain three ECEF values")
            resolved = ReceiverSettings(
                sample_rate, intermediate_frequency, navigation_file, tuple(float(value) for value in position)
            )
        object.__setattr__(self, "settings", resolved)

    @property
    def sample_rate(self) -> float:
        return self.settings.sample_rate

    @property
    def intermediate_frequency(self) -> float:
        return self.settings.intermediate_frequency

    @property
    def navigation_file(self) -> str | Path:
        return self.settings.navigation_file

    @property
    def initial_position(self) -> NDArray[np.float64]:
        return self.settings.initial_position_array

    def initialize(
        self,
        samples: NDArray[np.float32 | np.float64],
        tow: float,
        retain_correlations: bool = False,
        *,
        settings: AcquisitionSettings | None = None,
    ) -> SnapshotSolution:
        if settings is None:
            settings = AcquisitionSettings(retain_correlations)
        elif retain_correlations:
            raise ValueError("provide either acquisition settings or retain_correlations")
        return initialize_snapshot(
            samples,
            self.sample_rate,
            self.intermediate_frequency,
            tow,
            self.initial_position,
            self.navigation_file,
            retain_correlations=settings.retain_correlations,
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
        doppler_preintegration_duration: float | None = None,
        correlation_interval: float | None = None,
        navigation_bits_directory: str | Path | None = None,
        settings: TrackingSettings | None = None,
    ) -> TrackingResult:
        if settings is None:
            correlation_settings = CorrelationSettings(
                doppler_preintegration_duration=(
                    CorrelationSettings().doppler_preintegration_duration
                    if doppler_preintegration_duration is None
                    else doppler_preintegration_duration
                ),
                correlation_interval=(
                    TRACKING_CORRELATION_DURATION if correlation_interval is None else correlation_interval
                ),
            )
            settings = TrackingSettings(
                update_interval=update_interval,
                retain_correlations=retain_correlations,
                correlation=correlation_settings,
                navigation_bits_directory=navigation_bits_directory,
            )
        elif (
            update_interval != 0.1
            or retain_correlations
            or doppler_preintegration_duration is not None
            or correlation_interval is not None
            or navigation_bits_directory is not None
        ):
            raise ValueError("provide either tracking settings or individual tracking options")
        return track_vector(
            sample_file,
            self.sample_rate,
            self.intermediate_frequency,
            initial,
            initial_sample_time,
            duration,
            progress_callback=progress_callback,
            settings=settings,
        )
