from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .constants import DOPPLER_OFFSETS, DOPPLER_PREINTEGRATION_DURATION


def _finite_float(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class ReceiverSettings:
    sample_rate: float
    intermediate_frequency: float
    navigation_file: str | Path
    initial_position: NDArray[np.float64] | tuple[float, float, float]

    def __post_init__(self) -> None:
        sample_rate = _finite_float(self.sample_rate, "sample rate")
        if sample_rate <= 0.0:
            raise ValueError("sample rate must be finite and positive")
        intermediate_frequency = _finite_float(self.intermediate_frequency, "intermediate frequency")
        position = np.asarray(self.initial_position, dtype=np.float64)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("initial position must contain three finite ECEF values")
        object.__setattr__(self, "sample_rate", sample_rate)
        object.__setattr__(self, "intermediate_frequency", intermediate_frequency)
        object.__setattr__(self, "initial_position", tuple(float(value) for value in position))

    @property
    def initial_position_array(self) -> NDArray[np.float64]:
        return np.asarray(self.initial_position, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class AcquisitionSettings:
    retain_correlations: bool = False


@dataclass(frozen=True, slots=True)
class CorrelationSettings:
    doppler_preintegration_duration: float = DOPPLER_PREINTEGRATION_DURATION

    def __post_init__(self) -> None:
        duration = _finite_float(self.doppler_preintegration_duration, "Doppler pre-integration duration")
        if duration < 0.0:
            raise ValueError("Doppler pre-integration duration must be finite and non-negative")
        maximum_duration = 0.5 / float(np.max(np.abs(DOPPLER_OFFSETS)))
        if duration >= maximum_duration:
            raise ValueError("Doppler pre-integration duration must be below the residual-Doppler Nyquist limit")
        object.__setattr__(self, "doppler_preintegration_duration", duration)

    def block_sample_count(self, sample_rate: float) -> int:
        sample_rate = _finite_float(sample_rate, "sample rate")
        if sample_rate <= 0.0:
            raise ValueError("sample rate must be finite and positive")
        block_samples = max(1, round(sample_rate * self.doppler_preintegration_duration))
        maximum_duration = 0.5 / float(np.max(np.abs(DOPPLER_OFFSETS)))
        if block_samples > 1 and block_samples / sample_rate >= maximum_duration:
            raise ValueError(
                "rounded Doppler pre-integration duration must be below the residual-Doppler Nyquist limit"
            )
        return block_samples


def resolve_correlation_settings(
    settings: CorrelationSettings | None, doppler_preintegration_duration: float | None
) -> CorrelationSettings:
    if settings is not None:
        if doppler_preintegration_duration is not None:
            if float(doppler_preintegration_duration) != settings.doppler_preintegration_duration:
                raise ValueError("provide either correlation settings or Doppler pre-integration duration")
        return settings
    if doppler_preintegration_duration is None:
        return CorrelationSettings()
    return CorrelationSettings(doppler_preintegration_duration)


@dataclass(frozen=True, slots=True)
class TrackingSettings:
    update_interval: float = 0.1
    retain_correlations: bool = False
    correlation: CorrelationSettings = CorrelationSettings()
    elevation_mask_degrees: float = 5.0

    def __post_init__(self) -> None:
        update_interval = _finite_float(self.update_interval, "update interval")
        if update_interval <= 0.0:
            raise ValueError("update interval must be finite and positive")
        elevation_mask = _finite_float(self.elevation_mask_degrees, "elevation mask")
        if not 0.0 <= elevation_mask <= 90.0:
            raise ValueError("elevation mask must be between 0 and 90 degrees")
        if not isinstance(self.correlation, CorrelationSettings):
            raise TypeError("correlation must be a CorrelationSettings instance")
        object.__setattr__(self, "update_interval", update_interval)
        object.__setattr__(self, "elevation_mask_degrees", elevation_mask)

    @property
    def doppler_preintegration_duration(self) -> float:
        return self.correlation.doppler_preintegration_duration


@dataclass(frozen=True, slots=True)
class BitTrackingSettings:
    minimum_cn0: float = 0.0
    polarity: Literal["auto", "normal", "inverted"] = "auto"
    correlation: CorrelationSettings = CorrelationSettings()
    minimum_phase_confidence: float = 0.2

    def __post_init__(self) -> None:
        minimum_cn0 = _finite_float(self.minimum_cn0, "minimum C/N0")
        confidence = _finite_float(self.minimum_phase_confidence, "minimum phase confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("minimum phase confidence must be between 0 and 1")
        if self.polarity not in ("auto", "normal", "inverted"):
            raise ValueError("polarity must be 'auto', 'normal', or 'inverted'")
        if not isinstance(self.correlation, CorrelationSettings):
            raise TypeError("correlation must be a CorrelationSettings instance")
        object.__setattr__(self, "minimum_cn0", minimum_cn0)
        object.__setattr__(self, "minimum_phase_confidence", confidence)

    @property
    def doppler_preintegration_duration(self) -> float:
        return self.correlation.doppler_preintegration_duration
