from dataclasses import dataclass

from vector_receiver.models import SnapshotSolution


@dataclass(frozen=True)
class BitCorrelation:
    prompt: complex
    noise_magnitude: float
    residual_doppler: float
    code_phase_error: float
    cn0: float
    peak_ratio: float
    valid: bool


@dataclass(frozen=True)
class NavigationBitObservation:
    bit_index: int
    tow: float
    sample_time: float
    prompt: complex
    phase_corrected_prompt: complex
    differential_prompt: complex
    noise_magnitude: float
    phase_confidence: float
    cn0: float
    peak_ratio: float
    raw_bit: int | None
    bit_valid: bool


@dataclass(frozen=True)
class ParityCheck:
    word_index: int
    valid: bool


@dataclass(frozen=True)
class BitChannelResult:
    prn: int
    observations: tuple[NavigationBitObservation, ...]
    inversion: int | None
    frame_start_bit_index: int | None
    parity_checks: tuple[ParityCheck, ...]


@dataclass(frozen=True)
class BitReceiverResult:
    initial: SnapshotSolution
    initial_sample_time: float
    duration: float
    channels: tuple[BitChannelResult, ...]
