from collections.abc import Callable
from dataclasses import dataclass
from math import atan2, pi
from pathlib import Path

import numpy as np

from vector_receiver.constants import (
    GPS_L1_FREQUENCY,
    TRACKING_CORRELATION_DURATION,
)
from vector_receiver.io import load_samples_sxnsr_at_sample
from vector_receiver.models import SnapshotSolution
from vector_receiver.navigation import SPEED_OF_LIGHT
from vector_receiver.prediction import (
    bit_aligned_tracking_window,
    predict_satellite,
)

from .correlation import correlate_navigation_bit
from .models import (
    BitReceiverResult,
    NavigationBitObservation,
)
from .navigation import decode_channel


ProgressCallback = Callable[[int, int, int], None]


@dataclass
class _ChannelTrackingState:
    carrier_frequency: float
    carrier_phase: float = 0.0
    code_phase: float = 0.0
    code_rate: float = 0.0

    def pll_dll_update(
        self,
        prompt: complex,
        residual_doppler: float,
        code_phase_error: float,
        coherent_duration: float,
    ) -> float:
        phase_error = 0.5 * atan2(
            2.0 * prompt.real * prompt.imag,
            prompt.real**2 - prompt.imag**2,
        )
        # The residual-Doppler grid provides FLL pull-in. The second-order
        # Costas loop then keeps a smooth phase/frequency estimate through
        # navigation-bit transitions.
        self.carrier_frequency += (
            0.25 * residual_doppler
            + 0.02 * phase_error / (2.0 * pi * coherent_duration)
        )
        self.carrier_phase = float(
            np.remainder(
                self.carrier_phase
                - 0.25 * phase_error
                + 2.0
                * pi
                * self.carrier_frequency
                * coherent_duration,
                2.0 * pi,
            )
        )
        self.code_phase += (
            0.20 * code_phase_error + self.code_rate * coherent_duration
        )
        self.code_rate += 0.015 * code_phase_error / coherent_duration
        return float(phase_error)

    def propagate(self, coherent_duration: float) -> None:
        self.carrier_phase = float(
            np.remainder(
                self.carrier_phase
                + 2.0
                * pi
                * self.carrier_frequency
                * coherent_duration,
                2.0 * pi,
            )
        )
        self.code_phase += self.code_rate * coherent_duration


@dataclass
class _DifferentialBitDetector:
    previous_prompt: complex | None = None
    previous_raw_bit: int | None = None
    previous_bit_index: int | None = None

    def decide(
        self,
        prompt: complex,
        bit_index: int,
        correlation_valid: bool,
        minimum_phase_confidence: float = 0.2,
    ) -> tuple[int | None, complex, float]:
        magnitude = abs(prompt)
        if not correlation_valid or magnitude <= 0.0:
            self._reset()
            return None, 0j, 0.0

        if (
            self.previous_prompt is not None
            and self.previous_raw_bit is not None
            and self.previous_bit_index == bit_index - 1
        ):
            differential = prompt * self.previous_prompt.conjugate()
            differential_magnitude = abs(differential)
            confidence = (
                abs(differential.real) / differential_magnitude
                if differential_magnitude > 0.0
                else 0.0
            )
            raw_bit = (
                self.previous_raw_bit ^ int(differential.real < 0.0)
                if confidence >= minimum_phase_confidence
                else None
            )
        else:
            differential = prompt
            confidence = abs(prompt.real) / magnitude
            raw_bit = (
                int(prompt.real >= 0.0)
                if confidence >= minimum_phase_confidence
                else None
            )

        if raw_bit is None:
            self._reset()
        else:
            self.previous_prompt = prompt
            self.previous_raw_bit = raw_bit
            self.previous_bit_index = bit_index
        return raw_bit, differential, float(confidence)

    def _reset(self) -> None:
        self.previous_prompt = None
        self.previous_raw_bit = None
        self.previous_bit_index = None


def _sample_count(filename: str | Path) -> int:
    return int(Path(filename).stat().st_size * 4)


def _state_at_sample_time(
    initial: SnapshotSolution,
    elapsed: float,
) -> np.ndarray:
    state = np.concatenate(
        (
            initial.position,
            initial.velocity,
            np.array([initial.clock_bias, initial.clock_drift]),
        )
    ).astype(np.float64)
    state[:3] += state[3:6] * elapsed
    state[6] += state[7] * elapsed
    return state


def track_navigation_bits(
    filename: str | Path,
    sample_rate: float,
    intermediate_frequency: float,
    initial: SnapshotSolution,
    initial_sample_time: float,
    duration: float,
    minimum_cn0: float = 0.0,
    polarity: str = "auto",
    progress_callback: ProgressCallback | None = None,
    *,
    doppler_preintegration_duration: float = 0.0001,
    minimum_phase_confidence: float = 0.2,
) -> BitReceiverResult:
    """Track each acquired satellite independently and extract 20 ms data bits."""
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError("bit extraction duration must be finite and non-negative")
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample rate must be finite and positive")
    if not np.isfinite(minimum_cn0):
        raise ValueError("minimum C/N0 must be finite")
    if (
        not np.isfinite(minimum_phase_confidence)
        or not 0.0 <= minimum_phase_confidence <= 1.0
    ):
        raise ValueError("minimum phase confidence must be between 0 and 1")
    if not initial.ephemerides:
        raise ValueError("initial solution contains no acquired ephemerides")
    if polarity not in ("auto", "normal", "inverted"):
        raise ValueError("polarity must be 'auto', 'normal', or 'inverted'")

    file_samples = _sample_count(filename)
    start_sample = round(initial_sample_time * sample_rate)
    requested_samples = round(duration * sample_rate)
    if start_sample + requested_samples > file_samples:
        available_duration = max(0.0, (file_samples - start_sample) / sample_rate)
        raise ValueError(
            "bit extraction duration exceeds the samples file: "
            f"requested {duration:.6f} s, available {available_duration:.6f} s"
        )

    sample_tow_origin = initial.tow - initial_sample_time
    acquisition_indices = {
        int(prn): index for index, prn in enumerate(initial.acquisition.prn)
    }
    channels = []
    for channel_number, ephemeris in enumerate(initial.ephemerides):
        observations: list[NavigationBitObservation] = []
        initial_state = _state_at_sample_time(initial, 0.0)
        initial_prediction = predict_satellite(
            initial_state,
            initial.tow,
            ephemeris,
            initial.alpha,
            initial.beta,
            initial.day_of_year,
        )
        acquisition_index = acquisition_indices.get(ephemeris.prn)
        if acquisition_index is not None:
            initial_frequency = float(
                initial.acquisition.doppler[acquisition_index]
            )
        else:
            initial_frequency = (
                -GPS_L1_FREQUENCY
                / SPEED_OF_LIGHT
                * initial_prediction.range_rate
            )
        tracking_state = _ChannelTrackingState(initial_frequency)
        first_window = bit_aligned_tracking_window(
            initial_sample_time,
            initial_prediction,
            sample_rate,
            sample_tow_origin,
        )
        first_sample = first_window.first_sample
        sample_count = first_window.sample_count
        bit_edge_tow = (
            first_window.center_tow - TRACKING_CORRELATION_DURATION / 2.0
        )
        bit_detector = _DifferentialBitDetector()

        last_bit_index = None
        while True:
            if first_sample < start_sample:
                tracking_state.propagate(sample_count / sample_rate)
                bit_edge_tow += TRACKING_CORRELATION_DURATION
                next_edge = sample_count / sample_rate / (
                    1.0 + tracking_state.carrier_frequency / GPS_L1_FREQUENCY
                )
                first_sample += max(2, round(next_edge * sample_rate))
                sample_count = max(2, round(next_edge * sample_rate))
                continue
            if first_sample + sample_count > start_sample + requested_samples:
                break

            samples = load_samples_sxnsr_at_sample(
                filename, first_sample, sample_count
            )
            center_tow = (
                bit_edge_tow + TRACKING_CORRELATION_DURATION / 2.0
            )
            correlation = correlate_navigation_bit(
                samples,
                sample_rate,
                intermediate_frequency,
                ephemeris.prn,
                center_tow,
                tracking_state.carrier_frequency,
                sample_tow_origin,
                first_sample / sample_rate,
                0.0,
                doppler_preintegration_duration,
                carrier_phase_offset=tracking_state.carrier_phase,
                code_phase_offset_samples=tracking_state.code_phase,
            )
            if correlation.valid:
                tracking_state.pll_dll_update(
                    correlation.prompt,
                    correlation.residual_doppler,
                    correlation.code_phase_error,
                    sample_count / sample_rate,
                )
            else:
                tracking_state.propagate(
                    sample_count / sample_rate
                )

            prompt = correlation.prompt
            bit_index = int(round(bit_edge_tow * 50.0))
            raw_bit, differential, phase_confidence = bit_detector.decide(
                prompt,
                bit_index,
                correlation.valid
                and correlation.cn0 >= minimum_cn0,
                minimum_phase_confidence,
            )
            bit_valid = raw_bit is not None
            if bit_index != last_bit_index:
                observations.append(
                    NavigationBitObservation(
                        bit_index=bit_index,
                        tow=bit_edge_tow,
                        sample_time=(
                            first_sample + sample_count // 2
                        )
                        / sample_rate,
                        prompt=prompt,
                        phase_corrected_prompt=complex(prompt),
                        differential_prompt=complex(differential),
                        noise_magnitude=correlation.noise_magnitude,
                        phase_confidence=float(phase_confidence),
                        cn0=correlation.cn0,
                        peak_ratio=correlation.peak_ratio,
                        raw_bit=raw_bit,
                        bit_valid=bit_valid,
                    )
                )
                last_bit_index = bit_index
            first_sample += sample_count
            # A complete C/A correlation interval represents one 20 ms
            # navigation-bit interval in signal TOW. The DLL changes only
            # how the corresponding samples/code replica are aligned.
            sample_count = max(
                2,
                round(
                    sample_rate
                    * TRACKING_CORRELATION_DURATION
                    / (
                        1.0
                        + tracking_state.carrier_frequency
                        / GPS_L1_FREQUENCY
                    )
                ),
            )
            bit_edge_tow += TRACKING_CORRELATION_DURATION
            if progress_callback is not None:
                progress_callback(
                    channel_number,
                    len(observations),
                    len(initial.ephemerides),
                )
        channels.append(decode_channel(ephemeris.prn, tuple(observations), polarity))

    return BitReceiverResult(
        initial=initial,
        initial_sample_time=initial_sample_time,
        duration=duration,
        channels=tuple(channels),
    )
