from pathlib import Path

import numpy as np
import pytest

from bit_receiver.cli import _create_parser
from bit_receiver.correlation import _code_samples, correlate_navigation_bit
from bit_receiver.models import (
    BitChannelResult,
    BitReceiverResult,
    NavigationBitObservation,
)
from bit_receiver.receiver import (
    _ChannelTrackingState,
    _DifferentialBitDetector,
)
from bit_receiver.navigation import (
    check_gps_word_parity,
    decode_channel,
    encode_gps_word_parity,
    resolved_bits,
)
from bit_receiver.output import save_navigation_bits
from vector_receiver.codes import gps_l1_ca
from vector_receiver.constants import GPS_CA_CHIP_RATE


def _observation(bit_index: int, raw_bit: int | None) -> NavigationBitObservation:
    return NavigationBitObservation(
        bit_index=bit_index,
        tow=bit_index / 50.0,
        sample_time=bit_index / 50.0,
        prompt=1 + 0j if raw_bit in (None, 1) else -1 + 0j,
        phase_corrected_prompt=1 + 0j,
        differential_prompt=1 + 0j,
        noise_magnitude=0.1,
        phase_confidence=1.0,
        cn0=45.0,
        peak_ratio=20.0,
        raw_bit=raw_bit,
        bit_valid=raw_bit is not None,
    )


def _subframe_bits() -> tuple[int, ...]:
    words: list[tuple[int, ...]] = []
    previous = 0
    for word_index in range(10):
        data = [int(value) for value in np.random.default_rng(7 + word_index).integers(0, 2, 24)]
        if word_index == 0:
            data[:8] = [1, 0, 0, 0, 1, 0, 1, 1]
        encoded = encode_gps_word_parity(data, previous)
        words.append(encoded)
        previous = encoded[-1]
    return tuple(bit for word in words for bit in word)


@pytest.mark.parametrize("inversion", [0, 1])
def test_gps_preamble_resolves_polarity_and_checks_parity(inversion: int) -> None:
    transmitted = _subframe_bits()
    start = 3_000
    observations = (
        _observation(start - 1, 0 ^ inversion),
    ) + tuple(
        _observation(start + index, bit ^ inversion)
        for index, bit in enumerate(transmitted)
    )

    channel = decode_channel(7, observations)

    assert channel.frame_start_bit_index == start
    assert channel.inversion == inversion
    assert len(channel.parity_checks) == 10
    assert all(check.valid for check in channel.parity_checks)
    decoded = resolved_bits(channel)
    assert [decoded[start + index] for index in range(300)] == list(transmitted)


def test_output_resolves_initial_tow_bit_phase_once(tmp_path: Path) -> None:
    expected_second = 391_560
    actual_start = expected_second * 50 + 2
    observations = tuple(
        _observation(actual_start + index, bit)
        for index, bit in enumerate(_subframe_bits())
    )

    channel = decode_channel(7, observations)
    decoded = resolved_bits(channel)

    assert channel.frame_start_bit_index == actual_start
    assert [
        decoded[expected_second * 50 + index] for index in range(8)
    ] == [
        1,
        0,
        0,
        0,
        1,
        0,
        1,
        1,
    ]
    result = BitReceiverResult(
        initial=None,  # type: ignore[arg-type]
        initial_sample_time=0.0,
        duration=6.0,
        channels=(channel,),
    )
    output = save_navigation_bits(result, tmp_path)
    line = next(
        line
        for line in output[0].read_text(encoding="ascii").splitlines()
        if line.startswith(f"{expected_second} ")
    )
    assert line.split(" ", 1)[1].startswith("10001011")


def test_bit_center_to_edge_tow_maps_without_rounding_offset() -> None:
    center_tow = 391_560.05
    edge_tow = center_tow - 0.01

    assert round(edge_tow * 50.0) == 391_560 * 50 + 2


def test_gps_parity_failure_rejects_its_complete_word() -> None:
    start = 3_000
    transmitted = list(_subframe_bits())
    transmitted[50] ^= 1
    observations = (_observation(start - 1, 0),) + tuple(
        _observation(start + index, bit)
        for index, bit in enumerate(transmitted)
    )

    channel = decode_channel(7, observations)
    decoded = resolved_bits(channel)

    assert [check.valid for check in channel.parity_checks] == [
        True,
        False,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
    ]
    assert all(
        index in decoded for index in range(start, start + len(transmitted))
    )


@pytest.mark.parametrize("bit", [-1, 1])
def test_navigation_bit_correlator_retains_prompt_sign(bit: int) -> None:
    sample_rate = 2_046_000.0
    intermediate_frequency = 99_750.0
    predicted_doppler = 1_250.0
    residual_doppler = 17.0
    sample_tow_origin = 391_558.0
    predicted_tow = sample_tow_origin + 0.01
    sample_count = round(0.02 * sample_rate)
    relative_time = (
        np.arange(sample_count, dtype=np.float64) - sample_count // 2
    ) / sample_rate
    replica_phase = np.mod(
        predicted_tow - sample_tow_origin + 1.0 / GPS_CA_CHIP_RATE,
        1023.0 / GPS_CA_CHIP_RATE,
    )
    prompt_code = _code_samples(
        gps_l1_ca(7)[0],
        relative_time,
        replica_phase,
        predicted_doppler + residual_doppler,
        sample_rate,
    )
    sample_time = np.arange(sample_count, dtype=np.float64) / sample_rate
    samples = (
        bit
        * prompt_code
        * np.cos(
            2.0
            * np.pi
            * (intermediate_frequency + predicted_doppler + residual_doppler)
            * sample_time
        )
    ).astype(np.float32)

    correlation = correlate_navigation_bit(
        samples,
        sample_rate,
        intermediate_frequency,
        7,
        predicted_tow,
        predicted_doppler,
        sample_tow_origin,
        0.0,
        carrier_phase_offset=2.0
        * np.pi
        * (predicted_doppler + residual_doppler)
        * 0.01,
    )

    assert correlation.valid
    assert correlation.residual_doppler == pytest.approx(
        residual_doppler, abs=2.5
    )
    assert bit * correlation.prompt.real > 0.0
    assert abs(correlation.prompt.imag) < abs(correlation.prompt.real) * 0.2


def test_pll_and_dll_update_retain_independent_nco_state() -> None:
    state = _ChannelTrackingState(carrier_frequency=125.0)

    state.pll_dll_update(
        prompt=complex(np.exp(0.3j)),
        residual_doppler=2.0,
        code_phase_error=1.5,
        coherent_duration=0.02,
    )

    assert state.carrier_frequency != 125.0
    assert 0.0 < state.carrier_phase < 2.0 * np.pi
    assert state.code_phase > 0.0
    assert state.code_rate > 0.0

    previous_phase = state.carrier_phase
    state.pll_dll_update(
        prompt=complex(np.exp(-0.3j)),
        residual_doppler=-1.0,
        code_phase_error=-0.5,
        coherent_duration=0.02,
    )

    assert state.carrier_phase != previous_phase


def test_dll_code_error_advances_toward_late_code_peak() -> None:
    sample_rate = 2_046_000.0
    intermediate_frequency = 99_750.0
    predicted_doppler = 1_250.0
    sample_tow_origin = 391_558.0
    predicted_tow = sample_tow_origin + 0.01
    sample_count = round(0.02 * sample_rate)
    relative_time = (
        np.arange(sample_count, dtype=np.float64) - sample_count // 2
    ) / sample_rate
    replica_phase = np.mod(
        predicted_tow - sample_tow_origin + 1.0 / GPS_CA_CHIP_RATE,
        1023.0 / GPS_CA_CHIP_RATE,
    )
    delayed_code = _code_samples(
        gps_l1_ca(7)[0],
        relative_time,
        replica_phase,
        predicted_doppler,
        sample_rate,
        tap_samples=3.0,
    )
    sample_time = np.arange(sample_count, dtype=np.float64) / sample_rate
    samples = (
        delayed_code
        * np.cos(
            2.0
            * np.pi
            * (intermediate_frequency + predicted_doppler)
            * sample_time
        )
    ).astype(np.float32)

    correlation = correlate_navigation_bit(
        samples,
        sample_rate,
        intermediate_frequency,
        7,
        predicted_tow,
        predicted_doppler,
        sample_tow_origin,
        0.0,
        carrier_phase_offset=2.0 * np.pi * predicted_doppler * 0.01,
    )

    assert correlation.code_phase_error == pytest.approx(3.0, abs=0.2)
    state = _ChannelTrackingState(carrier_frequency=0.0)
    state.pll_dll_update(
        correlation.prompt,
        correlation.residual_doppler,
        correlation.code_phase_error,
        0.02,
    )
    assert state.code_phase > 0.0


def test_costas_pll_pulls_q_channel_down_over_multiple_bits() -> None:
    sample_rate = 2_046_000.0
    intermediate_frequency = 99_750.0
    true_doppler = 1_258.0
    initial_doppler = 1_270.0
    sample_count = round(0.02 * sample_rate)
    state = _ChannelTrackingState(carrier_frequency=initial_doppler)
    carrier_phase = 0.65
    sample_tow_origin = 0.0
    quadrature_ratios = []

    for bit_index in range(30):
        first_sample = bit_index * sample_count
        sample_time = (
            first_sample
            + np.arange(sample_count, dtype=np.float64)
        ) / sample_rate
        relative_time = (
            np.arange(sample_count, dtype=np.float64) - sample_count // 2
        ) / sample_rate
        center_tow = (bit_index + 0.5) * 0.02
        replica_phase = np.mod(
            center_tow + 1.0 / GPS_CA_CHIP_RATE,
            1023.0 / GPS_CA_CHIP_RATE,
        )
        code = _code_samples(
            gps_l1_ca(7)[0],
            relative_time,
            replica_phase,
            true_doppler,
            sample_rate,
        )
        samples = (
            (-1 if bit_index % 2 else 1)
            * code
            * np.cos(
                2.0
                * np.pi
                * (intermediate_frequency + true_doppler)
                * sample_time
                + carrier_phase
            )
        ).astype(np.float32)
        correlation = correlate_navigation_bit(
            samples,
            sample_rate,
            intermediate_frequency,
            7,
            center_tow,
            state.carrier_frequency,
            sample_tow_origin,
            first_sample / sample_rate,
            carrier_phase_offset=state.carrier_phase,
        )
        state.pll_dll_update(
            correlation.prompt,
            correlation.residual_doppler,
            correlation.code_phase_error,
            sample_count / sample_rate,
        )
        quadrature_ratios.append(
            abs(correlation.prompt.imag) / abs(correlation.prompt.real)
        )

    assert state.carrier_frequency == pytest.approx(true_doppler, abs=3.0)
    assert max(quadrature_ratios[-5:]) < 0.15


def test_differential_detector_ignores_slow_carrier_phase_error() -> None:
    expected = [1, 0, 0, 1, 1, 1, 0, 1]
    detector = _DifferentialBitDetector()
    detected = []
    for index, bit in enumerate(expected):
        phase = 0.9 + 0.12 * index
        symbol = 1.0 if bit else -1.0
        prompt = 1_000.0 * symbol * complex(np.exp(1j * phase))
        detected_bit, _, confidence = detector.decide(
            prompt, index, correlation_valid=True
        )
        detected.append(detected_bit)
        assert confidence > 0.5

    assert detected == expected


def test_differential_detector_rejects_large_phase_jump() -> None:
    detector = _DifferentialBitDetector()

    first, _, _ = detector.decide(100 + 0j, 10, True)
    second, differential, confidence = detector.decide(0 + 100j, 11, True)

    assert first == 1
    assert second is None
    assert abs(differential.imag) > abs(differential.real)
    assert confidence < 0.5


def test_differential_detector_allows_marginal_but_decisive_transition() -> None:
    detector = _DifferentialBitDetector()
    first, _, _ = detector.decide(100 + 0j, 20, True)
    phase = 1.35
    second, _, confidence = detector.decide(
        100.0 * complex(np.exp(1j * phase)),
        21,
        True,
        minimum_phase_confidence=0.2,
    )

    assert first == 1
    assert second == 1
    assert 0.2 <= confidence < 0.5


def test_bit_file_uses_exact_seconds_with_50_symbols_and_unknowns(
    tmp_path: Path,
) -> None:
    observations = tuple(
        _observation(6_175_000 + offset, offset % 2 if offset != 17 else None)
        for offset in range(50)
    )
    channel = BitChannelResult(
        prn=4,
        observations=observations,
        inversion=0,
        frame_start_bit_index=None,
        parity_checks=(),
    )
    result = BitReceiverResult(
        initial=None,  # type: ignore[arg-type]
        initial_sample_time=0.0,
        duration=1.0,
        channels=(channel,),
    )

    output = save_navigation_bits(result, tmp_path)
    line = output[0].read_text(encoding="ascii").strip()

    assert output[0].name == "prn_04_navigation_bits.txt"
    tow, bits = line.split(" ")
    assert tow == "123500"
    assert len(bits) == 50
    assert bits[17] == "X"
    assert bits[:17] == "01010101010101010"


def test_unresolved_polarity_outputs_relative_bits(tmp_path: Path) -> None:
    observations = tuple(
        _observation(100_000 + offset, offset % 2) for offset in range(50)
    )
    result = BitReceiverResult(
        initial=None,  # type: ignore[arg-type]
        initial_sample_time=0.0,
        duration=1.0,
        channels=(
            decode_channel(1, observations, polarity="auto"),
        ),
    )

    output = save_navigation_bits(result, tmp_path)

    assert output[0].read_text(encoding="ascii").strip().endswith(
        " " + ("01" * 25)
    )


def test_bit_receiver_cli_exposes_duration_and_output_selection() -> None:
    args = _create_parser().parse_args(
        [
            "--duration",
            "12.5",
            "--output",
            "bits",
            "--plots",
            "plots",
            "--polarity",
            "normal",
            "--minimum-phase-confidence",
            "0.1",
        ]
    )

    assert args.duration == 12.5
    assert args.output == Path("bits")
    assert args.plots == Path("plots")
    assert args.polarity == "normal"
    assert args.minimum_phase_confidence == 0.1


def test_parity_helper_round_trips_random_word() -> None:
    data = (np.arange(24) % 2).tolist()
    encoded = encode_gps_word_parity(data, previous_word_last_bit=1)

    assert check_gps_word_parity(encoded, previous_word_last_bit=1)
