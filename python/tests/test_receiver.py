import json
from math import ceil
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
from numpy.typing import NDArray
import pytest

from vector_receiver.acquisition import acquire
from vector_receiver.codes import gps_l1_ca
from vector_receiver.constants import GPS_CA_CHIP_RATE, GPS_CA_CODE_PERIOD, GPS_L1_FREQUENCY, tracking_doppler_offsets
from vector_receiver.correlation import (
    _code_samples,
    _preintegrate_doppler,
    _wipe_navigation_bits,
    correlate_tracking_window,
)
from vector_receiver.cli import _create_parser
from vector_receiver.initialization import initialize_snapshot
from vector_receiver.io import load_samples_sxnsr
from vector_receiver.kalman import EkfState, update_ekf
from vector_receiver.models import (
    SatellitePrediction,
    SnapshotSolution,
    TrackingEpoch,
    TrackingMeasurement,
    TrackingResult,
)
from vector_receiver.navigation import SPEED_OF_LIGHT, parse_rinex_navigation
from vector_receiver.navigation_bits import NavigationBitChannel, load_navigation_bits, navigation_bits_for_signal_tow
from vector_receiver.output import save_tracking_geojson
from vector_receiver.plotting import save_acquisition_plots, save_tracking_plots
from vector_receiver.prediction import (
    TrackingWindow,
    bit_aligned_tracking_window,
    predict_satellite,
    project_measurement_to_sample_time,
)
from vector_receiver.receiver import VectorReceiver
from vector_receiver.settings import CorrelationSettings, ReceiverSettings, TrackingSettings
from vector_receiver.tracking import track_vector

ROOT = Path(__file__).resolve().parents[2]
TESTDATA = ROOT / "matlab" / "snapshotReceiver" / "testdata"
STREAM = TESTDATA / "sxnsr_test_data_flight.stream"
NAVIGATION = TESTDATA / "sxnsr_test_data_flight.12n"
REFERENCE_POSITION = np.array([3_839_479.7, 721_777.3, 5_025_349.9])
REFERENCE_VELOCITY = np.array([18.19, -79.33, -11.43])


def test_settings_validate_and_freeze_configuration() -> None:
    settings = ReceiverSettings(20_480_000.0, 5_499_998.47412109, NAVIGATION, REFERENCE_POSITION)

    np.testing.assert_array_equal(settings.initial_position_array, REFERENCE_POSITION)
    with pytest.raises(AttributeError):
        settings.sample_rate = 1.0  # type: ignore[misc]
    with pytest.raises(ValueError, match="sample rate"):
        ReceiverSettings(0.0, 5_499_998.0, NAVIGATION, REFERENCE_POSITION)
    with pytest.raises(ValueError, match="update interval"):
        TrackingSettings(update_interval=np.nan)
    with pytest.raises(ValueError, match="elevation mask"):
        TrackingSettings(elevation_mask_degrees=91.0)
    with pytest.raises(ValueError, match="Doppler pre-integration duration"):
        CorrelationSettings(doppler_preintegration_duration=0.01)
    with pytest.raises(ValueError, match="integer multiple"):
        CorrelationSettings(correlation_interval=0.03)
    assert TrackingSettings().elevation_mask_degrees == 5.0


def test_tracking_settings_require_navigation_epoch_to_cover_correlation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="update interval"):
        TrackingSettings(
            update_interval=0.02,
            correlation=CorrelationSettings(correlation_interval=0.04),
            navigation_bits_directory=tmp_path,
        )
    with pytest.raises(ValueError, match="navigation bits directory"):
        TrackingSettings(update_interval=0.04, correlation=CorrelationSettings(correlation_interval=0.04))


def test_vector_receiver_accepts_focused_settings() -> None:
    receiver = VectorReceiver(
        settings=ReceiverSettings(20_480_000.0, 5_499_998.47412109, NAVIGATION, REFERENCE_POSITION)
    )

    assert receiver.sample_rate == 20_480_000.0
    assert receiver.navigation_file == NAVIGATION
    np.testing.assert_array_equal(receiver.initial_position, REFERENCE_POSITION)


def test_two_bit_unpacking() -> None:
    samples = load_samples_sxnsr(STREAM, 20_480_000.0, 4 / 20_480_000.0)
    np.testing.assert_array_equal(samples, [1.0, -2.0, 1.0, 1.0])


def test_two_bit_unpacking_with_offset(tmp_path: Path) -> None:
    stream = tmp_path / "offset.stream"
    stream.write_bytes(bytes([0b11100100, 0b00011011]))

    samples = load_samples_sxnsr(stream, sample_rate=4.0, duration=0.75, offset=0.5)

    np.testing.assert_array_equal(samples, [-2.0, -1.0, -1.0])


def test_gps_ca_matches_repository_reference() -> None:
    reference = (ROOT / "src" / "codes" / "gps_l1_ca_codes.txt").read_text().splitlines()[0]
    expected = np.fromiter((1 if bit == "1" else -1 for bit in reference), dtype=np.int8)
    np.testing.assert_array_equal(gps_l1_ca(1)[0], expected)


def test_rinex_navigation_values() -> None:
    ephemerides, day_of_year, alpha, beta = parse_rinex_navigation(NAVIGATION, [1, 15, 32], 391_558.1)
    assert [eph.prn for eph in ephemerides] == [1, 15, 32]
    assert [eph.t_oe for eph in ephemerides] == [396_000.0, 396_000.0, 396_000.0]
    assert day_of_year == 26
    np.testing.assert_allclose(alpha, [1.770e-8, -7.451e-9, -5.960e-8, 1.192e-7])
    np.testing.assert_allclose(beta, [131100.0, -131100.0, 65540.0, -262100.0])


def test_rinex_navigation_can_select_all_satellites() -> None:
    ephemerides, _, _, _ = parse_rinex_navigation(NAVIGATION, None, 391_558.1)

    assert len(ephemerides) > 20
    assert len({ephemeris.prn for ephemeris in ephemerides}) == len(ephemerides)


def test_flight_recording_position_and_velocity() -> None:
    samples = load_samples_sxnsr(STREAM, 20_480_000.0)
    solution = initialize_snapshot(samples, 20_480_000.0, 5_499_998.47412109, 391_558.1, REFERENCE_POSITION, NAVIGATION)
    tow = solution.tow
    position = solution.position
    velocity = solution.velocity
    acquisition = solution.acquisition

    assert len(acquisition) >= 6
    assert abs(tow - 391_558.1) < 1.0
    assert np.linalg.norm(position - REFERENCE_POSITION) < 500.0
    assert np.linalg.norm(velocity - REFERENCE_VELOCITY) < 10.0


def test_tracking_pulls_snapshot_position_in_on_first_epoch() -> None:
    sample_rate = 20_480_000.0
    intermediate_frequency = 5_499_998.47412109
    samples = load_samples_sxnsr(STREAM, sample_rate, 0.02)
    solution = initialize_snapshot(
        samples, sample_rate, intermediate_frequency, 391_558.1, REFERENCE_POSITION, NAVIGATION
    )

    tracking = track_vector(
        STREAM,
        sample_rate,
        intermediate_frequency,
        solution,
        0.0,
        0.02,
        update_interval=0.02,
        doppler_preintegration_duration=0.0,
    )

    first_epoch = tracking.epochs[0]
    assert solution.navigation_ephemerides is not None
    state = np.concatenate(
        (solution.position, solution.velocity, np.array([solution.clock_bias, solution.clock_drift]))
    )
    visible_prns = {
        ephemeris.prn
        for ephemeris in solution.tracking_ephemerides
        if predict_satellite(
            state,
            solution.tow + first_epoch.sample_time,
            ephemeris,
            solution.alpha,
            solution.beta,
            solution.day_of_year,
        ).elevation
        >= np.deg2rad(TrackingSettings().elevation_mask_degrees)
    }
    assert {measurement.prn for measurement in first_epoch.measurements} == visible_prns
    assert len(solution.navigation_ephemerides) > len(solution.ephemerides)
    assert np.linalg.norm(first_epoch.position - REFERENCE_POSITION) < 50.0


def test_tracking_includes_visible_non_acquired_ephemerides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample_file = tmp_path / "samples.stream"
    sample_file.write_bytes(b"\x00")
    ephemerides = [SimpleNamespace(prn=1), SimpleNamespace(prn=2)]
    initial = cast(
        SnapshotSolution,
        SimpleNamespace(
            tow=0.0,
            position=np.zeros(3, dtype=np.float64),
            velocity=np.zeros(3, dtype=np.float64),
            clock_bias=0.0,
            clock_drift=0.0,
            ephemerides=ephemerides[:1],
            tracking_ephemerides=ephemerides,
            alpha=np.zeros(4),
            beta=np.zeros(4),
            day_of_year=1,
        ),
    )

    def predict(_state, _tow, ephemeris, _alpha, _beta, _day_of_year):
        return SatellitePrediction(
            tow=0.0,
            range_rate=0.0,
            unit_los=np.array([1.0, 0.0, 0.0]),
            elevation=np.deg2rad(10.0 if ephemeris.prn == 2 else 30.0),
        )

    def correlate(_samples, _sample_rate, _frequency, prn, *_args, **_kwargs):
        return TrackingMeasurement(prn, 0.0, 0.0, 40.0, 20.0, True)

    monkeypatch.setattr("vector_receiver.tracking.predict_satellite", predict)
    monkeypatch.setattr(
        "vector_receiver.tracking.bit_aligned_tracking_window", lambda *_args, **_kwargs: TrackingWindow(0, 2, 0.0, 0.0)
    )
    monkeypatch.setattr(
        "vector_receiver.tracking.load_samples_sxnsr_at_sample",
        lambda _filename, _start, count: np.zeros(count, dtype=np.float32),
    )
    monkeypatch.setattr("vector_receiver.tracking.correlate_tracking_window", correlate)

    result = track_vector(sample_file, 100.0, 0.0, initial, 0.0, 0.02, settings=TrackingSettings(update_interval=0.02))
    masked_result = track_vector(
        sample_file,
        100.0,
        0.0,
        initial,
        0.0,
        0.02,
        settings=TrackingSettings(update_interval=0.02, elevation_mask_degrees=20.0),
    )

    assert {measurement.prn for measurement in result.epochs[0].measurements} == {1, 2}
    assert {measurement.prn for measurement in masked_result.epochs[0].measurements} == {1}


def test_tracking_skips_missing_navigation_bits_for_only_one_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_file = tmp_path / "samples.stream"
    sample_file.write_bytes(b"\x00\x00\x00")
    bit_directory = tmp_path / "bits"
    bit_directory.mkdir()
    (bit_directory / "prn_01_navigation_bits.txt").write_text("0 01X101" + "0" * 44 + "\n", encoding="ascii")
    ephemeris = SimpleNamespace(prn=1)
    initial = cast(
        SnapshotSolution,
        SimpleNamespace(
            tow=0.0,
            position=np.zeros(3, dtype=np.float64),
            velocity=np.zeros(3, dtype=np.float64),
            clock_bias=0.0,
            clock_drift=0.0,
            tracking_ephemerides=[ephemeris],
            alpha=np.zeros(4),
            beta=np.zeros(4),
            day_of_year=1,
        ),
    )
    captured_bits: list[NDArray[np.int8]] = []

    monkeypatch.setattr(
        "vector_receiver.tracking.predict_satellite",
        lambda *_args: SatellitePrediction(
            tow=0.0, range_rate=0.0, unit_los=np.array([1.0, 0.0, 0.0]), elevation=np.pi / 4.0
        ),
    )
    monkeypatch.setattr(
        "vector_receiver.tracking.bit_aligned_tracking_window",
        lambda desired_sample_time, *_args, **_kwargs: TrackingWindow(
            round(desired_sample_time * 100.0), 4, desired_sample_time, desired_sample_time
        ),
    )
    monkeypatch.setattr(
        "vector_receiver.tracking.load_samples_sxnsr_at_sample",
        lambda _filename, _start, count: np.zeros(count, dtype=np.float32),
    )

    def correlate(_samples, _sample_rate, _frequency, prn, *_args, **kwargs):
        captured_bits.append(kwargs["navigation_bits"])
        return TrackingMeasurement(prn, 0.0, 0.0, 40.0, 20.0, True)

    monkeypatch.setattr("vector_receiver.tracking.correlate_tracking_window", correlate)
    result = track_vector(
        sample_file,
        100.0,
        0.0,
        initial,
        0.0,
        0.08,
        settings=TrackingSettings(
            update_interval=0.04,
            correlation=CorrelationSettings(doppler_preintegration_duration=0.0, correlation_interval=0.04),
            navigation_bits_directory=bit_directory,
        ),
    )

    assert len(result.epochs) == 2
    assert result.epochs[0].measurements == ()
    assert [measurement.prn for measurement in result.epochs[1].measurements] == [1]
    assert len(captured_bits) == 1
    np.testing.assert_array_equal(captured_bits[0], [0, 1])


def test_ekf_weights_measurements_by_cn0() -> None:
    prediction = SatellitePrediction(tow=0.0, range_rate=0.0, unit_los=np.array([1.0, 0.0, 0.0]), elevation=np.pi / 4.0)
    code_phase = GPS_CA_CODE_PERIOD - 1.0e-6
    initial_covariance = np.diag([1.0e6, 1.0e6, 1.0e6, 1.0e4, 1.0e4, 1.0e4, 1.0e6, 1.0e4])

    updates = []
    for cn0 in (30.0, 50.0):
        state = EkfState(np.zeros(8, dtype=np.float64), initial_covariance.copy())
        measurement = TrackingMeasurement(7, code_phase, 10.0, cn0, 100.0, True)
        update_ekf(state, [prediction], [measurement], 20_480_000.0)
        updates.append(state)

    assert abs(updates[1].value[0]) > abs(updates[0].value[0])
    assert updates[1].covariance[0, 0] < updates[0].covariance[0, 0]


def test_flight_recording_acquisition_rejects_noise_peaks() -> None:
    samples = load_samples_sxnsr(STREAM, 20_480_000.0, 0.01)

    acquisition = acquire(samples, 20_480_000.0, 5_499_998.47412109)

    np.testing.assert_array_equal(acquisition.prn, [1, 4, 11, 13, 17, 20, 23, 31, 32])


def test_acquisition_scales_code_rate_by_carrier_doppler(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_rate = 2_046_000.0
    intermediate_frequency = 99_750.0
    doppler = 1_200.0
    code_phase = 0.00025
    sample_count = round(0.01 * sample_rate)
    time = np.arange(sample_count, dtype=np.float64) / sample_rate
    code = _code_samples(7, time, code_phase, doppler, sample_rate)
    samples = (code * np.cos(2.0 * np.pi * (intermediate_frequency + doppler) * time)).astype(np.float32)

    from vector_receiver import acquisition as acquisition_module

    integrated_chip_rates = []
    integrate_code_bins = acquisition_module._integrate_code_bins

    def record_chip_rate(baseband, rate, chip_rate):
        integrated_chip_rates.append(chip_rate)
        return integrate_code_bins(baseband, rate, chip_rate)

    monkeypatch.setattr(acquisition_module, "_integrate_code_bins", record_chip_rate)
    acquisition = acquire(samples, sample_rate, intermediate_frequency)

    index = int(np.flatnonzero(acquisition.prn == 7)[0])
    assert acquisition.doppler[index] == pytest.approx(doppler, abs=50.0)
    assert acquisition.code_phase[index] == pytest.approx(code_phase, abs=1.5 / GPS_CA_CHIP_RATE)
    assert any(
        np.isclose(chip_rate, GPS_CA_CHIP_RATE * (1.0 + doppler / GPS_L1_FREQUENCY))
        for chip_rate in integrated_chip_rates
    )


def test_tracking_correlator_interpolates_sample_tap() -> None:
    sample_rate = 20_480_000.0
    intermediate_frequency = 5_499_998.47412109
    sample_count = 20_000
    prn = 7
    predicted_doppler = 1_250.0
    sample_tow_origin = 391_558.0
    relative_tow = 0.0004
    predicted_tow = sample_tow_origin + relative_tow
    actual_tap = 3.0
    relative_time = np.arange(sample_count) / sample_rate
    direct_code = _code_samples(
        prn,
        relative_time,
        np.mod(relative_tow + 1.0 / GPS_CA_CHIP_RATE, GPS_CA_CODE_PERIOD),
        predicted_doppler,
        sample_rate,
        actual_tap,
    )
    samples = direct_code * np.cos(
        2.0 * np.pi * (intermediate_frequency + predicted_doppler) * np.arange(sample_count) / sample_rate
    )

    measurement = correlate_tracking_window(
        samples.astype(np.float32),
        sample_rate,
        intermediate_frequency,
        prn,
        predicted_tow,
        predicted_doppler,
        sample_tow_origin=sample_tow_origin,
    )

    expected_phase = relative_tow + actual_tap * (1.0 + predicted_doppler / 1.57542e9) / sample_rate
    assert measurement.valid
    assert abs(measurement.code_phase - expected_phase) < 0.1 / sample_rate


def test_tracking_correlator_moves_code_over_one_sample_window() -> None:
    sample_rate = 20_480_000.0
    intermediate_frequency = 5_499_998.47412109
    sample_count = 20_000
    prn = 7
    predicted_doppler = 1_250.0
    predicted_doppler_rate = 1_000_000.0
    predicted_tow = 0.0004
    actual_tap = 3.0
    relative_time = np.arange(sample_count) / sample_rate
    direct_code = _code_samples(
        prn,
        relative_time,
        np.mod(predicted_tow + 1.0 / GPS_CA_CHIP_RATE, GPS_CA_CODE_PERIOD),
        predicted_doppler,
        sample_rate,
        actual_tap,
        doppler_rate=predicted_doppler_rate,
    )
    samples = direct_code * np.cos(
        2.0
        * np.pi
        * (
            (intermediate_frequency + predicted_doppler) * relative_time
            + 0.5 * predicted_doppler_rate * relative_time**2
        )
    )

    measurement = correlate_tracking_window(
        samples.astype(np.float32),
        sample_rate,
        intermediate_frequency,
        prn,
        predicted_tow,
        predicted_doppler,
        predicted_doppler_rate=predicted_doppler_rate,
    )

    actual_tap_time = actual_tap / sample_rate
    expected_phase = (
        predicted_tow
        + actual_tap_time * (1.0 + predicted_doppler / 1.57542e9)
        + 0.5 * actual_tap_time**2 * predicted_doppler_rate / 1.57542e9
    )
    assert measurement.valid
    assert abs(measurement.code_phase - expected_phase) < 0.1 / sample_rate


def test_tracking_code_samples_include_doppler_rate() -> None:
    sample_rate = 20_480_000.0
    relative_time = np.array([-0.01, 0.0, 0.01])
    doppler = 1_250.0
    doppler_rate = 100_000.0
    code_phase = 0.0004
    prn = 7

    samples = _code_samples(prn, relative_time, code_phase, doppler, sample_rate, doppler_rate=doppler_rate)

    chip_phase = (
        code_phase * GPS_CA_CHIP_RATE
        + relative_time * GPS_CA_CHIP_RATE * (1.0 + doppler / 1.57542e9)
        + 0.5 * relative_time**2 * GPS_CA_CHIP_RATE * doppler_rate / 1.57542e9
    )
    expected_indices = np.mod(np.floor(chip_phase), 1023).astype(np.int32)
    np.testing.assert_array_equal(samples, gps_l1_ca(prn)[0][expected_indices])


@pytest.mark.parametrize("residual_doppler", [-47.0, 37.0])
@pytest.mark.parametrize("preintegration_duration", [0.0, 0.0001, 0.00013])
def test_tracking_doppler_grid_matches_direct_mixing(residual_doppler: float, preintegration_duration: float) -> None:
    sample_rate = 20_480_000.0
    sample_count = round(0.02 * sample_rate)
    intermediate_frequency = 5_499_998.47412109
    predicted_doppler = 1_250.0
    predicted_doppler_rate = 100_000.0
    predicted_tow = 0.0004
    relative_time = np.arange(sample_count, dtype=np.float64) / sample_rate
    prompt_code = _code_samples(
        7,
        relative_time,
        predicted_tow + 1.0 / GPS_CA_CHIP_RATE,
        predicted_doppler,
        sample_rate,
        doppler_rate=predicted_doppler_rate,
    )
    predicted_phase = (
        2.0
        * np.pi
        * (
            relative_time * (intermediate_frequency + predicted_doppler)
            + 0.5 * relative_time**2 * predicted_doppler_rate
        )
    )
    samples = (prompt_code * np.cos(predicted_phase + 2.0 * np.pi * residual_doppler * relative_time)).astype(
        np.float32
    )
    measurement = correlate_tracking_window(
        samples,
        sample_rate,
        intermediate_frequency,
        7,
        predicted_tow,
        predicted_doppler,
        retain_correlations=True,
        predicted_doppler_rate=predicted_doppler_rate,
        settings=CorrelationSettings(preintegration_duration),
    )
    doppler_offsets = tracking_doppler_offsets(0.02)

    baseband = samples.astype(np.complex64)
    baseband *= np.exp(1j * predicted_phase).astype(np.complex64)
    expected = np.array(
        [
            abs(
                np.dot(
                    baseband * np.exp(1j * 2.0 * np.pi * float(offset) * relative_time).astype(np.complex64),
                    prompt_code,
                )
            )
            for offset in doppler_offsets
        ],
        dtype=np.float32,
    )
    assert measurement.doppler_correlation is not None
    np.testing.assert_allclose(
        measurement.doppler_correlation,
        expected,
        rtol=5.0e-5,
        atol=float(expected.max()) * (5.0e-6 if preintegration_duration == 0.0 else 1.0e-3),
    )
    assert measurement.valid
    assert abs(measurement.doppler - predicted_doppler - residual_doppler) < 1.0
    if preintegration_duration > 0.0:
        full_rate = correlate_tracking_window(
            samples,
            sample_rate,
            intermediate_frequency,
            7,
            predicted_tow,
            predicted_doppler,
            retain_correlations=True,
            predicted_doppler_rate=predicted_doppler_rate,
            doppler_preintegration_duration=0.0,
        )
        assert measurement.code_correlation is not None
        assert full_rate.code_correlation is not None
        np.testing.assert_array_equal(measurement.code_correlation, full_rate.code_correlation)


def test_doppler_preintegration_retains_short_final_block() -> None:
    values = np.arange(7, dtype=np.float32)
    despread = (values + 1j * values).astype(np.complex64)
    relative_time = (np.arange(7, dtype=np.float64) - 3) / 20_480_000.0

    integrated, midpoints = _preintegrate_doppler(despread, relative_time, 3)

    np.testing.assert_array_equal(integrated, [3.0 + 3.0j, 12.0 + 12.0j, 6.0 + 6.0j])
    np.testing.assert_allclose(midpoints, np.array([-2.0, 1.0, 3.0]) / 20_480_000.0)


@pytest.mark.parametrize("duration", [-0.0001, np.nan, np.inf, 0.005, 0.004999999])
def test_tracking_rejects_invalid_doppler_preintegration(duration: float) -> None:
    with pytest.raises(ValueError, match="Doppler pre-integration duration"):
        correlate_tracking_window(
            np.ones(10, dtype=np.float32),
            20_480_000.0,
            5_499_998.47412109,
            7,
            0.0004,
            1_250.0,
            doppler_preintegration_duration=duration,
        )


def test_tracking_rejects_preintegration_longer_than_sample_window() -> None:
    with pytest.raises(ValueError, match="at least two blocks"):
        correlate_tracking_window(
            np.ones(2048, dtype=np.float32),
            20_480_000.0,
            5_499_998.47412109,
            7,
            0.0004,
            1_250.0,
            doppler_preintegration_duration=0.0001,
        )


def test_cli_can_explicitly_disable_preintegration() -> None:
    parser = _create_parser()

    default_args = parser.parse_args([])
    disabled_args = parser.parse_args(["--no-preintegration"])
    combined_args = parser.parse_args(["--no-preintegration", "--doppler-preintegration-duration", "0.0002"])

    assert default_args.doppler_preintegration_duration == 0.0001
    assert not default_args.no_preintegration
    assert disabled_args.no_preintegration
    assert combined_args.no_preintegration
    assert not any(action.dest == "elevation_mask_degrees" for action in parser._actions)


def test_cli_exposes_long_correlation_inputs() -> None:
    args = _create_parser().parse_args(["--correlation-interval", "0.06", "--navigation-bits", "navigation_bits"])

    assert args.correlation_interval == 0.06
    assert args.navigation_bits == Path("navigation_bits")


def test_tracking_window_uses_tow_bit_edge_and_projects_code_phase() -> None:
    sample_rate = 20_480_000.0
    desired_sample_time = 0.5137
    sample_tow_origin = 391_558.0
    prediction = SatellitePrediction(
        tow=sample_tow_origin + 0.0137, range_rate=0.0, unit_los=np.zeros(3), elevation=np.pi / 4.0
    )

    window = bit_aligned_tracking_window(desired_sample_time, prediction, sample_rate, sample_tow_origin)

    edge_tow = np.floor(prediction.tow / 0.02) * 0.02
    assert window.tow >= edge_tow
    assert window.tow - edge_tow < 2.0 / sample_rate
    assert np.isclose(window.bit_edge_tow, edge_tow)
    measured = TrackingMeasurement(
        prn=7,
        code_phase=np.mod(window.tow - sample_tow_origin, GPS_CA_CODE_PERIOD) + 3.0 / sample_rate,
        doppler=0.0,
        cn0=40.0,
        peak_ratio=20.0,
        valid=True,
    )
    projected = project_measurement_to_sample_time(measured, prediction, window, desired_sample_time)

    expected = np.mod(prediction.tow - sample_tow_origin + 3.0 / sample_rate, GPS_CA_CODE_PERIOD)
    assert np.isclose(projected.code_phase, expected)


def test_tracking_window_scales_signal_tow_by_range_rate() -> None:
    sample_rate = 20_480_000.0
    desired_sample_time = 0.5137
    prediction = SatellitePrediction(tow=0.0137, range_rate=600.0, unit_los=np.zeros(3), elevation=np.pi / 4.0)
    time_scale = 1.0 - prediction.range_rate / SPEED_OF_LIGHT
    edge_time = desired_sample_time - prediction.tow / time_scale

    window = bit_aligned_tracking_window(desired_sample_time, prediction, sample_rate)

    assert window.first_sample == ceil(edge_time * sample_rate - 1.0e-9)
    assert np.isclose(window.tow, prediction.tow + (window.sample_time - desired_sample_time) * time_scale)


def test_tracking_window_accelerates_signal_tow_over_the_bit() -> None:
    sample_rate = 20_480_000.0
    desired_sample_time = 0.5137
    prediction = SatellitePrediction(
        tow=0.0137, range_rate=0.0, range_acceleration=SPEED_OF_LIGHT, unit_los=np.zeros(3), elevation=np.pi / 4.0
    )
    previous_edge_offset = 1.0 - np.sqrt(1.0 + 2.0 * float(np.mod(prediction.tow, 0.02)))
    next_edge_offset = 1.0 - np.sqrt(1.0 - 2.0 * (0.02 - float(np.mod(prediction.tow, 0.02))))
    expected_first_sample = ceil((desired_sample_time + previous_edge_offset) * sample_rate - 1.0e-9)
    expected_stop_sample = ceil((desired_sample_time + next_edge_offset) * sample_rate - 1.0e-9)

    window = bit_aligned_tracking_window(desired_sample_time, prediction, sample_rate)

    assert window.first_sample == expected_first_sample
    assert window.sample_count == expected_stop_sample - expected_first_sample
    projected_tow_offset = (window.sample_time - desired_sample_time) - 0.5 * (
        window.sample_time - desired_sample_time
    ) ** 2
    assert np.isclose(window.tow, prediction.tow + projected_tow_offset)


def test_tracking_window_spans_multiple_bits_from_one_aligned_edge() -> None:
    sample_rate = 20_480_000.0
    desired_sample_time = 0.5137
    sample_tow_origin = 391_558.0
    prediction = SatellitePrediction(
        tow=sample_tow_origin + 0.0137, range_rate=0.0, unit_los=np.zeros(3), elevation=np.pi / 4.0
    )

    window = bit_aligned_tracking_window(
        desired_sample_time, prediction, sample_rate, sample_tow_origin, correlation_interval=0.06
    )

    assert window.first_sample == round(0.5 * sample_rate)
    assert window.sample_count == round(0.06 * sample_rate)
    assert np.isclose(window.tow - sample_tow_origin, 0.0)
    assert np.isclose(window.bit_edge_tow, sample_tow_origin)


def test_tracking_window_preserves_exact_bit_edge_separately_from_sample_tow() -> None:
    sample_rate = 20_480_000.0
    desired_sample_time = 0.5137
    prediction = SatellitePrediction(tow=0.0137, range_rate=600.0, unit_los=np.zeros(3), elevation=np.pi / 4.0)

    window = bit_aligned_tracking_window(desired_sample_time, prediction, sample_rate, correlation_interval=0.06)

    assert window.bit_edge_tow == pytest.approx(0.0)
    assert window.tow > window.bit_edge_tow


def test_navigation_bit_files_supply_week_wrapped_window_bits(tmp_path: Path) -> None:
    final_second = 604799
    final_bits = "01" * 25
    (tmp_path / "prn_04_navigation_bits.txt").write_text(
        f"{final_second} {final_bits}\n0 10" + "0" * 48 + "\n", encoding="ascii"
    )

    channels = load_navigation_bits(tmp_path)
    window_bits = navigation_bits_for_signal_tow(channels[4], 604800.0 - 0.04, 0.06)

    np.testing.assert_array_equal(window_bits, [0, 1, 1])


def test_navigation_bit_lookup_reports_incomplete_window() -> None:
    channel = NavigationBitChannel({0: (0, 0, None, 1)})
    assert navigation_bits_for_signal_tow(channel, 0.0, 0.75) is None
    assert navigation_bits_for_signal_tow(None, 0.0, 0.06) is None


def test_navigation_bit_lookup_uses_row_defined_bit_period() -> None:
    channel = NavigationBitChannel({0: (0, 1, 0, 1)})

    np.testing.assert_array_equal(navigation_bits_for_signal_tow(channel, 0.25, 0.5), [1, 0])
    np.testing.assert_array_equal(navigation_bits_for_signal_tow(channel, 0.249999, 0.25), [0])


def test_long_tracking_correlation_wipes_navigation_data_bits() -> None:
    sample_rate = 2_046_000.0
    correlation_interval = 0.04
    sample_count = round(sample_rate * correlation_interval)
    intermediate_frequency = 99_750.0
    predicted_doppler = 1_250.0
    residual_doppler = 17.25
    predicted_tow = 0.02
    prn = 7
    relative_time = np.arange(sample_count, dtype=np.float64) / sample_rate
    code = _code_samples(prn, relative_time, predicted_tow + 1.0 / GPS_CA_CHIP_RATE, predicted_doppler, sample_rate)
    bit_boundaries = np.repeat([1.0, -1.0], sample_count // 2)
    samples = (
        code
        * bit_boundaries
        * np.cos(2.0 * np.pi * ((intermediate_frequency + predicted_doppler + residual_doppler) * relative_time))
    ).astype(np.float32)

    settings = CorrelationSettings(doppler_preintegration_duration=0.0, correlation_interval=correlation_interval)
    with pytest.raises(ValueError, match="requires navigation bits"):
        correlate_tracking_window(
            samples, sample_rate, intermediate_frequency, prn, predicted_tow, predicted_doppler, settings=settings
        )

    measurement = correlate_tracking_window(
        samples,
        sample_rate,
        intermediate_frequency,
        prn,
        predicted_tow,
        predicted_doppler,
        retain_correlations=True,
        navigation_bits=np.array([0, 1], dtype=np.int8),
        settings=settings,
    )

    assert measurement.valid
    assert measurement.doppler_offsets is not None
    np.testing.assert_allclose(measurement.doppler_offsets, np.arange(-50.0, 50.1, 5.0))
    assert measurement.doppler == pytest.approx(predicted_doppler + residual_doppler, abs=0.25)
    assert measurement.doppler_correlation is not None
    normalized = measurement.doppler_correlation / np.max(measurement.doppler_correlation)
    outside_main_lobe = (measurement.doppler_offsets < residual_doppler - 25.0) | (
        measurement.doppler_offsets > residual_doppler + 25.0
    )
    assert np.max(normalized[outside_main_lobe]) < 0.25


def test_navigation_bit_wipe_accounts_for_fractional_sample_after_edge() -> None:
    sample_rate = 20_480_000.0
    edge_tow = 391_558.02
    fractional_samples = 0.6
    predicted_tow = edge_tow + fractional_samples / sample_rate
    relative_time = np.arange(round(0.04 * sample_rate), dtype=np.float64) / sample_rate
    baseband = np.ones(relative_time.size, dtype=np.complex64)

    _wipe_navigation_bits(baseband, relative_time, predicted_tow, edge_tow, 0.0, 0.0, np.array([0, 1], dtype=np.int8))

    transitions = np.flatnonzero(baseband[1:] != baseband[:-1]) + 1
    np.testing.assert_array_equal(transitions, [np.ceil(0.02 * sample_rate - fractional_samples)])


def test_tracking_window_maps_absolute_tow_to_sample_time_origin() -> None:
    sample_rate = 20_480_000.0
    desired_sample_time = 0.5137
    sample_tow_origin = 391_558.09405969747
    prediction = SatellitePrediction(
        tow=sample_tow_origin + 0.0137, range_rate=0.0, unit_los=np.zeros(3), elevation=np.pi / 4.0
    )

    window = bit_aligned_tracking_window(desired_sample_time, prediction, sample_rate, sample_tow_origin)

    assert window.first_sample == round(0.5 * sample_rate)
    assert window.sample_count == round(0.02 * sample_rate)
    assert np.isclose(window.tow - sample_tow_origin, 0.0)


def test_tracking_geojson_contains_trajectory_and_epochs(tmp_path: Path) -> None:
    epochs = tuple(
        TrackingEpoch(
            sample_time=index * 0.1,
            tow=391_558.1 + index * 0.1,
            position=np.array([3_839_479.7 + index, 721_777.3, 5_025_349.9]),
            velocity=np.array([10.0, -20.0, 5.0]),
            clock_bias=30.0,
            clock_drift=1.0,
            measurements=(
                TrackingMeasurement(1, 0.0, 0.0, 40.0, 20.0, True),
                TrackingMeasurement(2, 0.0, 0.0, 0.0, 1.0, False),
            ),
        )
        for index in range(2)
    )
    tracking = TrackingResult(initial=cast(SnapshotSolution, None), initial_sample_time=0.0, epochs=epochs)

    output = save_tracking_geojson(tracking, tmp_path / "trajectory.geojson")
    document = json.loads(output.read_text(encoding="utf-8"))

    assert document["type"] == "FeatureCollection"
    assert [feature["geometry"]["type"] for feature in document["features"]] == ["LineString", "Point", "Point"]
    assert document["features"][1]["properties"]["valid_prns"] == [1]
    line = document["features"][0]["geometry"]["coordinates"]
    assert len(line) == 2
    assert line[0][0] < line[0][1]


def test_tracking_plot_uses_absolute_shared_z_range(tmp_path: Path, monkeypatch) -> None:
    correlations = [(np.array([1.0, 2.0]), np.array([3.0, 4.0])), (np.array([2.0, 4.0]), np.array([6.0, 8.0]))]
    cn0_values = (35.0, 42.0)
    epochs = tuple(
        TrackingEpoch(
            sample_time=index * 0.1,
            tow=391_558.1 + index * 0.1,
            position=REFERENCE_POSITION,
            velocity=REFERENCE_VELOCITY,
            clock_bias=0.0,
            clock_drift=0.0,
            measurements=(
                TrackingMeasurement(
                    7,
                    0.0,
                    0.0,
                    cn0_values[index],
                    20.0,
                    True,
                    np.asarray(code, dtype=np.float32),
                    np.asarray(doppler, dtype=np.float32),
                ),
            ),
        )
        for index, (code, doppler) in enumerate(correlations)
    )
    tracking = TrackingResult(
        initial=cast(SnapshotSolution, type("Initial", (), {"ephemerides": [type("Eph", (), {"prn": 7})()]})()),
        initial_sample_time=0.0,
        epochs=epochs,
    )
    captured = []

    def write_html_stub(figure, filename, **_kwargs) -> None:
        captured.append((figure, filename))
        Path(filename).write_text("<html>plotly</html>", encoding="utf-8")

    monkeypatch.setattr("vector_receiver.plotting.go.Figure.write_html", write_html_stub)
    save_tracking_plots(tracking, tmp_path)

    figure = captured[0][0]
    assert np.isclose(figure.data[0].cmin, np.sqrt(1.0 * 3.0))
    assert np.isclose(figure.data[0].cmax, np.sqrt(8.0 * 4.0))
    np.testing.assert_allclose(
        np.asarray(figure.frames[1].data[0].z), np.sqrt(correlations[1][1][:, None] * correlations[1][0][None, :])
    )
    assert figure.layout.scene.zaxis.range == (figure.data[0].cmin, figure.data[0].cmax)
    np.testing.assert_allclose(figure.data[1].x, [epoch.tow for epoch in epochs])
    np.testing.assert_allclose(figure.data[1].y, cn0_values)
    assert figure.layout.yaxis.title.text == "C/N0 [dB-Hz]"
    assert figure.frames[1].traces == (0,)


def test_acquisition_plot_exports_all_searched_prns(tmp_path: Path, monkeypatch) -> None:
    from vector_receiver.acquisition import Acquisition

    acquisition = Acquisition(
        prn=np.array([7], dtype=np.int16),
        code_phase=np.array([0.0005]),
        ambiguity=np.array([0.001]),
        doppler=np.array([250.0]),
        cn0=np.array([35.0]),
        doppler_bins=np.array([0.0, 250.0, -250.0]),
        correlation=np.arange(32 * 3 * 1023, dtype=np.float32).reshape(32, 3, 1023),
    )

    def write_html_stub(_figure, filename, **_kwargs) -> None:
        Path(filename).write_text("<html>plotly</html>", encoding="utf-8")

    monkeypatch.setattr("vector_receiver.plotting.go.Figure.write_html", write_html_stub)
    files = save_acquisition_plots(acquisition, tmp_path, frequency_stride=2)

    assert len(files) == 32
    assert files[0] == tmp_path / "prn_01_acquisition.html"
    assert files[-1] == tmp_path / "prn_32_acquisition.html"
    assert all(file.is_file() for file in files)
    assert "plotly" in files[0].read_text(encoding="utf-8").lower()
    assert not list(tmp_path.glob("*.png"))
