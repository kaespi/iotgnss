import json
from pathlib import Path

import numpy as np

from snapshot_receiver.acquisition import acquire
from snapshot_receiver.codes import gps_l1_ca
from snapshot_receiver.io import load_samples_sxnsr
from snapshot_receiver.navigation import parse_rinex_navigation
from snapshot_receiver.plotting import save_acquisition_plots
from snapshot_receiver.receiver import snapshot_receiver
from snapshot_receiver.tracking import (
    GPS_CA_CHIP_RATE,
    GPS_CA_CODE_PERIOD,
    _code_samples,
    correlate_tracking_window,
    save_tracking_geojson,
    TrackingEpoch,
    TrackingMeasurement,
    TrackingResult,
)


ROOT = Path(__file__).resolve().parents[2]
TESTDATA = ROOT / "matlab" / "snapshotReceiver" / "testdata"
STREAM = TESTDATA / "sxnsr_test_data_flight.stream"
NAVIGATION = TESTDATA / "sxnsr_test_data_flight.12n"
REFERENCE_POSITION = np.array([3_839_479.7, 721_777.3, 5_025_349.9])
REFERENCE_VELOCITY = np.array([18.19, -79.33, -11.43])


def test_two_bit_unpacking() -> None:
    samples = load_samples_sxnsr(STREAM, 20_480_000.0, 4 / 20_480_000.0)
    np.testing.assert_array_equal(samples, [1.0, -2.0, 1.0, 1.0])


def test_two_bit_unpacking_with_offset(tmp_path: Path) -> None:
    stream = tmp_path / "offset.stream"
    stream.write_bytes(bytes([0b11100100, 0b00011011]))

    samples = load_samples_sxnsr(
        stream,
        sample_rate=4.0,
        duration=0.75,
        offset=0.5,
    )

    np.testing.assert_array_equal(samples, [-2.0, -1.0, -1.0])


def test_gps_ca_matches_repository_reference() -> None:
    expected = np.fromiter(
        (1 if bit == "1" else -1 for bit in (ROOT / "src" / "codes" / "gps_l1_ca_codes.txt").read_text().splitlines()[0]),
        dtype=np.int8,
    )
    np.testing.assert_array_equal(gps_l1_ca(1)[0], expected)


def test_rinex_navigation_values() -> None:
    ephemerides, day_of_year, alpha, beta = parse_rinex_navigation(
        NAVIGATION, [1, 15, 32], 391_558.1
    )
    assert [eph.prn for eph in ephemerides] == [1, 15, 32]
    assert [eph.t_oe for eph in ephemerides] == [396_000.0, 396_000.0, 396_000.0]
    assert day_of_year == 26
    np.testing.assert_allclose(alpha, [1.770e-8, -7.451e-9, -5.960e-8, 1.192e-7])
    np.testing.assert_allclose(beta, [131100.0, -131100.0, 65540.0, -262100.0])


def test_flight_recording_position_and_velocity() -> None:
    samples = load_samples_sxnsr(STREAM, 20_480_000.0)
    tow, position, velocity, acquisition = snapshot_receiver(
        samples,
        20_480_000.0,
        5_499_998.47412109,
        391_558.1,
        REFERENCE_POSITION,
        NAVIGATION,
    )

    assert len(acquisition) >= 6
    assert abs(tow - 391_558.1) < 1.0
    assert np.linalg.norm(position - REFERENCE_POSITION) < 500.0
    assert np.linalg.norm(velocity - REFERENCE_VELOCITY) < 10.0


def test_flight_recording_acquisition_rejects_noise_peaks() -> None:
    samples = load_samples_sxnsr(STREAM, 20_480_000.0, 0.01)

    acquisition = acquire(samples, 20_480_000.0, 5_499_998.47412109)

    np.testing.assert_array_equal(
        acquisition.prn,
        [1, 4, 11, 13, 17, 20, 23, 31, 32],
    )


def test_tracking_correlator_interpolates_sample_tap() -> None:
    sample_rate = 20_480_000.0
    intermediate_frequency = 5_499_998.47412109
    sample_count = 20_000
    prn = 7
    predicted_doppler = 1_250.0
    predicted_code_phase = 0.0004
    actual_tap = 3.0
    relative_time = (np.arange(sample_count) - sample_count // 2) / sample_rate
    direct_code = _code_samples(
        prn,
        relative_time,
        np.mod(
            predicted_code_phase + 1.0 / GPS_CA_CHIP_RATE,
            GPS_CA_CODE_PERIOD,
        ),
        predicted_doppler,
        sample_rate,
        actual_tap,
    )
    samples = direct_code * np.cos(
        2.0
        * np.pi
        * (intermediate_frequency + predicted_doppler)
        * np.arange(sample_count)
        / sample_rate
    )

    measurement = correlate_tracking_window(
        samples.astype(np.float32),
        sample_rate,
        intermediate_frequency,
        prn,
        predicted_code_phase,
        predicted_doppler,
    )

    expected_phase = (
        predicted_code_phase
        + actual_tap
        * (1.0 + predicted_doppler / 1.57542e9)
        / sample_rate
    )
    assert measurement.valid
    assert abs(measurement.code_phase - expected_phase) < 0.1 / sample_rate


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
    tracking = TrackingResult(
        initial=None,  # type: ignore[arg-type]
        initial_sample_time=0.0,
        epochs=epochs,
    )

    output = save_tracking_geojson(tracking, tmp_path / "trajectory.geojson")
    document = json.loads(output.read_text(encoding="utf-8"))

    assert document["type"] == "FeatureCollection"
    assert [feature["geometry"]["type"] for feature in document["features"]] == [
        "LineString",
        "Point",
        "Point",
    ]
    assert document["features"][1]["properties"]["valid_prns"] == [1]
    line = document["features"][0]["geometry"]["coordinates"]
    assert len(line) == 2
    assert line[0][0] < line[0][1]


def test_acquisition_plot_exports_all_searched_prns(tmp_path: Path, monkeypatch) -> None:
    from snapshot_receiver.acquisition import Acquisition

    acquisition = Acquisition(
        prn=np.array([7], dtype=np.int16),
        code_phase=np.array([0.0005]),
        ambiguity=np.array([0.001]),
        doppler=np.array([250.0]),
        cn0=np.array([35.0]),
        doppler_bins=np.array([0.0, 250.0, -250.0]),
        correlation=np.arange(32 * 3 * 1023, dtype=np.float32).reshape(
            32, 3, 1023
        ),
    )

    def write_html_stub(figure, filename, **kwargs) -> None:
        Path(filename).write_text("<html>plotly</html>", encoding="utf-8")

    monkeypatch.setattr("snapshot_receiver.plotting.go.Figure.write_html", write_html_stub)
    files = save_acquisition_plots(
        acquisition,
        tmp_path,
        frequency_stride=2,
    )

    assert len(files) == 32
    assert files[0] == tmp_path / "prn_01_acquisition.html"
    assert files[-1] == tmp_path / "prn_32_acquisition.html"
    assert all(file.is_file() for file in files)
    assert "plotly" in files[0].read_text(encoding="utf-8").lower()
    assert not list(tmp_path.glob("*.png"))
