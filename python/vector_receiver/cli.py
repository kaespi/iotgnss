import argparse
from pathlib import Path

import numpy as np

from .constants import DOPPLER_PREINTEGRATION_DURATION, TRACKING_CORRELATION_DURATION
from .io import load_samples_sxnsr
from .navigation import SPEED_OF_LIGHT, ecef_to_geodetic
from .output import save_tracking_geojson, save_tracking_solutions
from .plotting import save_acquisition_plots, save_tracking_plots
from .receiver import VectorReceiver
from .settings import AcquisitionSettings, CorrelationSettings, ReceiverSettings, TrackingSettings

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STREAM = DEFAULT_ROOT / "matlab" / "snapshotReceiver" / "testdata" / "sxnsr_test_data_flight.stream"
DEFAULT_NAV = DEFAULT_ROOT / "matlab" / "snapshotReceiver" / "testdata" / "sxnsr_test_data_flight.12n"


def _vector(value: str) -> np.ndarray:
    components = np.fromstring(value, sep=",")
    if components.size != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated values")
    return components


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NumPy GPS L1 snapshot-to-vector receiver")
    parser.add_argument("--samples", type=Path, default=DEFAULT_STREAM)
    parser.add_argument("--nav", type=Path, default=DEFAULT_NAV)
    parser.add_argument("--sample-rate", type=float, default=20_480_000.0)
    parser.add_argument("--intermediate-frequency", type=float, default=5_499_998.47412109)
    parser.add_argument("--offset", type=float, default=0.0, help="offset into the samples file in seconds")
    parser.add_argument("--duration", type=float, help="duration of the initial acquisition snapshot in seconds")
    parser.add_argument(
        "--tracking-duration", type=float, default=0.0, help="seconds of vector tracking after the initial snapshot fix"
    )
    parser.add_argument(
        "--update-interval", type=float, default=0.1, help="navigation update interval in seconds (default: 0.1)"
    )
    parser.add_argument(
        "--correlation-interval",
        type=float,
        default=TRACKING_CORRELATION_DURATION,
        help="bit-aligned correlation interval in integer multiples of 20 ms (default: 0.02)",
    )
    parser.add_argument(
        "--navigation-bits",
        type=Path,
        metavar="DIRECTORY",
        help="directory containing bit_receiver prn_XX_navigation_bits.txt files for long correlation",
    )
    parser.add_argument(
        "--doppler-preintegration-duration",
        type=float,
        default=DOPPLER_PREINTEGRATION_DURATION,
        help="Doppler pre-integration in seconds (default: 0.0001; 0 disables)",
    )
    parser.add_argument("--no-preintegration", action="store_true", help="disable Doppler pre-integration")
    parser.add_argument("--tow", type=float, default=391_558.1)
    parser.add_argument(
        "--plot-acquisition", type=Path, metavar="DIRECTORY", help="save a 3-D HTML acquisition plot for all 32 PRNs"
    )
    parser.add_argument(
        "--plot-tracking",
        type=Path,
        metavar="DIRECTORY",
        help="save a tracking correlation HTML plot for every acquired PRN",
    )
    parser.add_argument(
        "--tracking-output", type=Path, metavar="CSV", help="write navigation and receiver clock states to CSV"
    )
    parser.add_argument(
        "--tracking-geojson",
        type=Path,
        metavar="GEOJSON",
        help="write the WGS84 trajectory and epoch points as GeoJSON",
    )
    parser.add_argument(
        "--initial-ecef",
        type=_vector,
        default=np.array([3_839_479.7, 721_777.3, 5_025_349.9]),
        help="coarse initial ECEF position (x,y,z)",
    )
    return parser


def _report_progress(elapsed: float, duration: float) -> None:
    if elapsed == duration or elapsed % 1.0 < 1.0e-9:
        print(f"Progress: {elapsed:.1f}s/{duration:.1f}s")


def main() -> None:
    args = _create_parser().parse_args()
    acquisition_duration = args.duration
    if acquisition_duration is None and args.tracking_duration > 0.0:
        acquisition_duration = TRACKING_CORRELATION_DURATION

    samples = load_samples_sxnsr(args.samples, args.sample_rate, acquisition_duration, offset=args.offset)
    initial_sample_time = int(args.sample_rate * args.offset) / args.sample_rate
    receiver = VectorReceiver(
        settings=ReceiverSettings(args.sample_rate, args.intermediate_frequency, args.nav, args.initial_ecef)
    )
    initial = receiver.initialize(
        samples,
        args.tow + initial_sample_time,
        settings=AcquisitionSettings(retain_correlations=args.plot_acquisition is not None),
    )
    latitude, longitude, altitude = ecef_to_geodetic(initial.position)
    print(f"acquired PRNs: {', '.join(map(str, initial.acquisition.prn))}")
    print(f"time of week: {initial.tow:.3f} s")
    print(
        "ECEF position [m]: " f"[{initial.position[0]:.3f}, {initial.position[1]:.3f}, " f"{initial.position[2]:.3f}]"
    )
    print(
        "ECEF velocity [m/s]: " f"[{initial.velocity[0]:.3f}, {initial.velocity[1]:.3f}, " f"{initial.velocity[2]:.3f}]"
    )
    print("geodetic: " f"{np.degrees(latitude):.8f}, {np.degrees(longitude):.8f}, " f"{altitude:.1f} m")
    if args.plot_acquisition is not None:
        plots = save_acquisition_plots(initial.acquisition, args.plot_acquisition)
        print(f"saved {len(plots)} acquisition plots to {args.plot_acquisition}")

    if args.tracking_duration <= 0.0:
        return

    tracking = receiver.track(
        args.samples,
        initial,
        initial_sample_time,
        args.tracking_duration,
        progress_callback=_report_progress,
        settings=TrackingSettings(
            update_interval=args.update_interval,
            retain_correlations=args.plot_tracking is not None,
            correlation=CorrelationSettings(
                0.0 if args.no_preintegration else args.doppler_preintegration_duration, args.correlation_interval
            ),
            navigation_bits_directory=args.navigation_bits,
        ),
    )
    if not tracking.epochs:
        raise RuntimeError("tracking duration produced no navigation epochs")
    final = tracking.epochs[-1]
    print(f"tracking epochs: {len(tracking.epochs)}")
    print(f"final time of week: {final.tow:.3f} s")
    print(
        "final ECEF position [m]: " f"[{final.position[0]:.3f}, {final.position[1]:.3f}, " f"{final.position[2]:.3f}]"
    )
    print(
        "final ECEF velocity [m/s]: " f"[{final.velocity[0]:.3f}, {final.velocity[1]:.3f}, " f"{final.velocity[2]:.3f}]"
    )
    print(
        "receiver clock: "
        f"offset {final.clock_bias / SPEED_OF_LIGHT:.9f} s, "
        f"drift {final.clock_drift / SPEED_OF_LIGHT:.3e}"
    )
    if args.tracking_output is not None:
        output = save_tracking_solutions(tracking, args.tracking_output)
        print(f"saved tracking solutions to {output}")
    if args.tracking_geojson is not None:
        output = save_tracking_geojson(tracking, args.tracking_geojson)
        print(f"saved tracking trajectory to {output}")
    if args.plot_tracking is not None:
        plots = save_tracking_plots(tracking, args.plot_tracking)
        print(f"saved {len(plots)} tracking plots to {args.plot_tracking}")
