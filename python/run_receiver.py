import argparse
from pathlib import Path

import numpy as np

from snapshot_receiver.io import load_samples_sxnsr
from snapshot_receiver.navigation import ecef_to_geodetic
from snapshot_receiver.plotting import save_acquisition_plots, save_tracking_plots
from snapshot_receiver.receiver import initialize_receiver
from snapshot_receiver.tracking import (
    TRACKING_CORRELATION_DURATION,
    save_tracking_geojson,
    save_tracking_solutions,
    track_receiver,
)


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STREAM = DEFAULT_ROOT / "matlab" / "snapshotReceiver" / "testdata" / "sxnsr_test_data_flight.stream"
DEFAULT_NAV = DEFAULT_ROOT / "matlab" / "snapshotReceiver" / "testdata" / "sxnsr_test_data_flight.12n"


def _vector(value: str) -> np.ndarray:
    components = np.fromstring(value, sep=",")
    if components.size != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated values")
    return components


def main() -> None:
    parser = argparse.ArgumentParser(description="NumPy GPS L1 snapshot receiver")
    parser.add_argument("--samples", type=Path, default=DEFAULT_STREAM)
    parser.add_argument("--nav", type=Path, default=DEFAULT_NAV)
    parser.add_argument("--sample-rate", type=float, default=20_480_000.0)
    parser.add_argument("--intermediate-frequency", type=float, default=5_499_998.47412109)
    parser.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="offset into the samples file in seconds",
    )
    parser.add_argument("--duration", type=float, help="snapshot duration in seconds")
    parser.add_argument(
        "--tracking-duration",
        type=float,
        default=0.0,
        help="seconds of vector tracking after the initial snapshot fix",
    )
    parser.add_argument(
        "--update-interval",
        type=float,
        default=0.1,
        help="navigation update interval in seconds (default: 0.1)",
    )
    parser.add_argument("--tow", type=float, default=391_558.1)
    parser.add_argument(
        "--plot-acquisition",
        type=Path,
        metavar="DIRECTORY",
        help="save an interactive 3-D HTML acquisition plot for all 32 PRNs",
    )
    parser.add_argument(
        "--plot-tracking",
        type=Path,
        metavar="DIRECTORY",
        help="save one slider-enabled tracking HTML plot per acquired PRN",
    )
    parser.add_argument(
        "--tracking-output",
        type=Path,
        metavar="CSV",
        help="write navigation and receiver clock states to CSV",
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
    args = parser.parse_args()

    acquisition_duration = args.duration
    if acquisition_duration is None and args.tracking_duration > 0.0:
        acquisition_duration = TRACKING_CORRELATION_DURATION
    samples = load_samples_sxnsr(
        args.samples,
        args.sample_rate,
        acquisition_duration,
        offset=args.offset,
    )
    initial_sample_time = int(args.sample_rate * args.offset) / args.sample_rate
    solution = initialize_receiver(
        samples,
        args.sample_rate,
        args.intermediate_frequency,
        args.tow + initial_sample_time,
        args.initial_ecef,
        args.nav,
        retain_correlations=args.plot_acquisition is not None,
    )
    tow = solution.tow
    position = solution.position
    velocity = solution.velocity
    acquisition = solution.acquisition
    latitude, longitude, altitude = ecef_to_geodetic(position)
    print(f"acquired PRNs: {', '.join(map(str, acquisition.prn))}")
    print(f"time of week: {tow:.3f} s")
    print(
        "ECEF position [m]: "
        f"[{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}]"
    )
    print(
        "ECEF velocity [m/s]: "
        f"[{velocity[0]:.3f}, {velocity[1]:.3f}, {velocity[2]:.3f}]"
    )
    print(
        "geodetic: "
        f"{np.degrees(latitude):.8f}, {np.degrees(longitude):.8f}, {altitude:.1f} m"
    )
    if args.plot_acquisition is not None:
        plots = save_acquisition_plots(acquisition, args.plot_acquisition)
        print(f"saved {len(plots)} acquisition plots to {args.plot_acquisition}")
    if args.tracking_duration > 0.0:
        tracking = track_receiver(
            args.samples,
            args.sample_rate,
            args.intermediate_frequency,
            solution,
            initial_sample_time,
            args.tracking_duration,
            args.update_interval,
            retain_correlations=args.plot_tracking is not None,
        )
        if not tracking.epochs:
            raise RuntimeError("tracking duration produced no navigation epochs")
        final = tracking.epochs[-1]
        print(f"tracking epochs: {len(tracking.epochs)}")
        print(f"final time of week: {final.tow:.3f} s")
        print(
            "final ECEF position [m]: "
            f"[{final.position[0]:.3f}, {final.position[1]:.3f}, "
            f"{final.position[2]:.3f}]"
        )
        print(
            "final ECEF velocity [m/s]: "
            f"[{final.velocity[0]:.3f}, {final.velocity[1]:.3f}, "
            f"{final.velocity[2]:.3f}]"
        )
        print(
            "receiver clock: "
            f"offset {final.clock_bias / 299_792_458.0:.9f} s, "
            f"drift {final.clock_drift / 299_792_458.0:.3e}"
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


if __name__ == "__main__":
    main()
