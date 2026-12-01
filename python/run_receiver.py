import argparse
from pathlib import Path

import numpy as np

from snapshot_receiver.io import load_samples_sxnsr
from snapshot_receiver.navigation import ecef_to_geodetic
from snapshot_receiver.plotting import save_acquisition_plots
from snapshot_receiver.receiver import snapshot_receiver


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
    parser.add_argument("--tow", type=float, default=391_558.1)
    parser.add_argument(
        "--plot-acquisition",
        type=Path,
        metavar="DIRECTORY",
        help="save an interactive 3-D HTML acquisition plot for all 32 PRNs",
    )
    parser.add_argument(
        "--initial-ecef",
        type=_vector,
        default=np.array([3_839_479.7, 721_777.3, 5_025_349.9]),
        help="coarse initial ECEF position (x,y,z)",
    )
    args = parser.parse_args()

    samples = load_samples_sxnsr(
        args.samples,
        args.sample_rate,
        args.duration,
        offset=args.offset,
    )
    tow, position, velocity, acquisition = snapshot_receiver(
        samples,
        args.sample_rate,
        args.intermediate_frequency,
        args.tow + args.offset,
        args.initial_ecef,
        args.nav,
        retain_correlations=args.plot_acquisition is not None,
    )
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


if __name__ == "__main__":
    main()
