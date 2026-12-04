import argparse
from pathlib import Path

import numpy as np

from vector_receiver.initialization import initialize_snapshot
from vector_receiver.io import load_samples_sxnsr

from .output import resolved_bit_count, save_navigation_bits
from .plotting import save_bit_plots
from .receiver import track_navigation_bits


DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STREAM = (
    DEFAULT_ROOT
    / "matlab"
    / "snapshotReceiver"
    / "testdata"
    / "sxnsr_test_data_flight.stream"
)
DEFAULT_NAV = (
    DEFAULT_ROOT
    / "matlab"
    / "snapshotReceiver"
    / "testdata"
    / "sxnsr_test_data_flight.12n"
)


def _vector(value: str) -> np.ndarray:
    components = np.fromstring(value, sep=",")
    if components.size != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated values")
    return components


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone GPS L1 C/A navigation-bit receiver"
    )
    parser.add_argument("--samples", type=Path, default=DEFAULT_STREAM)
    parser.add_argument("--nav", type=Path, default=DEFAULT_NAV)
    parser.add_argument("--sample-rate", type=float, default=20_480_000.0)
    parser.add_argument(
        "--intermediate-frequency",
        type=float,
        default=5_499_998.47412109,
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="offset into the samples file in seconds",
    )
    parser.add_argument(
        "--acquisition-duration",
        type=float,
        default=0.02,
        help="snapshot acquisition duration in seconds (default: 0.02)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=6.0,
        help="seconds of independent bit tracking (default: 6)",
    )
    parser.add_argument("--tow", type=float, default=391_558.1)
    parser.add_argument(
        "--minimum-cn0",
        type=float,
        default=20.0,
        help="minimum C/N0 in dB-Hz for a reliable bit (default: 20)",
    )
    parser.add_argument(
        "--minimum-phase-confidence",
        type=float,
        default=0.2,
        help=(
            "minimum |Re(z)|/|z| for coherent or differential bit decision "
            "(default: 0.2)"
        ),
    )
    parser.add_argument(
        "--polarity",
        choices=("auto", "normal", "inverted"),
        default="auto",
        help="navigation-data polarity handling (default: detect from preamble)",
    )
    parser.add_argument(
        "--doppler-preintegration-duration",
        type=float,
        default=0.0001,
        help="prompt Doppler pre-integration in seconds (0 disables)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("python") / "navigation_bits",
        help="directory for per-PRN navigation-bit text files",
    )
    parser.add_argument(
        "--plots",
        type=Path,
        default=Path("python") / "navigation_bit_plots",
        help="directory for per-PRN interactive diagnostic plots",
    )
    parser.add_argument(
        "--initial-ecef",
        type=_vector,
        default=np.array([3_839_479.7, 721_777.3, 5_025_349.9]),
        help="coarse initial ECEF position (x,y,z)",
    )
    return parser


def main() -> None:
    args = _create_parser().parse_args()
    samples = load_samples_sxnsr(
        args.samples,
        args.sample_rate,
        args.acquisition_duration,
        offset=args.offset,
    )
    initial_sample_time = (
        int(args.sample_rate * args.offset) / args.sample_rate
    )
    initial = initialize_snapshot(
        samples,
        args.sample_rate,
        args.intermediate_frequency,
        args.tow + initial_sample_time,
        args.initial_ecef,
        args.nav,
    )
    print(f"acquired PRNs: {', '.join(map(str, initial.acquisition.prn))}")
    result = track_navigation_bits(
        args.samples,
        args.sample_rate,
        args.intermediate_frequency,
        initial,
        initial_sample_time,
        args.duration,
        args.minimum_cn0,
        args.polarity,
        progress_callback=lambda channel, bit, channels: (
            print(f"channel {channel + 1}/{channels}: {bit} bits")
            if bit % 50 == 0
            else None
        ),
        doppler_preintegration_duration=args.doppler_preintegration_duration,
        minimum_phase_confidence=args.minimum_phase_confidence,
    )
    bit_files = save_navigation_bits(result, args.output)
    plot_files = save_bit_plots(result, args.plots)
    for channel in result.channels:
        parity_good = sum(check.valid for check in channel.parity_checks)
        weak_bits = sum(
            not observation.bit_valid
            and observation.cn0 >= args.minimum_cn0
            for observation in channel.observations
        )
        low_cn0_bits = sum(
            observation.cn0 < args.minimum_cn0
            for observation in channel.observations
        )
        polarity_status = (
            "resolved"
            if channel.inversion is not None
            else "relative; possible global inversion"
        )
        print(
            f"PRN {channel.prn:02d}: "
            f"{resolved_bit_count(channel)}/{len(channel.observations)} bits, "
            f"parity {parity_good}/{len(channel.parity_checks)}, "
            f"polarity {polarity_status}, "
            f"low-C/N0 {low_cn0_bits}, low-confidence {weak_bits}"
        )
    print(f"saved {len(bit_files)} bit files to {args.output}")
    print(f"saved {len(plot_files)} diagnostic plots to {args.plots}")
