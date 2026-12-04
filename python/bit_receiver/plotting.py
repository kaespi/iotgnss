from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .models import BitReceiverResult
from .navigation import parity_failed_bits


def save_bit_plots(
    result: BitReceiverResult,
    output_directory: str | Path,
) -> list[Path]:
    """Save prompt I/Q, noise and parity diagnostics for every channel."""
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for channel in result.channels:
        observations = channel.observations
        tow = [observation.tow for observation in observations]
        phase_corrected = np.asarray(
            [observation.phase_corrected_prompt for observation in observations],
            dtype=np.complex128,
        )
        figure = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=(
                "NCO-corrected prompt I/Q",
                "Differential bit discriminator",
                "Prompt/noise magnitude and reliability",
            ),
        )
        figure.add_trace(
            go.Scatter(
                x=tow,
                y=[
                    observation.differential_prompt.real
                    for observation in observations
                ],
                mode="lines+markers",
                name="Differential real",
                line={"color": "#2ca02c"},
            ),
            row=2,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=tow,
                y=[
                    observation.differential_prompt.imag
                    for observation in observations
                ],
                mode="lines+markers",
                name="Differential imaginary",
                line={"color": "#9467bd"},
            ),
            row=2,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=tow,
                y=phase_corrected.real,
                mode="lines+markers",
                name="Prompt I",
                line={"color": "#1f77b4"},
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=tow,
                y=phase_corrected.imag,
                mode="lines+markers",
                name="Prompt Q",
                line={"color": "#ff7f0e"},
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=tow,
                y=[abs(value) for value in phase_corrected],
                mode="lines+markers",
                name="Prompt magnitude",
            ),
            row=3,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=tow,
                y=[observation.noise_magnitude for observation in observations],
                mode="lines",
                name="Noise-tap magnitude",
            ),
            row=3,
            col=1,
        )
        parity_failures = parity_failed_bits(channel)
        figure.add_trace(
            go.Scatter(
                x=[
                    observation.tow
                    for observation in observations
                    if not observation.bit_valid
                    or observation.bit_index in parity_failures
                ],
                y=[
                    0.0
                    for observation in observations
                    if not observation.bit_valid
                    or observation.bit_index in parity_failures
                ],
                mode="markers",
                name="Unknown/rejected bit",
                marker={"symbol": "x", "size": 10, "color": "#d62728"},
            ),
            row=3,
            col=1,
        )
        parity_good = sum(check.valid for check in channel.parity_checks)
        parity_bad = len(channel.parity_checks) - parity_good
        polarity = (
            "relative (possible global inversion)"
            if channel.inversion is None
            else ("inverted" if channel.inversion else "normal")
        )
        figure.update_layout(
            title=(
                f"GPS PRN {channel.prn} navigation-bit tracking - "
                f"polarity {polarity}, parity {parity_good}/{parity_good + parity_bad}"
            ),
            xaxis3_title="GPS signal TOW [s]",
            margin={"l": 60, "r": 30, "b": 40, "t": 80},
        )
        figure.update_yaxes(title_text="Complex correlation", row=1, col=1)
        figure.update_yaxes(title_text="Differential correlation", row=2, col=1)
        figure.update_yaxes(title_text="Magnitude", row=3, col=1)
        filename = destination / f"prn_{channel.prn:02d}_navigation_bits.html"
        figure.write_html(filename, include_plotlyjs=True, full_html=True)
        saved.append(filename)
    return saved
