from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .acquisition import Acquisition
from .constants import CODE_TAP_OFFSETS
from .models import TrackingEpoch, TrackingMeasurement, TrackingResult


def save_acquisition_plots(
    acquisition: Acquisition, output_directory: str | Path, code_window_chips: int = 24, frequency_stride: int = 1
) -> list[Path]:
    """Save an interactive 3-D acquisition surface for every searched PRN."""
    if acquisition.doppler_bins is None or acquisition.correlation is None:
        raise ValueError(
            "Acquisition correlation data is unavailable; " "run acquisition with retain_correlations=True"
        )
    if code_window_chips < 1 or frequency_stride < 1:
        raise ValueError("plot window and stride must be positive")
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    chip_rate = 1.023e6
    code_length = 1023
    doppler_order = np.argsort(acquisition.doppler_bins)
    doppler = acquisition.doppler_bins[doppler_order][::frequency_stride]
    offsets = np.arange(-code_window_chips, code_window_chips + 1)
    acquired_prns = {int(prn): index for index, prn in enumerate(acquisition.prn)}

    saved: list[Path] = []
    for satellite_index, satellite_correlation in enumerate(acquisition.correlation):
        prn = satellite_index + 1
        doppler_row, peak_index = np.unravel_index(np.argmax(satellite_correlation), satellite_correlation.shape)
        phase_indices = np.mod(peak_index + offsets, code_length)
        code_phase = np.mod(code_length / chip_rate - (peak_index + offsets + 1) / chip_rate, code_length / chip_rate)
        phase_order = np.argsort(code_phase)
        surface = satellite_correlation[doppler_order][::frequency_stride]
        surface = surface[:, phase_indices][:, phase_order]
        maximum = np.max(surface)
        if maximum > 0.0:
            surface = surface / maximum

        ordered_phase_us = code_phase[phase_order] * 1.0e6
        peak_doppler = float(acquisition.doppler_bins[int(doppler_row)])
        if prn in acquired_prns:
            hit_index = acquired_prns[prn]
            title = (
                f"GPS PRN {prn} acquisition - detected "
                f"({peak_doppler:.0f} Hz, "
                f"C/N0 {acquisition.cn0[hit_index]:.1f} dB-Hz)"
            )
        else:
            title = f"GPS PRN {prn} acquisition - not detected " f"(peak {peak_doppler:.0f} Hz)"

        figure = go.Figure(
            data=[
                go.Surface(
                    x=doppler,
                    y=ordered_phase_us,
                    z=surface.T,
                    colorscale="Viridis",
                    colorbar={"title": "Normalized correlation"},
                )
            ]
        )
        figure.update_layout(
            title=title,
            scene={
                "xaxis_title": "Doppler frequency [Hz]",
                "yaxis_title": "Code phase [us]",
                "zaxis_title": "Normalized correlation",
            },
            margin={"l": 0, "r": 0, "b": 0, "t": 50},
        )
        filename = destination / f"prn_{prn:02d}_acquisition.html"
        figure.write_html(filename, include_plotlyjs=True, full_html=True, config={"responsive": True})
        saved.append(filename)
    return saved


def save_tracking_plots(tracking: TrackingResult, output_directory: str | Path) -> list[Path]:
    """Save slider-driven correlation surfaces and C/N0 histories for every tracked PRN."""
    if not tracking.epochs:
        raise ValueError("No tracking epochs are available")
    if any(
        measurement.code_correlation is None or measurement.doppler_correlation is None
        for epoch in tracking.epochs
        for measurement in epoch.measurements
    ):
        raise ValueError("Tracking correlation data is unavailable")

    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for prn in tracking.prns:
        channel_epochs: list[tuple[int, TrackingEpoch, TrackingMeasurement]] = []
        surfaces: list[NDArray[np.float32]] = []
        for epoch_index, epoch in enumerate(tracking.epochs):
            measurement = next((entry for entry in epoch.measurements if entry.prn == prn), None)
            if measurement is None:
                continue
            code = measurement.code_correlation
            doppler = measurement.doppler_correlation
            assert code is not None and doppler is not None
            channel_epochs.append((epoch_index, epoch, measurement))
            surfaces.append(np.sqrt(doppler[:, None] * code[None, :], dtype=np.float64).astype(np.float32))
        if not channel_epochs:
            continue
        z_min = float(min(np.min(surface) for surface in surfaces))
        z_max = float(max(np.max(surface) for surface in surfaces))

        frames: list[go.Frame] = []
        for (epoch_index, _, measurement), surface in zip(channel_epochs, surfaces):
            frames.append(
                go.Frame(
                    name=str(epoch_index),
                    traces=[0],
                    data=[
                        go.Surface(
                            x=CODE_TAP_OFFSETS,
                            y=(
                                measurement.doppler_offsets
                                if measurement.doppler_offsets is not None
                                else np.linspace(-50.0, 50.0, surface.shape[0], dtype=np.float32)
                            ),
                            z=surface,
                            cmin=z_min,
                            cmax=z_max,
                            cauto=False,
                            colorscale="Viridis",
                            colorbar={"title": "Absolute correlation"},
                        )
                    ],
                )
            )

        cn0 = [float(measurement.cn0) if np.isfinite(measurement.cn0) else None for _, _, measurement in channel_epochs]
        figure = make_subplots(
            rows=2,
            cols=1,
            specs=[[{"type": "scene"}], [{"type": "xy"}]],
            row_heights=[0.72, 0.28],
            vertical_spacing=0.08,
            subplot_titles=(f"GPS PRN {int(prn)} vector tracking", "C/N0 over time"),
        )
        figure.add_trace(frames[0].data[0], row=1, col=1)
        figure.add_trace(
            go.Scatter(
                x=[epoch.tow for _, epoch, _ in channel_epochs],
                y=cn0,
                mode="lines+markers",
                name="C/N0",
                hovertemplate="TOW: %{x:.3f} s<br>C/N0: %{y:.1f} dB-Hz<extra></extra>",
                connectgaps=False,
            ),
            row=2,
            col=1,
        )
        figure.frames = frames
        steps = [
            {
                "args": [[frame.name], {"mode": "immediate", "frame": {"duration": 0}}],
                "label": f"{channel_epoch.tow:.3f}",
                "method": "animate",
            }
            for frame, (_, channel_epoch, _) in zip(frames, channel_epochs)
        ]
        figure.update_layout(
            scene={
                "xaxis_title": "Code tap offset [input samples]",
                "yaxis_title": "Doppler offset [Hz]",
                "zaxis_title": "Absolute correlation",
                "zaxis": {"range": [z_min, z_max]},
            },
            sliders=[{"active": 0, "currentvalue": {"prefix": "TOW [s]: "}, "steps": steps}],
            updatemenus=[
                {
                    "type": "buttons",
                    "buttons": [
                        {
                            "args": [None, {"frame": {"duration": 150, "redraw": True}, "fromcurrent": True}],
                            "label": "Play",
                            "method": "animate",
                        },
                        {
                            "args": [[None], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                            "label": "Pause",
                            "method": "animate",
                        },
                    ],
                }
            ],
            xaxis={"title": "TOW [s]"},
            yaxis={"title": "C/N0 [dB-Hz]"},
            showlegend=False,
            margin={"l": 60, "r": 20, "b": 50, "t": 50},
        )
        filename = destination / f"prn_{int(prn):02d}_tracking.html"
        figure.write_html(filename, include_plotlyjs=True, full_html=True, config={"responsive": True})
        saved.append(filename)
    return saved
