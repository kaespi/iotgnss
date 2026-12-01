from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from .acquisition import Acquisition


def save_acquisition_plots(
    acquisition: Acquisition,
    output_directory: str | Path,
    code_window_chips: int = 24,
    frequency_stride: int = 1,
) -> list[Path]:
    """Save an interactive 3-D acquisition surface for every searched PRN."""
    if acquisition.doppler_bins is None or acquisition.correlation is None:
        raise ValueError(
            "Acquisition correlation data is unavailable; "
            "run acquisition with retain_correlations=True"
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
        doppler_row, peak_index = np.unravel_index(
            np.argmax(satellite_correlation), satellite_correlation.shape
        )
        phase_indices = np.mod(peak_index + offsets, code_length)
        code_phase = np.mod(
            code_length / chip_rate - (peak_index + offsets + 1) / chip_rate,
            code_length / chip_rate,
        )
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
            title = (
                f"GPS PRN {prn} acquisition - not detected "
                f"(peak {peak_doppler:.0f} Hz)"
            )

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
        figure.write_html(
            filename,
            include_plotlyjs=True,
            full_html=True,
            config={"responsive": True},
        )
        saved.append(filename)
    return saved
