import csv
import json
from pathlib import Path

import numpy as np

from .models import TrackingResult
from .navigation import SPEED_OF_LIGHT, ecef_to_geodetic


def save_tracking_solutions(
    tracking: TrackingResult,
    filename: str | Path,
) -> Path:
    """Write tracking navigation epochs and receiver clock state as CSV."""
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample_time_s",
                "tow_s",
                "ecef_x_m",
                "ecef_y_m",
                "ecef_z_m",
                "velocity_x_m_s",
                "velocity_y_m_s",
                "velocity_z_m_s",
                "clock_offset_s",
                "clock_drift",
                "valid_prns",
            ]
        )
        for epoch in tracking.epochs:
            writer.writerow(
                [
                    epoch.sample_time,
                    epoch.tow,
                    *epoch.position,
                    *epoch.velocity,
                    epoch.clock_bias / SPEED_OF_LIGHT,
                    epoch.clock_drift / SPEED_OF_LIGHT,
                    " ".join(
                        str(measurement.prn)
                        for measurement in epoch.measurements
                        if measurement.valid
                    ),
                ]
            )
    return destination


def save_tracking_geojson(
    tracking: TrackingResult,
    filename: str | Path,
) -> Path:
    """Write a WGS84 GeoJSON feature collection for the tracked trajectory."""
    if not tracking.epochs:
        raise ValueError("No tracking epochs are available")

    features: list[dict] = []
    coordinates: list[list[float]] = []
    for epoch_index, epoch in enumerate(tracking.epochs):
        latitude, longitude, altitude = ecef_to_geodetic(epoch.position)
        coordinate = [
            float(np.degrees(longitude)),
            float(np.degrees(latitude)),
            float(altitude),
        ]
        coordinates.append(coordinate)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "epoch": epoch_index,
                    "sample_time_s": float(epoch.sample_time),
                    "tow_s": float(epoch.tow),
                    "ecef_position_m": [float(value) for value in epoch.position],
                    "ecef_velocity_m_s": [float(value) for value in epoch.velocity],
                    "speed_m_s": float(np.linalg.norm(epoch.velocity)),
                    "clock_offset_s": float(epoch.clock_bias / SPEED_OF_LIGHT),
                    "clock_drift": float(epoch.clock_drift / SPEED_OF_LIGHT),
                    "valid_prns": [
                        int(measurement.prn)
                        for measurement in epoch.measurements
                        if measurement.valid
                    ],
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": coordinate,
                },
            }
        )

    if len(coordinates) >= 2:
        features.insert(
            0,
            {
                "type": "Feature",
                "properties": {
                    "name": "GNSS trajectory",
                    "coordinate_reference_system": "WGS84",
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": coordinates,
                },
            },
        )
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {"type": "FeatureCollection", "features": features},
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination
