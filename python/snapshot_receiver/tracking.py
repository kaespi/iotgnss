"""Compatibility imports for the modular vector tracking implementation."""

from vector_receiver.constants import (
    CODE_TAP_OFFSETS,
    DOPPLER_OFFSETS,
    GPS_CA_CHIP_RATE,
    GPS_CA_CODE_LENGTH,
    GPS_CA_CODE_PERIOD,
    GPS_L1_FREQUENCY,
    MAXIMUM_TRACKING_TAP,
    NOISE_TAP_OFFSETS,
    TRACKING_CORRELATION_DURATION,
)
from vector_receiver.correlation import (
    _code_samples,
    _interpolate_peak,
    correlate_tracking_window,
)
from vector_receiver.kalman import (
    EkfState,
    propagate_ekf as _propagate_ekf,
    update_ekf as _update_ekf,
)
from vector_receiver.models import (
    SatellitePrediction,
    SnapshotSolution,
    TrackingEpoch,
    TrackingMeasurement,
    TrackingResult,
)
from vector_receiver.output import save_tracking_geojson, save_tracking_solutions
from vector_receiver.prediction import (
    TrackingWindow,
    _atmospheric_delay,
    bit_aligned_tracking_window as _bit_aligned_tracking_window,
    predict_satellite as _predict_satellite,
    project_measurement_to_sample_time as _project_measurement_to_sample_time,
)
from vector_receiver.tracking import _sample_count, track_vector as track_receiver

InitialReceiverSolution = SnapshotSolution
_EkfState = EkfState
_TrackingWindow = TrackingWindow

__all__ = [
    "CODE_TAP_OFFSETS",
    "DOPPLER_OFFSETS",
    "GPS_CA_CHIP_RATE",
    "GPS_CA_CODE_LENGTH",
    "GPS_CA_CODE_PERIOD",
    "GPS_L1_FREQUENCY",
    "MAXIMUM_TRACKING_TAP",
    "SatellitePrediction",
    "TrackingEpoch",
    "TrackingMeasurement",
    "TrackingResult",
    "NOISE_TAP_OFFSETS",
    "TRACKING_CORRELATION_DURATION",
    "_EkfState",
    "_TrackingWindow",
    "_atmospheric_delay",
    "_bit_aligned_tracking_window",
    "_code_samples",
    "_interpolate_peak",
    "_predict_satellite",
    "_project_measurement_to_sample_time",
    "_propagate_ekf",
    "_sample_count",
    "_update_ekf",
    "correlate_tracking_window",
    "save_tracking_geojson",
    "save_tracking_solutions",
    "track_receiver",
]
