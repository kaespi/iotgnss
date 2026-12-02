"""Compatibility imports for :mod:`vector_receiver.navigation`."""

from vector_receiver.navigation import (
    EARTH_GRAVITATIONAL_CONSTANT,
    EARTH_ROTATION_RATE,
    RELATIVISTIC_CONSTANT,
    SPEED_OF_LIGHT,
    Ephemeris,
    azimuth_elevation as _azimuth_elevation,
    coarse_pvt,
    earth_rotation_compensation,
    ecef_to_geodetic,
    ionospheric_delay,
    mops_mapping_function as _mops_mapping_function,
    mops_zenith_delay as _mops_zenith_delay,
    parse_rinex_navigation,
    satellite_position,
)

__all__ = [
    "EARTH_GRAVITATIONAL_CONSTANT",
    "EARTH_ROTATION_RATE",
    "RELATIVISTIC_CONSTANT",
    "SPEED_OF_LIGHT",
    "Ephemeris",
    "_azimuth_elevation",
    "_mops_mapping_function",
    "_mops_zenith_delay",
    "coarse_pvt",
    "earth_rotation_compensation",
    "ecef_to_geodetic",
    "ionospheric_delay",
    "parse_rinex_navigation",
    "satellite_position",
]
