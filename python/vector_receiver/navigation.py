from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


EARTH_ROTATION_RATE = 7.2921151467e-5
EARTH_GRAVITATIONAL_CONSTANT = 3.986004418e14
RELATIVISTIC_CONSTANT = -4.442807633e-10
SPEED_OF_LIGHT = 299_792_458.0


@dataclass
class Ephemeris:
    prn: int
    day_of_year: int
    a_f0: float
    a_f1: float
    a_f2: float
    IODE_sf2: float
    C_rs: float
    deltan: float
    M_0: float
    C_uc: float
    e: float
    C_us: float
    rootA: float
    t_oe: float
    C_ic: float
    Omega_0: float
    C_is: float
    i_0: float
    C_rc: float
    omega: float
    omegaDot: float
    iDot: float
    week_number: float
    health: float
    T_GD: float
    t_oc: float


def _rinex_float(value: str) -> float:
    return float(value.strip().replace("D", "E").replace("d", "e"))


def _field(line: str, index: int) -> float:
    return _rinex_float(line[3 + 19 * index : 22 + 19 * index])


def parse_rinex_navigation(
    filename: str | Path, prns: NDArray[np.int16] | list[int], tow: float
) -> tuple[list[Ephemeris], int, NDArray[np.float64], NDArray[np.float64]]:
    lines = Path(filename).read_text(encoding="ascii").splitlines()
    version = _rinex_float(lines[0][:9])
    if version >= 3:
        raise ValueError("Only RINEX 2 GPS navigation files are supported")

    alpha = np.empty(0)
    beta = np.empty(0)
    data_start = 0
    for index, line in enumerate(lines):
        if "ION ALPHA" in line:
            alpha = np.array(
                [_rinex_float(line[start : start + 12]) for start in (2, 14, 26, 38)]
            )
        elif "ION BETA" in line:
            beta = np.array(
                [_rinex_float(line[start : start + 12]) for start in (2, 14, 26, 38)]
            )
        elif "END OF HEADER" in line:
            data_start = index + 1
            break

    candidates: dict[int, list[Ephemeris]] = {int(prn): [] for prn in prns}
    line_index = data_start
    while line_index + 7 < len(lines):
        header = lines[line_index]
        if len(header) < 22 or not header[:2].strip().isdigit():
            line_index += 1
            continue

        satellite = int(header[:2])
        year, month, day = (int(header[start : start + 2]) for start in (3, 6, 9))
        year += 2000 if year < 80 else 1900
        day_of_year = (date(year, month, day) - date(year, 1, 1)).days + 1
        block = lines[line_index : line_index + 8]
        try:
            ephemeris = Ephemeris(
                prn=satellite,
                day_of_year=day_of_year,
                a_f0=_rinex_float(header[22:41]),
                a_f1=_rinex_float(header[41:60]),
                a_f2=_rinex_float(header[60:79]),
                IODE_sf2=_field(block[1], 0),
                C_rs=_field(block[1], 1),
                deltan=_field(block[1], 2),
                M_0=_field(block[1], 3),
                C_uc=_field(block[2], 0),
                e=_field(block[2], 1),
                C_us=_field(block[2], 2),
                rootA=_field(block[2], 3),
                t_oe=_field(block[3], 0),
                C_ic=_field(block[3], 1),
                Omega_0=_field(block[3], 2),
                C_is=_field(block[3], 3),
                i_0=_field(block[4], 0),
                C_rc=_field(block[4], 1),
                omega=_field(block[4], 2),
                omegaDot=_field(block[4], 3),
                iDot=_field(block[5], 0),
                week_number=_field(block[5], 2),
                health=_field(block[6], 1),
                T_GD=_field(block[6], 2),
                t_oc=_field(block[3], 0),
            )
        except (ValueError, IndexError):
            line_index += 1
            continue
        if satellite in candidates:
            candidates[satellite].append(ephemeris)
        line_index += 8

    selected: list[Ephemeris] = []
    for prn in np.asarray(prns, dtype=int):
        future = [entry for entry in candidates[int(prn)] if entry.t_oe > tow]
        if future:
            selected.append(min(future, key=lambda entry: entry.t_oe))
    day_of_year = selected[0].day_of_year if selected else 0
    return selected, day_of_year, alpha, beta


def satellite_position(
    tow: float, eph: Ephemeris
) -> tuple[NDArray[np.float64], float, NDArray[np.float64], float]:
    semimajor_axis = eph.rootA * eph.rootA
    time_since_epoch = tow - eph.t_oe
    mean_motion = np.sqrt(EARTH_GRAVITATIONAL_CONSTANT / semimajor_axis**3) + eph.deltan
    mean_anomaly = np.remainder(eph.M_0 + mean_motion * time_since_epoch, 2.0 * np.pi)

    eccentric_anomaly = mean_anomaly
    for _ in range(6):
        eccentric_anomaly = mean_anomaly + eph.e * np.sin(eccentric_anomaly)

    relativistic_delay = (
        RELATIVISTIC_CONSTANT * eph.e * eph.rootA * np.sin(eccentric_anomaly)
    )
    true_anomaly = np.arctan2(
        np.sqrt(1.0 - eph.e**2) * np.sin(eccentric_anomaly),
        np.cos(eccentric_anomaly) - eph.e,
    )
    argument = true_anomaly + eph.omega
    corrected_u = (
        argument
        + eph.C_uc * np.cos(2.0 * argument)
        + eph.C_us * np.sin(2.0 * argument)
    )
    radius = (
        semimajor_axis * (1.0 - eph.e * np.cos(eccentric_anomaly))
        + eph.C_rc * np.cos(2.0 * argument)
        + eph.C_rs * np.sin(2.0 * argument)
    )
    inclination = (
        eph.i_0
        + eph.iDot * time_since_epoch
        + eph.C_ic * np.cos(2.0 * argument)
        + eph.C_is * np.sin(2.0 * argument)
    )
    node = (
        eph.Omega_0
        + (eph.omegaDot - EARTH_ROTATION_RATE) * time_since_epoch
        - EARTH_ROTATION_RATE * eph.t_oe
    )

    cos_u, sin_u = np.cos(corrected_u), np.sin(corrected_u)
    cos_node, sin_node = np.cos(node), np.sin(node)
    cos_i, sin_i = np.cos(inclination), np.sin(inclination)
    position = np.array(
        [
            radius * (cos_u * cos_node - sin_u * cos_i * sin_node),
            radius * (cos_u * sin_node + sin_u * cos_i * cos_node),
            radius * sin_u * sin_i,
        ]
    )

    eccentric_rate = mean_motion / (1.0 - eph.e * np.cos(eccentric_anomaly))
    true_anomaly_rate = (
        np.sqrt(1.0 - eph.e**2)
        * eccentric_rate
        / (1.0 - eph.e * np.cos(eccentric_anomaly))
    )
    argument_rate = true_anomaly_rate
    u_rate = argument_rate * (
        1.0
        + 2.0
        * (eph.C_us * np.cos(2.0 * argument) - eph.C_uc * np.sin(2.0 * argument))
    )
    radius_rate = (
        semimajor_axis * eph.e * np.sin(eccentric_anomaly) * eccentric_rate
        + 2.0
        * argument_rate
        * (eph.C_rs * np.cos(2.0 * argument) - eph.C_rc * np.sin(2.0 * argument))
    )
    inclination_rate = eph.iDot + 2.0 * argument_rate * (
        eph.C_is * np.cos(2.0 * argument) - eph.C_ic * np.sin(2.0 * argument)
    )
    node_rate = eph.omegaDot - EARTH_ROTATION_RATE
    orbital_x_rate = radius_rate * cos_u - radius * sin_u * u_rate
    orbital_y_rate = radius_rate * sin_u + radius * cos_u * u_rate
    velocity = np.array(
        [
            orbital_x_rate * cos_node
            - orbital_y_rate * cos_i * sin_node
            + radius * sin_u * sin_i * sin_node * inclination_rate
            - position[1] * node_rate,
            orbital_x_rate * sin_node
            + orbital_y_rate * cos_i * cos_node
            - radius * sin_u * sin_i * cos_node * inclination_rate
            + position[0] * node_rate,
            orbital_y_rate * sin_i
            + radius * sin_u * cos_i * inclination_rate,
        ]
    )

    clock_time = tow - eph.t_oc
    clock_bias = (
        eph.a_f0
        + eph.a_f1 * clock_time
        + eph.a_f2 * clock_time**2
        - eph.T_GD
        + relativistic_delay
    )
    clock_drift = eph.a_f1 + eph.a_f2 * clock_time
    return position, clock_bias, velocity, clock_drift


def earth_rotation_compensation(
    position: NDArray[np.float64], travel_time: float
) -> NDArray[np.float64]:
    angle = EARTH_ROTATION_RATE * travel_time
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    return rotation @ position


def ecef_to_geodetic(position: NDArray[np.float64]) -> tuple[float, float, float]:
    semimajor_axis = 6_378_137.0
    eccentricity_squared = 0.006694379990141316
    flattening = 1.0 / 298.257223563
    semiminor_axis = semimajor_axis * (1.0 - flattening)
    x, y, z = position
    radial = np.hypot(x, y)
    second_eccentricity_squared = eccentricity_squared / (1.0 - eccentricity_squared)
    theta = np.arctan2(semimajor_axis * z, semiminor_axis * radial)
    longitude = np.arctan2(y, x)
    latitude = np.arctan2(
        z + second_eccentricity_squared * semiminor_axis * np.sin(theta) ** 3,
        radial
        - eccentricity_squared * semimajor_axis * np.cos(theta) ** 3,
    )
    prime_vertical_radius = semimajor_axis / np.sqrt(
        1.0 - eccentricity_squared * np.sin(latitude) ** 2
    )
    altitude = radial / np.cos(latitude) - prime_vertical_radius
    return float(latitude), float(longitude), float(altitude)


def azimuth_elevation(
    receiver: NDArray[np.float64], line_of_sight: NDArray[np.float64]
) -> tuple[float, float]:
    latitude, longitude, _ = ecef_to_geodetic(receiver)
    sin_lat, cos_lat = np.sin(latitude), np.cos(latitude)
    sin_lon, cos_lon = np.sin(longitude), np.cos(longitude)
    ecef_to_enu = np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ]
    )
    east, north, up = ecef_to_enu @ line_of_sight
    return float(np.mod(np.arctan2(east, north), 2.0 * np.pi)), float(
        np.arctan2(up, np.hypot(east, north))
    )


def ionospheric_delay(
    tow: float,
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    azimuth: float,
    elevation: float,
    latitude: float,
    longitude: float,
) -> float:
    if alpha.size < 4 or beta.size < 4:
        return 0.0
    earth_center_angle = 0.0137 / (elevation / np.pi + 0.11) - 0.022
    ionosphere_latitude = np.clip(
        latitude / np.pi + earth_center_angle * np.cos(azimuth), -0.416, 0.416
    )
    ionosphere_longitude = (
        longitude / np.pi
        + earth_center_angle
        * np.sin(azimuth)
        / np.cos(ionosphere_latitude * np.pi)
    )
    geomagnetic_latitude = ionosphere_latitude + 0.064 * np.cos(
        (ionosphere_longitude - 1.617) * np.pi
    )
    local_time = np.mod(43_200.0 * ionosphere_longitude + tow, 86_400.0)
    period = max(
        72_000.0,
        np.polynomial.polynomial.polyval(geomagnetic_latitude, beta),
    )
    phase = 2.0 * np.pi * (local_time - 50_400.0) / period
    amplitude = max(
        0.0, np.polynomial.polynomial.polyval(geomagnetic_latitude, alpha)
    )
    obliquity = 1.0 + 16.0 * (0.53 - elevation / np.pi) ** 3
    delay_seconds = 5.0e-9
    if abs(phase) < 1.57:
        delay_seconds += amplitude * (
            1.0 - phase**2 / 2.0 + phase**4 / 24.0
        )
    return float(obliquity * SPEED_OF_LIGHT * delay_seconds)


def mops_mapping_function(elevation: float) -> float:
    mapping = 1.001 / np.sqrt(0.002001 + np.sin(elevation) ** 2)
    if elevation < np.deg2rad(4.0):
        mapping *= 1.0 + 0.015 * max(0.0, np.deg2rad(4.0) - elevation) ** 2
    return float(mapping)


def mops_zenith_delay(
    latitude: float, altitude: float, day_of_year: int
) -> tuple[float, float]:
    latitude_grid = np.array([15.0, 30.0, 45.0, 60.0, 75.0])
    nominal = np.array(
        [
            [1013.25, 1017.25, 1015.75, 1011.75, 1013.00],
            [299.65, 294.15, 283.15, 272.15, 263.65],
            [26.31, 21.79, 11.66, 6.78, 4.11],
            [6.30e-3, 6.05e-3, 5.58e-3, 5.39e-3, 4.53e-3],
            [2.77, 3.15, 2.57, 1.81, 1.55],
        ]
    )
    seasonal = np.array(
        [
            [0.00, -3.75, -2.25, -1.75, -0.50],
            [0.00, 7.00, 11.00, 15.00, 14.50],
            [0.00, 8.85, 7.24, 5.36, 3.39],
            [0.00, 0.25e-3, 0.32e-3, 0.81e-3, 0.62e-3],
            [0.00, 0.33, 0.46, 0.74, 0.30],
        ]
    )
    latitude_degrees = np.degrees(abs(latitude))
    day_minimum = 28.0 if latitude >= 0.0 else 211.0
    common = np.cos(2.0 * np.pi * (day_of_year - day_minimum) / 365.25)
    if latitude_degrees <= 15.0:
        parameters = nominal[:, 0] - seasonal[:, 0] * common
    elif latitude_degrees >= 75.0:
        parameters = nominal[:, 4] - seasonal[:, 4] * common
    else:
        upper = int(np.searchsorted(latitude_grid, latitude_degrees))
        lower = upper - 1
        fraction = (latitude_degrees - latitude_grid[lower]) / (
            latitude_grid[upper] - latitude_grid[lower]
        )
        interpolated_nominal = nominal[:, lower] + fraction * (
            nominal[:, upper] - nominal[:, lower]
        )
        interpolated_seasonal = seasonal[:, lower] + fraction * (
            seasonal[:, upper] - seasonal[:, lower]
        )
        parameters = interpolated_nominal - interpolated_seasonal * common

    pressure, temperature, water_pressure, lapse, lambda_value = parameters
    gas_constant, gravity_altitude, gravity = 287.054, 9.784, 9.80665
    wet = (
        1.0e-6
        * 382_000.0
        * gas_constant
        * water_pressure
        / (
            (
                gravity_altitude * (lambda_value + 1.0)
                - lapse * gas_constant
            )
            * temperature
        )
    )
    dry = 1.0e-6 * 77.604 * gas_constant * pressure / gravity_altitude
    factor = 1.0 - lapse * altitude / temperature
    return (
        float(
            factor
            ** (-1.0 + (lambda_value + 1.0) * gravity / (gas_constant * lapse))
            * wet
        ),
        float(factor ** (gravity / (gas_constant * lapse)) * dry),
    )


def coarse_pvt(
    tow: float,
    initial_position: NDArray[np.float64],
    ephemerides: list[Ephemeris],
    code_phase: NDArray[np.float64],
    ambiguity: NDArray[np.float64],
    doppler: NDArray[np.float64],
    cn0: NDArray[np.float64],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    day_of_year: int,
) -> tuple[float, NDArray[np.float64], float, NDArray[np.float64], float]:
    if len(ephemerides) < 4:
        raise ValueError(
            f"At least four ephemerides are required, got {len(ephemerides)}"
        )

    satellite_count = len(ephemerides)
    position = np.asarray(initial_position, dtype=np.float64).reshape(3).copy()
    clock_bias = 0.0
    pseudorange_measurements = (ambiguity - code_phase) * SPEED_OF_LIGHT
    ambiguity_distance = ambiguity * SPEED_OF_LIGHT
    pseudorange_variance = np.power(10.0, -cn0 / 10.0)
    pseudorange_estimates = np.empty(satellite_count)
    geometric_estimates = np.empty(satellite_count)
    millisecond_ambiguities = np.full(satellite_count, np.nan)
    satellite_velocities = np.empty((satellite_count, 3))
    satellite_clock_drifts = np.empty(satellite_count)
    geometry = np.ones((satellite_count, 5))

    for index, eph in enumerate(ephemerides):
        satellite_position_ecef, satellite_clock_bias, _, _ = satellite_position(
            tow - 0.065, eph
        )
        pseudorange_estimates[index] = (
            np.linalg.norm(position - satellite_position_ecef)
            - SPEED_OF_LIGHT * satellite_clock_bias
        )
    millisecond_ambiguities[0] = np.round(
        (pseudorange_estimates[0] - pseudorange_measurements[0])
        / ambiguity_distance[0]
    )

    weights = None
    latitude = longitude = altitude = 0.0
    for iteration in range(2, 6):
        atmosphere = iteration >= 3
        if atmosphere:
            latitude, longitude, altitude = ecef_to_geodetic(position)
        for index, eph in enumerate(ephemerides):
            (
                satellite,
                satellite_clock_bias,
                satellite_velocity,
                satellite_clock_drift,
            ) = satellite_position(
                tow - pseudorange_estimates[index] / SPEED_OF_LIGHT,
                eph,
            )
            satellite = earth_rotation_compensation(
                satellite, np.linalg.norm(position - satellite) / SPEED_OF_LIGHT
            )
            line_of_sight = position - satellite
            unit_los = line_of_sight / np.linalg.norm(line_of_sight)
            geometry[index, :3] = unit_los
            geometry[index, 4] = -unit_los @ satellite_velocity
            geometric_estimates[index] = (
                np.linalg.norm(line_of_sight) - SPEED_OF_LIGHT * satellite_clock_bias
            )

            atmospheric_correction = 0.0
            if atmosphere:
                azimuth, elevation = azimuth_elevation(position, -line_of_sight)
                pseudorange_variance[index] = (
                    10.0 ** (-cn0[index] / 10.0) / np.sin(elevation) ** 2
                )
                atmospheric_correction += ionospheric_delay(
                    tow, alpha, beta, azimuth, elevation, latitude, longitude
                )
                wet, dry = mops_zenith_delay(latitude, altitude, day_of_year)
                atmospheric_correction += mops_mapping_function(elevation) * (
                    wet + dry
                )
            pseudorange_estimates[index] = (
                np.linalg.norm(line_of_sight)
                + clock_bias
                - SPEED_OF_LIGHT * satellite_clock_bias
                + atmospheric_correction
            )
            if index > 0:
                millisecond_ambiguities[index] = np.round(
                    (
                        pseudorange_measurements[0]
                        - pseudorange_measurements[index]
                        + millisecond_ambiguities[0] * ambiguity_distance[0]
                        + geometric_estimates[index]
                        - geometric_estimates[0]
                    )
                    / ambiguity_distance[index]
                )
            satellite_velocities[index] = satellite_velocity
            satellite_clock_drifts[index] = satellite_clock_drift

        weights = 1.0 / pseudorange_variance
        weighted_geometry = geometry * np.sqrt(weights)[:, None]
        weighted_residual = (
            pseudorange_measurements
            + millisecond_ambiguities * ambiguity_distance
            - pseudorange_estimates
        ) * np.sqrt(weights)
        update = np.linalg.lstsq(weighted_geometry, weighted_residual, rcond=None)[0]
        if not np.all(np.isfinite(update)):
            break
        position += update[:3]
        clock_bias += update[3]
        tow += update[4]

    if weights is None:
        raise RuntimeError("PVT iteration did not produce a solution")
    carrier_frequency = 1.57542e9
    range_rate_measurements = (
        -(SPEED_OF_LIGHT / carrier_frequency) * doppler
        + np.sum(satellite_velocities * geometry[:, :3], axis=1)
        + SPEED_OF_LIGHT * satellite_clock_drifts
    )
    velocity_geometry = geometry[:, :4] * np.sqrt(weights)[:, None]
    velocity_update = np.linalg.lstsq(
        velocity_geometry, range_rate_measurements * np.sqrt(weights), rcond=None
    )[0]
    return tow, position, clock_bias, velocity_update[:3], velocity_update[3]
