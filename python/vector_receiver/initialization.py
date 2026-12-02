from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .acquisition import acquire
from .models import SnapshotSolution
from .navigation import (
    Ephemeris,
    SPEED_OF_LIGHT,
    coarse_pvt,
    earth_rotation_compensation,
    parse_rinex_navigation,
    satellite_position,
)


def _consistent_measurement_score(
    tow: float,
    position: NDArray[np.float64],
    clock_bias: float,
    ephemerides: list[Ephemeris],
    code_phase: NDArray[np.float32 | np.float64],
    ambiguity: NDArray[np.float32 | np.float64],
) -> float:
    residuals = np.empty(len(ephemerides))
    for index, ephemeris in enumerate(ephemerides):
        satellite, satellite_clock, _, _ = satellite_position(tow, ephemeris)
        satellite = earth_rotation_compensation(
            satellite, np.linalg.norm(position - satellite) / SPEED_OF_LIGHT
        )
        predicted = (
            np.linalg.norm(position - satellite)
            + clock_bias
            - SPEED_OF_LIGHT * satellite_clock
        )
        measured = (ambiguity[index] - code_phase[index]) * SPEED_OF_LIGHT
        ambiguity_distance = ambiguity[index] * SPEED_OF_LIGHT
        residuals[index] = (
            np.mod(measured - predicted + ambiguity_distance / 2.0, ambiguity_distance)
            - ambiguity_distance / 2.0
        )
    return float(np.median(np.abs(residuals)))


def _robust_coarse_pvt(
    tow: float,
    initial_position: NDArray[np.float64],
    ephemerides: list[Ephemeris],
    code_phase: NDArray[np.float32 | np.float64],
    ambiguity: NDArray[np.float32 | np.float64],
    doppler: NDArray[np.float32 | np.float64],
    cn0: NDArray[np.float32 | np.float64],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    day_of_year: int,
) -> tuple[float, NDArray[np.float64], float, NDArray[np.float64], float]:
    code_phase64 = np.asarray(code_phase, dtype=np.float64)
    ambiguity64 = np.asarray(ambiguity, dtype=np.float64)
    doppler64 = np.asarray(doppler, dtype=np.float64)
    cn064 = np.asarray(cn0, dtype=np.float64)
    keep = np.ones(len(ephemerides), dtype=bool)
    while True:
        current_ephemerides = [
            eph for eph, included in zip(ephemerides, keep) if included
        ]
        current_code = code_phase64[keep]
        current_ambiguity = ambiguity64[keep]
        current_doppler = doppler64[keep]
        current_cn0 = cn064[keep]
        result = coarse_pvt(
            tow,
            initial_position,
            current_ephemerides,
            current_code,
            current_ambiguity,
            current_doppler,
            current_cn0,
            alpha,
            beta,
            day_of_year,
        )
        if np.count_nonzero(keep) <= 5:
            return result
        score = _consistent_measurement_score(
            result[0],
            result[1],
            result[2],
            current_ephemerides,
            current_code,
            current_ambiguity,
        )

        best_index = -1
        best_score = score
        included_indices = np.flatnonzero(keep)
        for local_index, global_index in enumerate(included_indices):
            trial_keep = np.ones(included_indices.size, dtype=bool)
            trial_keep[local_index] = False
            trial_ephemerides = [
                eph
                for eph, included in zip(current_ephemerides, trial_keep)
                if included
            ]
            trial_result = coarse_pvt(
                tow,
                initial_position,
                trial_ephemerides,
                current_code[trial_keep],
                current_ambiguity[trial_keep],
                current_doppler[trial_keep],
                current_cn0[trial_keep],
                alpha,
                beta,
                day_of_year,
            )
            trial_score = _consistent_measurement_score(
                trial_result[0],
                trial_result[1],
                trial_result[2],
                trial_ephemerides,
                current_code[trial_keep],
                current_ambiguity[trial_keep],
            )
            if trial_score < best_score:
                best_index = int(global_index)
                best_score = trial_score

        if best_index < 0 or best_score >= score / 2.0:
            return result
        keep[best_index] = False


def initialize_snapshot(
    samples: NDArray[np.float32 | np.float64],
    sample_rate: float,
    intermediate_frequency: float,
    tow: float,
    initial_position: NDArray[np.float64],
    rinex_navigation: str | Path,
    retain_correlations: bool = False,
) -> SnapshotSolution:
    """Acquire satellites and produce the state used to seed vector tracking."""
    acquisition = acquire(
        samples,
        sample_rate,
        intermediate_frequency,
        retain_correlations=retain_correlations,
    )
    if len(acquisition) < 4:
        raise RuntimeError(
            f"Not enough satellites acquired ({len(acquisition)} < 4)"
        )

    all_ephemerides, day_of_year, alpha, beta = parse_rinex_navigation(
        rinex_navigation, acquisition.prn, tow
    )
    if len(all_ephemerides) < 4:
        raise RuntimeError(f"Not enough ephemerides ({len(all_ephemerides)} < 4)")

    selected_prns = np.array([entry.prn for entry in all_ephemerides], dtype=np.int16)
    positions = np.searchsorted(acquisition.prn, selected_prns)
    result_tow, position, clock_bias, velocity, clock_drift = _robust_coarse_pvt(
        tow,
        initial_position,
        all_ephemerides,
        acquisition.code_phase[positions],
        acquisition.ambiguity[positions],
        acquisition.doppler[positions],
        acquisition.cn0[positions],
        alpha,
        beta,
        day_of_year,
    )
    return SnapshotSolution(
        tow=result_tow,
        position=position,
        velocity=velocity,
        clock_bias=clock_bias,
        clock_drift=clock_drift,
        acquisition=acquisition,
        ephemerides=all_ephemerides,
        alpha=alpha,
        beta=beta,
        day_of_year=day_of_year,
    )
