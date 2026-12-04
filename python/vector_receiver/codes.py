from functools import lru_cache
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

G2_SHIFTS = np.array(
    [
        5,
        6,
        7,
        8,
        17,
        18,
        139,
        140,
        141,
        251,
        252,
        254,
        255,
        256,
        257,
        258,
        469,
        470,
        471,
        472,
        473,
        474,
        509,
        512,
        513,
        514,
        515,
        516,
        859,
        860,
        861,
        862,
    ],
    dtype=np.int16,
)


def _lfsr_sequence(polynomial: Sequence[int]) -> NDArray[np.int8]:
    register = -np.ones(10, dtype=np.int8)
    output = np.empty(1023, dtype=np.int8)
    for index in range(1023):
        output[index] = register[9]
        feedback = np.prod(register[list(polynomial)], dtype=np.int8)
        register[1:] = register[:9]
        register[0] = feedback
    return output


@lru_cache(maxsize=1)
def _base_sequences() -> tuple[NDArray[np.int8], NDArray[np.int8]]:
    return _lfsr_sequence((2, 9)), _lfsr_sequence((1, 2, 5, 7, 8, 9))


def gps_l1_ca(prn: int | Sequence[int] | None = None) -> NDArray[np.int8]:
    """Generate GPS L1 C/A codes with the MATLAB receiver's +/-1 convention."""
    prns = np.arange(1, 33) if prn is None else np.atleast_1d(prn).astype(int)
    if np.any((prns < 1) | (prns > 32)):
        raise ValueError("GPS L1 C/A PRNs must be between 1 and 32")

    g1, g2 = _base_sequences()
    codes = np.empty((prns.size, 1023), dtype=np.int8)
    for row, satellite in enumerate(prns):
        shifted = np.roll(g2, G2_SHIFTS[satellite - 1])
        codes[row] = -g1 * shifted
    return codes
