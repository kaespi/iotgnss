from pathlib import Path

import numpy as np
from numpy.typing import NDArray


_BIT2_VALUES = np.array([0.0, 1.0, -2.0, -1.0], dtype=np.float32)


def load_samples_sxnsr(
    filename: str | Path,
    sample_rate: float,
    duration: float | None = None,
    offset: float = 0.0,
) -> NDArray[np.float32]:
    """Load real-valued, two-bit packed samples from an IfEN SX-NSR stream."""
    path = Path(filename)
    if not np.isfinite(offset) or offset < 0:
        raise ValueError("offset must be a finite, non-negative value")

    sample_offset = int(sample_rate * offset)
    byte_offset, offset_in_byte = divmod(sample_offset, 4)
    samples_requested = (
        int(np.ceil(sample_rate * duration)) if duration is not None else None
    )
    bytes_requested = (
        int(np.ceil((offset_in_byte + samples_requested) / 4))
        if samples_requested is not None
        else -1
    )
    packed = np.fromfile(
        path,
        dtype=np.uint8,
        count=bytes_requested,
        offset=byte_offset,
    )
    if packed.size == 0:
        return np.empty(0, dtype=np.float32)

    shifts = np.arange(4, dtype=np.uint8) * np.uint8(2)
    sample_indices = ((packed[:, None] >> shifts[None, :]) & np.uint8(3)).reshape(-1)
    samples = _BIT2_VALUES[sample_indices][offset_in_byte:]
    return samples if samples_requested is None else samples[:samples_requested]
