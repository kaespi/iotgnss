import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .constants import signal_tow_bit_index

_BIT_FILE_PATTERN = re.compile(r"prn_(\d{2})_navigation_bits\.txt")
_GPS_TOW_PERIOD = 604800.0


@dataclass(frozen=True)
class NavigationBitChannel:
    bits_by_signal_tow: dict[int, tuple[int | None, ...]]

    @property
    def bit_period(self) -> float:
        rows = iter(self.bits_by_signal_tow.values())
        first_row = next(rows)
        return 1.0 / len(first_row)


def load_navigation_bits(directory: str | Path) -> dict[int, NavigationBitChannel]:
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"navigation bits directory does not exist: {root}")

    channels: dict[int, NavigationBitChannel] = {}
    for path in sorted(root.glob("prn_*_navigation_bits.txt")):
        match = _BIT_FILE_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        prn = int(match.group(1))
        if not 1 <= prn <= 32:
            raise ValueError(f"invalid PRN in navigation bit filename: {path.name}")
        seconds: dict[int, tuple[int | None, ...]] = {}
        for line_number, line in enumerate(path.read_text(encoding="ascii").splitlines(), start=1):
            if not line:
                continue
            fields = line.split(" ")
            if len(fields) != 2 or not fields[1] or any(bit not in "01X" for bit in fields[1]):
                raise ValueError(f"malformed navigation bit record in {path.name} at line {line_number}")
            try:
                signal_tow_second = int(fields[0])
            except ValueError as error:
                raise ValueError(
                    f"malformed signal TOW in navigation bit file {path.name} at line {line_number}"
                ) from error
            if not 0 <= signal_tow_second < _GPS_TOW_PERIOD:
                raise ValueError(f"signal TOW outside one GPS week in {path.name} at line {line_number}")
            if signal_tow_second in seconds:
                raise ValueError(f"duplicate signal TOW second {signal_tow_second} in navigation bit file {path.name}")
            seconds[signal_tow_second] = tuple(None if bit == "X" else int(bit) for bit in fields[1])
        row_lengths = {len(row) for row in seconds.values()}
        if not seconds:
            continue
        if len(row_lengths) != 1:
            raise ValueError(f"inconsistent signal-bit row lengths in navigation bit file {path.name}")
        channels[prn] = NavigationBitChannel(seconds)
    if not channels:
        raise ValueError(f"no navigation bit files found in {root}")
    return channels


def navigation_bits_for_signal_tow(
    channel: NavigationBitChannel | None, first_signal_tow: float, signal_duration: float
) -> NDArray[np.int8] | None:
    if channel is None:
        return None
    if not np.isfinite(first_signal_tow):
        raise ValueError("first signal TOW must be finite")
    if not np.isfinite(signal_duration) or signal_duration < channel.bit_period:
        raise ValueError("signal duration must be at least one navigation-bit period")

    bit_count = int(round(signal_duration / channel.bit_period))
    bits: list[int] = []
    for temporary_bit_offset in range(bit_count):
        signal_tow = first_signal_tow + temporary_bit_offset * channel.bit_period
        wrapped_signal_tow = np.mod(signal_tow, _GPS_TOW_PERIOD)
        signal_tow_second = int(np.floor(wrapped_signal_tow))
        row = channel.bits_by_signal_tow.get(signal_tow_second)
        if row is None:
            return None
        temporary_bit_index = signal_tow_bit_index(signal_tow, channel.bit_period)
        temporary_bit_index %= len(row)
        bit = row[temporary_bit_index]
        if bit is None:
            return None
        bits.append(bit)
    return np.asarray(bits, dtype=np.int8)
