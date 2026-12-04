from pathlib import Path

from .models import BitChannelResult, BitReceiverResult
from .navigation import initial_tow_bit_offset, resolved_bits


def _format_channel_bits(channel: BitChannelResult) -> str:
    observations = channel.observations
    if not observations:
        return ""
    values = resolved_bits(channel)
    tow_offset = initial_tow_bit_offset(channel)
    first_index = observations[0].bit_index + tow_offset
    last_index = observations[-1].bit_index + tow_offset
    first_second = first_index // 50
    last_second = last_index // 50
    lines: list[str] = []
    for second in range(first_second, last_second + 1):
        bits = "".join(
            str(values[second * 50 + offset])
            if second * 50 + offset in values
            else "X"
            for offset in range(50)
        )
        lines.append(f"{second % 604800} {bits}")
    return "\n".join(lines) + "\n"


def save_navigation_bits(
    result: BitReceiverResult,
    output_directory: str | Path,
) -> list[Path]:
    """Write one GPS-bit text file per independently tracked satellite."""
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for channel in result.channels:
        filename = destination / f"prn_{channel.prn:02d}_navigation_bits.txt"
        filename.write_text(_format_channel_bits(channel), encoding="ascii")
        saved.append(filename)
    return saved


def resolved_bit_count(channel: BitChannelResult) -> int:
    return len(resolved_bits(channel))
