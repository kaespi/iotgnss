from pathlib import Path

from .models import BitChannelResult, BitReceiverResult
from vector_receiver.constants import TRACKING_CORRELATION_DURATION, signal_tow_bit_index

from .navigation import initial_signal_tow_correction, resolved_bits


def _format_channel_bits(channel: BitChannelResult) -> str:
    observations = channel.observations
    if not observations:
        return ""
    values = resolved_bits(channel)
    signal_tow_correction = initial_signal_tow_correction(channel)
    first_signal_tow = observations[0].tow + signal_tow_correction
    last_signal_tow = observations[-1].tow + signal_tow_correction
    first_second = int(first_signal_tow // 1.0)
    last_second = int(last_signal_tow // 1.0)
    lines: list[str] = []
    for second in range(first_second, last_second + 1):
        symbols: list[str] = []
        for temporary_bit_offset in range(round(1.0 / TRACKING_CORRELATION_DURATION)):
            signal_tow = second + temporary_bit_offset * TRACKING_CORRELATION_DURATION
            temporary_bit_index = signal_tow_bit_index(signal_tow, TRACKING_CORRELATION_DURATION)
            symbols.append(str(values[temporary_bit_index]) if temporary_bit_index in values else "X")
        bits = "".join(symbols)
        lines.append(f"{second % 604800} {bits}")
    return "\n".join(lines) + "\n"


def save_navigation_bits(result: BitReceiverResult, output_directory: str | Path) -> list[Path]:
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
