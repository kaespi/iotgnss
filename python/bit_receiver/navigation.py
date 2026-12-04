from collections.abc import Iterable

from .models import (
    BitChannelResult,
    NavigationBitObservation,
    ParityCheck,
)


GPS_PREAMBLE = (1, 0, 0, 0, 1, 0, 1, 1)
GPS_WORD_BITS = 30
GPS_SUBFRAME_BITS = 300

_PARITY_MASKS = (
    (1, 2, 3, 5, 6, 10, 11, 12, 13, 14, 17, 18, 20, 23),
    (2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 18, 19, 21, 24),
    (1, 3, 4, 5, 7, 8, 12, 13, 14, 15, 16, 19, 20, 22),
    (2, 4, 5, 6, 8, 9, 13, 14, 15, 16, 17, 20, 21, 23),
    (1, 3, 5, 6, 7, 9, 10, 14, 15, 16, 17, 18, 21, 22, 24),
    (3, 5, 6, 8, 9, 10, 11, 13, 15, 19, 22, 23, 24),
)


def check_gps_word_parity(
    word: Iterable[int],
    previous_word_last_bit: int,
) -> bool:
    """Check one transmitted 30-bit GPS navigation word."""
    bits = tuple(int(bit) for bit in word)
    if len(bits) != GPS_WORD_BITS or any(bit not in (0, 1) for bit in bits):
        raise ValueError("GPS parity requires exactly 30 binary values")
    previous = int(previous_word_last_bit)
    if previous not in (0, 1):
        raise ValueError("previous word bit must be binary")
    data = tuple(bit ^ previous for bit in bits[:24])
    for offset, mask in enumerate(_PARITY_MASKS):
        leading = bits[28] if offset == 5 else previous
        expected = leading ^ sum(data[index - 1] for index in mask) % 2
        if bits[24 + offset] != expected:
            return False
    return True


def encode_gps_word_parity(
    data: Iterable[int],
    previous_word_last_bit: int,
) -> tuple[int, ...]:
    """Encode data plus parity; intended primarily as a test helper."""
    bits = tuple(int(bit) for bit in data)
    if len(bits) != 24 or any(bit not in (0, 1) for bit in bits):
        raise ValueError("GPS parity encoding requires exactly 24 binary values")
    previous = int(previous_word_last_bit)
    if previous not in (0, 1):
        raise ValueError("previous word bit must be binary")
    transmitted_data = tuple(bit ^ previous for bit in bits)
    parity_bits = []
    for offset, mask in enumerate(_PARITY_MASKS):
        leading = parity_bits[-1] if offset == 5 else previous
        parity_bits.append(
            leading ^ sum(bits[index - 1] for index in mask) % 2
        )
    return transmitted_data + tuple(parity_bits)


def _complete_words(
    raw: dict[int, int],
    alignment: int,
) -> list[ParityCheck]:
    if not raw:
        return []
    first = min(raw)
    last = max(raw)
    word_start = alignment + (
        (first - alignment + GPS_WORD_BITS - 1) // GPS_WORD_BITS
    ) * GPS_WORD_BITS
    checks: list[tuple[int, bool]] = []
    while word_start + GPS_WORD_BITS <= last + 1:
        indices = range(word_start, word_start + GPS_WORD_BITS)
        previous = word_start - 1
        if previous in raw and all(index in raw for index in indices):
            valid = check_gps_word_parity(
                tuple(raw[index] for index in indices),
                raw[previous],
            )
            checks.append((word_start, valid))
        word_start += GPS_WORD_BITS
    return [
        ParityCheck(
            word_index=(start - alignment) // GPS_WORD_BITS,
            valid=valid,
        )
        for start, valid in checks
    ]


def decode_channel(
    prn: int,
    observations: tuple[NavigationBitObservation, ...],
    polarity: str = "auto",
) -> BitChannelResult:
    """Resolve BPSK polarity from the GPS preamble and validate word parity."""
    if polarity not in ("auto", "normal", "inverted"):
        raise ValueError("polarity must be 'auto', 'normal', or 'inverted'")
    raw = {
        observation.bit_index: observation.raw_bit
        for observation in observations
        if observation.raw_bit is not None
    }
    candidates: list[tuple[int, int, int]] = []
    if raw:
        for inversion in (0, 1):
            expected = tuple(bit ^ inversion for bit in GPS_PREAMBLE)
            for start in raw:
                if all(
                    raw.get(start + offset) == expected[offset]
                    for offset in range(len(expected))
                ):
                    boundaries = sum(
                        1
                        for candidate in raw
                        if candidate >= start
                        and (candidate - start) % GPS_SUBFRAME_BITS == 0
                        and tuple(
                            raw.get(candidate + offset)
                            for offset in range(len(expected))
                        )
                        == expected
                    )
                    normalized = {
                        index: bit ^ inversion for index, bit in raw.items()
                    }
                    parity = _complete_words(normalized, start)
                    score = (
                        boundaries * 4
                        + sum(1 if check.valid else -3 for check in parity) * 2
                        + (2 if start % GPS_SUBFRAME_BITS == 0 else 0)
                    )
                    candidates.append((score, start, inversion))

    if polarity == "auto":
        if candidates:
            _, alignment, inversion = max(candidates)
        else:
            alignment = None
            inversion = None
    else:
        inversion = 0 if polarity == "normal" else 1
        matching = [
            candidate for candidate in candidates if candidate[2] == inversion
        ]
        if matching:
            alignment = max(matching)[1]
        else:
            aligned_indices = [
                index for index in raw if index % GPS_SUBFRAME_BITS == 0
            ]
            alignment = min(aligned_indices) if aligned_indices else None

    parity_checks: tuple[ParityCheck, ...] = ()
    if alignment is not None:
        normalized = (
            raw
            if inversion in (None, 0)
            else {index: bit ^ 1 for index, bit in raw.items()}
        )
        parity_checks = tuple(_complete_words(normalized, alignment))
    return BitChannelResult(
        prn=prn,
        observations=observations,
        inversion=inversion,
        frame_start_bit_index=alignment,
        parity_checks=parity_checks,
    )


def parity_failed_bits(channel: BitChannelResult) -> set[int]:
    if channel.frame_start_bit_index is None:
        return set()
    failed: set[int] = set()
    for check in channel.parity_checks:
        if check.valid:
            continue
        start = (
            channel.frame_start_bit_index + check.word_index * GPS_WORD_BITS
        )
        failed.update(range(start, start + GPS_WORD_BITS))
    return failed


def initial_tow_bit_offset(channel: BitChannelResult) -> int:
    """Resolve the one-time 20 ms C/A navigation-frame ambiguity."""
    if channel.frame_start_bit_index is None:
        return 0
    return -(channel.frame_start_bit_index % GPS_SUBFRAME_BITS)


def resolved_bits(channel: BitChannelResult) -> dict[int, int]:
    inversion = 0 if channel.inversion is None else channel.inversion
    tow_bit_offset = initial_tow_bit_offset(channel)
    return {
        observation.bit_index + tow_bit_offset:
        int(observation.raw_bit) ^ inversion
        for observation in channel.observations
        if observation.bit_valid and observation.raw_bit is not None
    }
