"""Fixed I24 packet-position mapping.

The I24 live-data packet uses a fixed five-slot layout. In the installed
ScienceMode4 version, sample.signal_type is reported as UNUSED for every
slot, so it must not be used to identify channels.

Experimentally established layout:
    0: BI
    1: EMG1
    2: EMG2
    3: BREATHING
    4: UNUSED / reserved

The configured signal list determines which EMG positions are decoded, but
it does not compact or renumber the packet slots.
"""

from __future__ import annotations

from collections.abc import Iterable

from science_mode_4.dyscom.dyscom_types import DyscomSignalType

from .config import CHANNEL_TO_SIGNAL_TYPE, I24_SIGNAL_TYPES
from .models import I24Channel


# Stable physical packet positions established by raw-packet experiments.
SIGNAL_TYPE_TO_PACKET_INDEX: dict[DyscomSignalType, int] = {
    DyscomSignalType.BI: 0,
    DyscomSignalType.EMG_1: 1,
    DyscomSignalType.EMG_2: 2,
    DyscomSignalType.BREATHING: 3,
}

CHANNEL_TO_PACKET: dict[I24Channel, int] = {
    channel: SIGNAL_TYPE_TO_PACKET_INDEX[signal_type]
    for channel, signal_type in CHANNEL_TO_SIGNAL_TYPE.items()
}
PACKET_TO_CHANNEL: dict[int, I24Channel] = {
    packet_index: channel
    for channel, packet_index in CHANNEL_TO_PACKET.items()
}


def _normalize_signal_type(value: DyscomSignalType | int | str) -> DyscomSignalType | None:
    if isinstance(value, DyscomSignalType):
        return value
    try:
        if isinstance(value, str):
            return DyscomSignalType[value]
        return DyscomSignalType(value)
    except (KeyError, TypeError, ValueError):
        return None


def build_packet_channel_mapping(
    signal_types: Iterable[DyscomSignalType | int | str] = I24_SIGNAL_TYPES,
) -> dict[int, I24Channel]:
    """Return fixed packet indices for EMG channels included in signal_types.

    Importantly, omitting EMG1 does not shift EMG2 from slot 2 to slot 1.
    """
    included = {
        normalized
        for item in signal_types
        if (normalized := _normalize_signal_type(item)) is not None
    }
    return {
        packet_index: channel
        for channel, signal_type in CHANNEL_TO_SIGNAL_TYPE.items()
        if signal_type in included
        for packet_index in (SIGNAL_TYPE_TO_PACKET_INDEX[signal_type],)
    }


def get_channel_for_signal_type(
    signal_type: DyscomSignalType | int | str,
) -> I24Channel | None:
    """Compatibility helper; not used for live-packet decoding."""
    normalized = _normalize_signal_type(signal_type)
    if normalized is None:
        return None
    for channel, expected in CHANNEL_TO_SIGNAL_TYPE.items():
        if normalized == expected:
            return channel
    return None


def get_channel(
    packet_index: int,
    signal_types: Iterable[DyscomSignalType | int | str] = I24_SIGNAL_TYPES,
) -> I24Channel | None:
    """Resolve a fixed packet position, respecting the configured signal list."""
    if isinstance(packet_index, bool) or not isinstance(packet_index, int):
        return None
    return build_packet_channel_mapping(signal_types).get(packet_index)


def get_packet_index(
    channel: I24Channel | str,
    signal_types: Iterable[DyscomSignalType | int | str] = I24_SIGNAL_TYPES,
) -> int:
    """Return the fixed packet slot for an enabled EMG channel."""
    try:
        normalized_channel = channel if isinstance(channel, I24Channel) else I24Channel(channel)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Unsupported I24 EMG channel: {channel!r}.") from exc

    mapping = build_packet_channel_mapping(signal_types)
    for index, mapped_channel in mapping.items():
        if mapped_channel == normalized_channel:
            return index
    raise ValueError(
        f"No packet position exists for {normalized_channel.value} in the supplied signal configuration."
    )


def is_emg_packet_index(
    packet_index: int,
    signal_types: Iterable[DyscomSignalType | int | str] = I24_SIGNAL_TYPES,
) -> bool:
    return get_channel(packet_index, signal_types) is not None
