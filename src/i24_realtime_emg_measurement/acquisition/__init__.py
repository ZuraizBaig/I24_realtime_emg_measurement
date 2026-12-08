
"""
I24 Real-Time EMG Measurement
Acquisition Package

Public API for I24 hardware acquisition.
"""

from .backend import DyscomBackend

from .buffer import EMGBuffer

from .channel import (
    PACKET_TO_CHANNEL,
    CHANNEL_TO_PACKET,
    get_channel,
    get_packet_index,
    is_emg_packet_index,
)

from .config import (
    I24AcquisitionConfig,
    I24_SIGNAL_TYPES,
    CHANNEL_TO_SIGNAL_TYPE,
)

from .i24_acquisition import I24Acquisition

from .models import (
    I24Channel,
    ChannelSample,
    EMGFrame,
    SamplingInfo,
)


__all__ = [
    "DyscomBackend",
    "EMGBuffer",
    "I24Acquisition",
    "I24AcquisitionConfig",
    "I24Channel",
    "ChannelSample",
    "EMGFrame",
    "SamplingInfo",
    "I24_SIGNAL_TYPES",
    "CHANNEL_TO_SIGNAL_TYPE",
    "PACKET_TO_CHANNEL",
    "CHANNEL_TO_PACKET",
    "get_channel",
    "get_packet_index",
    "is_emg_packet_index",
]
