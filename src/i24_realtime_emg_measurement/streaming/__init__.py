
"""
I24 Real-Time EMG Measurement
Streaming Package

Public API for continuous EMG data streaming.
"""

from .data_models import EMGChunk

from .stream_runner import (
    RealtimeEMGStreamer,
    StreamStatistics,
)

__all__ = [
    "EMGChunk",
    "RealtimeEMGStreamer",
    "StreamStatistics",
]
