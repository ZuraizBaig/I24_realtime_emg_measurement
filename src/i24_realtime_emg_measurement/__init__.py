
"""
I24 Real-Time EMG Measurement Library.

Provides real-time EMG acquisition, signal processing,
streaming, session management, and visualization.

Public components are available through both top-level
and modular imports.
"""

from importlib import import_module

__version__ = "0.1.0"
__author__ = "I24 Real-Time Measurement"


# ==========================================================
# Public API
# ==========================================================

_PUBLIC_API = {
    # Acquisition
    "DyscomBackend": "acquisition",
    "EMGBuffer": "acquisition",
    "I24Acquisition": "acquisition",
    "I24AcquisitionConfig": "acquisition",
    "I24Channel": "acquisition",
    "ChannelSample": "acquisition",
    "EMGFrame": "acquisition",
    "SamplingInfo": "acquisition",
    "I24_SIGNAL_TYPES": "acquisition",
    "CHANNEL_TO_SIGNAL_TYPE": "acquisition",
    "PACKET_TO_CHANNEL": "acquisition",
    "CHANNEL_TO_PACKET": "acquisition",
    "get_channel": "acquisition",
    "get_packet_index": "acquisition",
    "is_emg_packet_index": "acquisition",

    # Processing
    "EMGProcessingConfig": "processing",
    "ProcessedEMGChunk": "processing",
    "StatefulEMGFilter": "processing",
    "StatefulEMGEnvelope": "processing",
    "RealtimeEMGProcessingPipeline": "processing",

    # Streaming
    "EMGChunk": "streaming",
    "RealtimeEMGStreamer": "streaming",
    "StreamStatistics": "streaming",

    # Session management
    "I24EMGSession": "session",

    # Visualization
    "LiveEMGPlot": "visualization",
    "I24EMGVisualizer": "visualization",
}


__all__ = [
    "__version__",
    "__author__",
    *_PUBLIC_API,
]


# ==========================================================
# Lazy loading of public components
# ==========================================================

def __getattr__(name: str):
    """Load public components only when requested."""

    module_name = _PUBLIC_API.get(name)

    if module_name is None:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        )

    module = import_module(f".{module_name}", package=__name__)
    value = getattr(module, name)

    # Cache the imported component.
    globals()[name] = value

    return value


def __dir__():
    """Expose public API names for IDEs and autocomplete."""

    return sorted(set(globals()) | set(__all__))
