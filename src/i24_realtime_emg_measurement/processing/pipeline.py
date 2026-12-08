
from __future__ import annotations

from typing import Any

import numpy as np

from .config import EMGProcessingConfig
from .filters import StatefulEMGFilter
from .envelope import StatefulEMGEnvelope
from .models import ProcessedEMGChunk


class RealtimeEMGProcessingPipeline:
    """
    Stateful real-time EMG processing pipeline.

    Supports generic chunk objects and native I24 EMGChunk
    objects from the streaming subsystem.

    Processing stages:
        1. Bandpass filtering
        2. Notch filtering
        3. Rectification (optional)
        4. RMS envelope extraction (optional)
    """

    def __init__(
        self,
        sampling_rate_hz: float,
        channels: tuple[str, ...] = ("EMG1", "EMG2"),
        config: EMGProcessingConfig | None = None,
    ) -> None:

        if sampling_rate_hz <= 0:
            raise ValueError(
                "Sampling rate must be greater than zero."
            )

        if not channels:
            raise ValueError(
                "At least one channel must be configured."
            )

        self.sampling_rate_hz = float(sampling_rate_hz)

        self.channels = tuple(
            str(getattr(channel, "value", channel))
            for channel in channels
        )

        self.config = config or EMGProcessingConfig()

        self.filter = StatefulEMGFilter(
            sampling_rate_hz=self.sampling_rate_hz,
            channels=self.channels,
            config=self.config,
        )

        self.envelope = StatefulEMGEnvelope(
            sampling_rate_hz=self.sampling_rate_hz,
            channels=self.channels,
            config=self.config,
        )

        self.total_samples_processed = 0
        self.total_chunks_processed = 0

    # =========================================================
    # Backward-compatible statistics properties
    # =========================================================

    @property
    def chunks_processed(self) -> int:

        return self.total_chunks_processed

    @property
    def samples_processed(self) -> int:

        return self.total_samples_processed

    # =========================================================
    # Channel normalization
    # =========================================================

    @staticmethod
    def _normalize_channel(channel: Any) -> str:

        return str(
            getattr(channel, "value", channel)
        )

    # =========================================================
    # Chunk extraction and compatibility
    # =========================================================

    def _extract_chunk_data(
        self,
        chunk: Any,
    ) -> tuple[np.ndarray, tuple[str, ...], float, int]:

        # -----------------------------------------------------
        # Sampling rate
        # -----------------------------------------------------

        if hasattr(chunk, "sampling_rate_hz"):

            sampling_rate = float(
                chunk.sampling_rate_hz
            )

        else:

            raise AttributeError(
                "Chunk does not contain sampling_rate_hz."
            )

        # -----------------------------------------------------
        # Start sample index
        # -----------------------------------------------------

        if hasattr(chunk, "first_sample_index"):

            start_sample = int(
                chunk.first_sample_index
            )

        elif hasattr(chunk, "start_sample"):

            start_sample = int(
                chunk.start_sample
            )

        else:

            raise AttributeError(
                "Chunk does not contain "
                "first_sample_index or start_sample."
            )

        # -----------------------------------------------------
        # Channel metadata
        # -----------------------------------------------------

        if hasattr(chunk, "channels"):

            raw_channels = chunk.channels

            if isinstance(raw_channels, dict):

                raw_channels = raw_channels.keys()

            chunk_channels = tuple(
                self._normalize_channel(channel)
                for channel in raw_channels
            )

        elif hasattr(chunk, "channel_data"):

            chunk_channels = tuple(
                self._normalize_channel(channel)
                for channel in chunk.channel_data.keys()
            )

        else:

            raise AttributeError(
                "Chunk does not contain channel metadata."
            )

        # -----------------------------------------------------
        # Data extraction
        # -----------------------------------------------------

        if hasattr(chunk, "data"):

            data = np.asarray(
                chunk.data,
                dtype=np.float64,
            )

        elif hasattr(chunk, "channel_data"):

            channel_mapping = chunk.channel_data

            ordered_arrays = []

            for expected_channel in self.channels:

                matching_key = None

                for key in channel_mapping.keys():

                    normalized_key = (
                        self._normalize_channel(key)
                    )

                    if normalized_key == expected_channel:

                        matching_key = key
                        break

                if matching_key is None:

                    raise ValueError(
                        f"Expected channel "
                        f"{expected_channel} is missing "
                        "from incoming chunk."
                    )

                channel_array = np.asarray(
                    channel_mapping[matching_key],
                    dtype=np.float64,
                )

                if channel_array.ndim != 1:

                    raise ValueError(
                        "Channel data must be "
                        "one-dimensional. "
                        f"Channel {expected_channel} "
                        f"has shape {channel_array.shape}."
                    )

                ordered_arrays.append(
                    channel_array
                )

            data = np.vstack(
                ordered_arrays
            )

        else:

            raise AttributeError(
                "Chunk does not contain data "
                "or channel_data."
            )

        # -----------------------------------------------------
        # Data shape validation
        # -----------------------------------------------------

        if data.ndim != 2:

            raise ValueError(
                "Chunk data must have shape "
                "(channels, samples). "
                f"Received shape {data.shape}."
            )

        if data.shape[0] != len(self.channels):

            raise ValueError(
                "Chunk channel count does not "
                "match pipeline. "
                f"Expected {len(self.channels)}, "
                f"received {data.shape[0]}."
            )

        return (
            data,
            chunk_channels,
            sampling_rate,
            start_sample,
        )

    # =========================================================
    # Main processing method
    # =========================================================

    def process(
        self,
        chunk: Any,
    ) -> ProcessedEMGChunk:

        (
            data,
            chunk_channels,
            sampling_rate,
            start_sample,
        ) = self._extract_chunk_data(chunk)

        # -----------------------------------------------------
        # Metadata validation
        # -----------------------------------------------------

        if set(chunk_channels) != set(self.channels):

            raise ValueError(
                "Incoming chunk channels do not match "
                "pipeline channels. "
                f"Expected {self.channels}, "
                f"received {chunk_channels}."
            )

        if sampling_rate != self.sampling_rate_hz:

            raise ValueError(
                "Incoming chunk sampling rate does not "
                "match pipeline sampling rate. "
                f"Expected {self.sampling_rate_hz} Hz, "
                f"received {sampling_rate} Hz."
            )

        if start_sample < 0:

            raise ValueError(
                "Start sample cannot be negative."
            )

        if data.shape[1] == 0:

            raise ValueError(
                "Incoming chunk contains no samples."
            )

        if not np.all(np.isfinite(data)):

            raise ValueError(
                "Incoming chunk contains "
                "non-finite values."
            )

        # -----------------------------------------------------
        # Filtering
        # -----------------------------------------------------

        filtered = self.filter.process(data)

        # -----------------------------------------------------
        # Envelope processing
        # -----------------------------------------------------

        rectified, rms = self.envelope.process(
            filtered
        )

        # -----------------------------------------------------
        # Statistics
        # -----------------------------------------------------

        sample_count = data.shape[1]

        self.total_samples_processed += sample_count
        self.total_chunks_processed += 1

        # -----------------------------------------------------
        # Output model
        # -----------------------------------------------------

        return ProcessedEMGChunk(
            channels=self.channels,
            sampling_rate_hz=self.sampling_rate_hz,
            start_sample=start_sample,
            raw=data,
            filtered=filtered,
            rectified=rectified,
            rms=rms,
        )

    # =========================================================
    # Statistics
    # =========================================================

    @property
    def statistics(self) -> dict[str, int]:

        return {
            "total_samples_processed": (
                self.total_samples_processed
            ),
            "total_chunks_processed": (
                self.total_chunks_processed
            ),
        }

    def reset_statistics(self) -> None:

        self.total_samples_processed = 0
        self.total_chunks_processed = 0

    # =========================================================
    # Reset pipeline state
    # =========================================================

    def reset(self) -> None:

        self.filter.reset()
        self.envelope.reset()
        self.reset_statistics()
