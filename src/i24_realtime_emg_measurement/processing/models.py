"""
Data models for real-time EMG signal processing.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ProcessedEMGChunk:
    """
    Container for a processed EMG data chunk.

    All signal arrays use the shape:

        (number_of_channels, number_of_samples)

    Attributes
    ----------
    channels:
        Channel names, e.g. ("EMG1", "EMG2").

    sampling_rate_hz:
        Sampling frequency in Hz.

    start_sample:
        Absolute index of the first sample in this chunk.

    raw:
        Raw input signals.

    filtered:
        Bandpass and notch filtered signals.

    rectified:
        Full-wave rectified signals, if enabled.

    rms:
        RMS envelope signals, if enabled.
    """

    channels: tuple[str, ...]

    sampling_rate_hz: float

    start_sample: int

    raw: np.ndarray

    filtered: np.ndarray

    rectified: Optional[np.ndarray] = None

    rms: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        """
        Validate the processed chunk structure.
        """

        if not self.channels:
            raise ValueError("At least one channel must be defined.")

        if self.sampling_rate_hz <= 0:
            raise ValueError("Sampling rate must be positive.")

        if self.start_sample < 0:
            raise ValueError("Start sample cannot be negative.")

        expected_channels = len(self.channels)

        if self.raw.ndim != 2:
            raise ValueError("Raw signals must be a 2D array.")

        if self.filtered.ndim != 2:
            raise ValueError("Filtered signals must be a 2D array.")

        if self.raw.shape != self.filtered.shape:
            raise ValueError(
                "Raw and filtered signal shapes must match."
            )

        if self.raw.shape[0] != expected_channels:
            raise ValueError(
                "Number of signal rows must match channel count."
            )

        if self.raw.shape[1] == 0:
            raise ValueError("Chunk must contain at least one sample.")

        if self.rectified is not None:
            if self.rectified.shape != self.raw.shape:
                raise ValueError(
                    "Rectified signal shape must match raw signal shape."
                )

        if self.rms is not None:
            if self.rms.shape != self.raw.shape:
                raise ValueError(
                    "RMS signal shape must match raw signal shape."
                )

    @property
    def n_samples(self) -> int:
        """Number of samples contained in this chunk."""

        return self.raw.shape[1]

    @property
    def n_channels(self) -> int:
        """Number of EMG channels."""

        return len(self.channels)

    @property
    def duration_seconds(self) -> float:
        """Duration of the chunk in seconds."""

        return self.n_samples / self.sampling_rate_hz

    @property
    def end_sample(self) -> int:
        """Index of the last sample, exclusive."""

        return self.start_sample + self.n_samples

    @property
    def time_start_seconds(self) -> float:
        """Time of the first sample relative to the stream origin."""

        return self.start_sample / self.sampling_rate_hz

    @property
    def time_end_seconds(self) -> float:
        """Time of the end of the chunk relative to the stream origin."""

        return self.end_sample / self.sampling_rate_hz

    def channel_index(self, channel_name: str) -> int:
        """Return the index associated with a channel name."""

        try:
            return self.channels.index(channel_name)
        except ValueError as exc:
            raise ValueError(
                f"Unknown channel: {channel_name}"
            ) from exc

    def get_channel(
        self,
        channel_name: str,
        signal_type: str = "rms",
    ) -> np.ndarray:
        """
        Retrieve a signal for a specific channel.

        signal_type:
            raw, filtered, rectified or rms
        """

        index = self.channel_index(channel_name)

        signal = getattr(self, signal_type, None)

        if signal is None:
            raise ValueError(
                f"Signal type '{signal_type}' is not available."
            )

        if signal_type not in {
            "raw",
            "filtered",
            "rectified",
            "rms",
        }:
            raise ValueError(
                f"Unsupported signal type: {signal_type}"
            )

        return signal[index]