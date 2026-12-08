
"""
I24 Real-Time EMG Measurement
Streaming Data Models

Defines the data structures used for transferring
acquired EMG samples in continuous chunks.
"""

from __future__ import annotations

import math

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ..acquisition.models import I24Channel


@dataclass(frozen=True)
class EMGChunk:
    """
    Represents a synchronized chunk of EMG samples.

    Each chunk contains one NumPy array per enabled
    EMG channel.

    All channel arrays must contain the same number
    of samples.

    Attributes:
        channel_data:
            Mapping between EMG channels and their
            corresponding sample arrays.

        sampling_rate_hz:
            Device-reported sampling frequency.

        first_sample_index:
            Zero-based index of the first sample
            in this chunk.

        timestamp_monotonic:
            Host monotonic timestamp corresponding
            to the first frame in this chunk.
    """

    channel_data: Mapping[I24Channel, np.ndarray]

    sampling_rate_hz: float

    first_sample_index: int

    timestamp_monotonic: float

    def __post_init__(self) -> None:

        # -------------------------------------------------
        # Validate sampling rate
        # -------------------------------------------------

        if (
            isinstance(self.sampling_rate_hz, bool)
            or not isinstance(
                self.sampling_rate_hz,
                (int, float),
            )
            or not math.isfinite(self.sampling_rate_hz)
            or self.sampling_rate_hz <= 0
        ):
            raise ValueError(
                "sampling_rate_hz must be a finite "
                "positive number."
            )

        # -------------------------------------------------
        # Validate sample index
        # -------------------------------------------------

        if (
            isinstance(self.first_sample_index, bool)
            or not isinstance(self.first_sample_index, int)
            or self.first_sample_index < 0
        ):
            raise ValueError(
                "first_sample_index must be a "
                "non-negative integer."
            )

        # -------------------------------------------------
        # Validate timestamp
        # -------------------------------------------------

        if (
            isinstance(self.timestamp_monotonic, bool)
            or not isinstance(
                self.timestamp_monotonic,
                (int, float),
            )
            or not math.isfinite(self.timestamp_monotonic)
        ):
            raise ValueError(
                "timestamp_monotonic must be finite."
            )

        # -------------------------------------------------
        # Validate channel data
        # -------------------------------------------------

        if not self.channel_data:
            raise ValueError(
                "An EMGChunk must contain at least one channel."
            )

        normalized_data = {}

        for channel, values in self.channel_data.items():

            try:

                if isinstance(channel, bool):
                    raise ValueError("Invalid channel")

                normalized_channel = I24Channel(channel)

            except (ValueError, TypeError) as exc:

                raise ValueError(
                    f"Unsupported EMG channel: {channel!r}"
                ) from exc

            # Create an independent float64 array.
            array = np.array(
                values,
                dtype=np.float64,
                copy=True,
            )

            if array.ndim != 1:
                raise ValueError(
                    f"{normalized_channel.value} must be "
                    "a one-dimensional array."
                )

            if array.size == 0:
                raise ValueError(
                    "EMGChunk cannot contain empty channel arrays."
                )

            # Protect the chunk from accidental modification.
            array.setflags(write=False)

            normalized_data[normalized_channel] = array

        # -------------------------------------------------
        # Validate synchronized channel lengths
        # -------------------------------------------------

        lengths = {
            len(values)
            for values in normalized_data.values()
        }

        if len(lengths) != 1:
            raise ValueError(
                "All EMG channels must contain the same "
                "number of samples."
            )

        # Normalize and protect the channel mapping.
        object.__setattr__(
            self,
            "channel_data",
            MappingProxyType(normalized_data),
        )

        object.__setattr__(
            self,
            "sampling_rate_hz",
            float(self.sampling_rate_hz),
        )

        object.__setattr__(
            self,
            "timestamp_monotonic",
            float(self.timestamp_monotonic),
        )

    # =====================================================
    # Information
    # =====================================================

    @property
    def channels(self) -> tuple[I24Channel, ...]:
        """Return the channels contained in the chunk."""

        return tuple(self.channel_data.keys())

    @property
    def sample_count(self) -> int:
        """Return the number of samples per channel."""

        return len(
            next(iter(self.channel_data.values()))
        )

    @property
    def duration_seconds(self) -> float:
        """Return nominal chunk duration."""

        return (
            self.sample_count
            / self.sampling_rate_hz
        )

    @property
    def end_sample_index(self) -> int:
        """
        Return the exclusive end sample index.
        """

        return (
            self.first_sample_index
            + self.sample_count
        )

    # =====================================================
    # Channel Access
    # =====================================================

    @property
    def emg1(self) -> np.ndarray | None:
        """Return EMG1 samples if available."""

        return self.channel_data.get(
            I24Channel.EMG1
        )

    @property
    def emg2(self) -> np.ndarray | None:
        """Return EMG2 samples if available."""

        return self.channel_data.get(
            I24Channel.EMG2
        )

    def get_channel(
        self,
        channel: I24Channel,
    ) -> np.ndarray | None:
        """Retrieve samples for a particular EMG channel."""

        try:
            channel = I24Channel(channel)

        except (ValueError, TypeError):
            return None

        return self.channel_data.get(channel)
