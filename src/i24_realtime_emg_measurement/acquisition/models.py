
"""
I24 Real-Time EMG Measurement
Acquisition Data Models

Defines the data structures used to represent
I24 EMG acquisition data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class I24Channel(str, Enum):
    """
    Logical EMG channels exposed by the I24.

    These represent application-level channels,
    not physical ADS129x channel numbers.
    """

    EMG1 = "EMG1"
    EMG2 = "EMG2"


@dataclass(frozen=True)
class ChannelSample:
    """
    Represents one decoded EMG sample from an
    I24 live-data packet.
    """

    channel: I24Channel
    value: float

    # Actual position inside this particular live-data packet. This can
    # change when the hardware is initialized with a reduced signal list.
    packet_index: int

    # ScienceMode4 packet status information.
    status: frozenset[Any] = field(
        default_factory=frozenset
    )

    # Name of the ScienceMode4 signal identifier (for example, EMG_1).
    signal_type: str | None = None


@dataclass(frozen=True)
class EMGFrame:
    """
    Represents the requested EMG samples decoded from one I24 live-data
    packet. A frame can contain EMG1, EMG2, or both, depending on the
    hardware acquisition configuration.
    """

    samples: tuple[ChannelSample, ...]

    # Original protocol timing information.
    time_offset: int | None = None

    @property
    def emg_samples(
        self,
    ) -> tuple[ChannelSample, ...]:
        """Return all EMG samples."""

        return self.samples

    def get_channel(
        self,
        channel: I24Channel,
    ) -> ChannelSample | None:
        """Retrieve a sample belonging to a channel."""

        for sample in self.samples:
            if sample.channel == channel:
                return sample

        return None

    @property
    def emg1(self) -> ChannelSample | None:
        """Return the EMG1 measurement."""

        return self.get_channel(I24Channel.EMG1)

    @property
    def emg2(self) -> ChannelSample | None:
        """Return the EMG2 measurement."""

        return self.get_channel(I24Channel.EMG2)


@dataclass
class SamplingInfo:
    """
    Runtime information about I24 acquisition.
    """

    sampling_rate_hz: float

    # Number of successfully acquired frames.
    number_of_samples: int = 0

    @property
    def duration_seconds(self) -> float:
        """Calculate acquisition duration."""

        if self.sampling_rate_hz <= 0:
            raise ValueError(
                "Sampling rate must be greater than zero."
            )

        return (
            self.number_of_samples
            / self.sampling_rate_hz
        )
