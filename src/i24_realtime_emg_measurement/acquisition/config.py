"""
I24 Real-Time EMG Measurement
Acquisition Configuration

Defines the I24 signal order, application-level EMG channel selection,
and the signal list sent to ScienceMode4 during hardware initialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from science_mode_4.dyscom.dyscom_init import DyscomInitParams
from science_mode_4.dyscom.dyscom_types import DyscomSignalType

from .models import I24Channel


# Canonical I24 signal order used by the device configuration.
# The live packet also carries a signal_type identifier for each sample;
# decoding must use that identifier rather than assume a permanent index.
I24_SIGNAL_TYPES: tuple[DyscomSignalType, ...] = (
    DyscomSignalType.BI,
    DyscomSignalType.EMG_1,
    DyscomSignalType.EMG_2,
    DyscomSignalType.BREATHING,
)

CHANNEL_TO_SIGNAL_TYPE: dict[I24Channel, DyscomSignalType] = {
    I24Channel.EMG1: DyscomSignalType.EMG_1,
    I24Channel.EMG2: DyscomSignalType.EMG_2,
}


@dataclass
class I24AcquisitionConfig:
    """Configuration for I24 hardware EMG acquisition.

    ``enabled_channels`` controls which EMG signals are requested from the
    device. Unrequested EMG channels are omitted from ``DyscomInitParams``;
    they are not merely filtered after acquisition.

    BI and breathing remain enabled by default to preserve the established
    four-signal configuration. They can be disabled independently when they
    are not needed.

    The ADS129x initialization object is retained so caller-customized
    register settings and other initialization parameters are preserved.
    """

    buffer_size: int = 10_000
    enabled_channels: tuple[I24Channel, ...] = (
        I24Channel.EMG1,
        I24Channel.EMG2,
    )
    # Keep init_params as the third field to preserve the original positional
    # constructor order for existing callers.
    init_params: DyscomInitParams = field(
        default_factory=DyscomInitParams,
        repr=False,
    )
    include_bi: bool = True
    include_breathing: bool = True

    def __post_init__(self) -> None:
        self._validate_buffer_size()
        self._normalize_enabled_channels()
        self._validate_optional_signal_flags()
        self._validate_init_params()
        self.apply_hardware_signal_configuration()

    def _validate_buffer_size(self) -> None:
        if (
            isinstance(self.buffer_size, bool)
            or not isinstance(self.buffer_size, int)
            or self.buffer_size <= 0
        ):
            raise ValueError("buffer_size must be a positive integer.")

    def _normalize_enabled_channels(self) -> None:
        try:
            normalized = tuple(
                channel
                if isinstance(channel, I24Channel)
                else I24Channel(channel)
                for channel in self.enabled_channels
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "enabled_channels contains an invalid I24 EMG channel. "
                "Supported channels: EMG1, EMG2."
            ) from exc

        if not normalized:
            raise ValueError("At least one EMG channel must be enabled.")

        if len(set(normalized)) != len(normalized):
            raise ValueError("enabled_channels must not contain duplicates.")

        unsupported = [
            channel
            for channel in normalized
            if channel not in CHANNEL_TO_SIGNAL_TYPE
        ]
        if unsupported:
            raise ValueError(
                "Unsupported I24 acquisition channel(s): "
                + ", ".join(channel.value for channel in unsupported)
            )

        # Keep the canonical I24 channel order regardless of the order in
        # which the caller supplied the tuple.
        enabled = set(normalized)
        self.enabled_channels = tuple(
            channel
            for channel in (I24Channel.EMG1, I24Channel.EMG2)
            if channel in enabled
        )

    def _validate_optional_signal_flags(self) -> None:
        if not isinstance(self.include_bi, bool):
            raise TypeError("include_bi must be a bool.")
        if not isinstance(self.include_breathing, bool):
            raise TypeError("include_breathing must be a bool.")

    def _validate_init_params(self) -> None:
        if not isinstance(self.init_params, DyscomInitParams):
            raise TypeError("init_params must be a DyscomInitParams object.")

    @property
    def enabled_signal_types(self) -> tuple[DyscomSignalType, ...]:
        """ScienceMode4 signal identifiers for requested EMG channels only."""
        enabled = set(self.enabled_channels)
        return tuple(
            signal_type
            for channel, signal_type in CHANNEL_TO_SIGNAL_TYPE.items()
            if channel in enabled
        )

    @property
    def configured_signal_types(self) -> tuple[DyscomSignalType, ...]:
        """Return the complete ordered signal list requested from the I24."""
        selected = set(self.enabled_signal_types)
        if self.include_bi:
            selected.add(DyscomSignalType.BI)
        if self.include_breathing:
            selected.add(DyscomSignalType.BREATHING)

        # Filtering the canonical tuple guarantees a stable device signal
        # order while allowing unrequested signals to be omitted.
        return tuple(
            signal_type
            for signal_type in I24_SIGNAL_TYPES
            if signal_type in selected
        )

    def apply_hardware_signal_configuration(self) -> None:
        """Apply the current selection to the Dyscom initialization object.

        Called both during construction and immediately before device
        initialization so changes made to configuration fields before
        initialization are reflected in the hardware request.
        """
        self.init_params.signal_type = list(self.configured_signal_types)
