"""High-level I24 acquisition using the experimentally established packet layout."""

from __future__ import annotations

from .backend import DyscomBackend
from .buffer import EMGBuffer
from .channel import get_channel
from .config import I24AcquisitionConfig, CHANNEL_TO_SIGNAL_TYPE
from .models import ChannelSample, EMGFrame, SamplingInfo, I24Channel


class I24Acquisition:
    """Acquisition interface for the HASOMED I24 measurement module.

    ScienceMode4 sample.signal_type currently reports UNUSED for all packet
    positions. Channel identification therefore uses the fixed I24 packet
    indices established experimentally: BI[0], EMG1[1], EMG2[2],
    BREATHING[3], UNUSED[4].
    """

    def __init__(self, backend: DyscomBackend, config: I24AcquisitionConfig) -> None:
        if not isinstance(config, I24AcquisitionConfig):
            raise TypeError("config must be an I24AcquisitionConfig object.")
        self._backend = backend
        self._config = config
        self._buffer = EMGBuffer(max_size=config.buffer_size)
        self._sampling: SamplingInfo | None = None
        self._running = False

    async def initialize(self) -> None:
        if self._running:
            raise RuntimeError("Cannot initialize I24 while acquisition is running.")
        self._config.apply_hardware_signal_configuration()
        await self._backend.initialize(self._config.init_params)
        sampling_rate = self._backend.sampling_rate_hz
        if sampling_rate is None or sampling_rate <= 0:
            raise RuntimeError(f"Invalid or unavailable I24 sampling rate: {sampling_rate!r}.")
        self._sampling = SamplingInfo(sampling_rate_hz=float(sampling_rate))

    async def start(self) -> None:
        if self._sampling is None:
            raise RuntimeError("I24 must be initialized before starting acquisition.")
        if self._running:
            return
        await self._backend.start()
        self._running = True

    async def stop(self) -> None:
        if not self._running:
            return
        await self._backend.stop()
        self._running = False

    async def read_frame(self, timeout: float = 1.0) -> EMGFrame:
        if not self._running:
            raise RuntimeError("Acquisition is not running.")

        packet = await self._backend.get_live_packet(timeout=timeout)
        packet_samples = getattr(packet, "samples", None)
        if packet_samples is None:
            raise ValueError("I24 live-data packet does not contain samples.")

        configured_signal_types = self._config.configured_signal_types
        decoded: dict[I24Channel, ChannelSample] = {}

        for packet_index, packet_sample in enumerate(packet_samples):
            channel = get_channel(packet_index, configured_signal_types)
            if channel is None:
                continue
            if channel in decoded:
                raise RuntimeError(f"I24 packet contains duplicate {channel.value} positions.")
            decoded[channel] = ChannelSample(
                channel=channel,
                value=float(packet_sample.value),
                packet_index=packet_index,
                status=frozenset(getattr(packet_sample, "status", None) or ()),
                # This is the configured logical identity, not the SDK's
                # unpopulated sample.signal_type field.
                signal_type=CHANNEL_TO_SIGNAL_TYPE[channel].name,
            )

        missing = [channel for channel in self._config.enabled_channels if channel not in decoded]
        if missing:
            missing_names = ", ".join(channel.value for channel in missing)
            raise RuntimeError(
                f"I24 live packet is missing requested EMG channel(s): {missing_names}. "
                f"Packet has {len(packet_samples)} positions; expected fixed EMG slots "
                "EMG1[1] and EMG2[2]."
            )

        samples = tuple(decoded[channel] for channel in self._config.enabled_channels)
        frame = EMGFrame(samples=samples, time_offset=getattr(packet, "time_offset", None))
        self._buffer.append(frame)
        self.sampling_info.number_of_samples += 1
        return frame

    @property
    def sampling_info(self) -> SamplingInfo:
        if self._sampling is None:
            raise RuntimeError("I24 has not been initialized.")
        return self._sampling

    @property
    def buffer(self) -> EMGBuffer:
        return self._buffer

    @property
    def config(self) -> I24AcquisitionConfig:
        return self._config

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_initialized(self) -> bool:
        return self._sampling is not None
