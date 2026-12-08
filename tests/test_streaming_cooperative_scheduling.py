
import asyncio
from types import SimpleNamespace

import pytest

from i24_realtime_emg_measurement.acquisition.models import (
    ChannelSample,
    EMGFrame,
    I24Channel,
)
from i24_realtime_emg_measurement.streaming.stream_runner import (
    RealtimeEMGStreamer,
)


class ImmediateFakeAcquisition:

    def __init__(self):
        self.is_initialized = True
        self.is_running = False
        self.count = 0
        self.frame_limit = 800

        self.config = SimpleNamespace(
            enabled_channels=(
                I24Channel.EMG1,
                I24Channel.EMG2,
            )
        )

        self.sampling_info = SimpleNamespace(
            sampling_rate_hz=4000.0,
            number_of_samples=0,
        )

    async def start(self):
        self.is_running = True

    async def stop(self):
        self.is_running = False

    async def read_frame(self, timeout=1.0):
        # Deliberately contains no internal await.
        # Simulates immediately available packets.

        if self.count >= self.frame_limit:
            raise RuntimeError("End of simulated input")

        index = self.count
        self.count += 1
        self.sampling_info.number_of_samples += 1

        return EMGFrame(
            samples=(
                ChannelSample(
                    channel=I24Channel.EMG1,
                    value=float(index),
                    packet_index=2,
                ),
                ChannelSample(
                    channel=I24Channel.EMG2,
                    value=float(index * 2),
                    packet_index=3,
                ),
            ),
            time_offset=index,
        )


@pytest.mark.asyncio
async def test_producer_yields_to_consumer_after_chunk():

    acquisition = ImmediateFakeAcquisition()

    streamer = RealtimeEMGStreamer(
        acquisition,
        chunk_duration_seconds=0.020,
        queue_size=10,
    )

    await streamer.start()

    consumer = asyncio.create_task(
        streamer.get_chunk(timeout=1.0)
    )

    try:
        chunk = await asyncio.wait_for(
            consumer,
            timeout=1.0,
        )

        assert chunk.sample_count == 80

        # The producer should still have work remaining
        # when the consumer receives its first chunk.
        assert not streamer._producer_done.is_set()

    finally:
        await streamer.stop(timeout_seconds=1.0)
