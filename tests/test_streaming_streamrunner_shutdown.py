"""Shutdown tests for RealtimeEMGStreamer.

Uses fake acquisition controllers; no physical I24 hardware is required.
"""

from __future__ import annotations

import asyncio
import math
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


class FakeAcquisition:
    def __init__(self, frame_count: int = 3) -> None:
        self.is_initialized = True
        self.is_running = False
        self.sampling_info = SimpleNamespace(
            sampling_rate_hz=1000.0,
            number_of_samples=0,
        )
        self.config = SimpleNamespace(
            enabled_channels=(I24Channel.EMG1, I24Channel.EMG2)
        )
        self.frame_count = frame_count
        self.index = 0
        self.started = False
        self.stopped = False
        self.stop_calls = 0

    async def start(self) -> None:
        self.started = True
        self.is_running = True

    async def stop(self) -> None:
        self.stop_calls += 1
        self.stopped = True
        self.is_running = False

    async def read_frame(self, timeout: float = 1.0) -> EMGFrame:
        if self.index >= self.frame_count:
            await asyncio.sleep(timeout)
            raise TimeoutError("No more simulated frames")

        await asyncio.sleep(0)
        index = self.index
        self.index += 1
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


class BlockingReadAcquisition(FakeAcquisition):
    """Simulates a hardware read that only ends when cancelled."""

    def __init__(self) -> None:
        super().__init__(frame_count=100_000)
        self.read_started = asyncio.Event()
        self.read_cancelled = asyncio.Event()
        self.release_cancel = asyncio.Event()
        self.delay_cancellation_cleanup = False

    async def read_frame(self, timeout: float = 1.0) -> EMGFrame:
        self.read_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            self.read_cancelled.set()
            if self.delay_cancellation_cleanup:
                await self.release_cancel.wait()
            raise


class StopFailingAcquisition(BlockingReadAcquisition):
    async def stop(self) -> None:
        self.stop_calls += 1
        raise OSError("simulated I24 stop failure")


class SlowStopAcquisition(BlockingReadAcquisition):
    def __init__(self) -> None:
        super().__init__()
        self.stop_started = asyncio.Event()

    async def stop(self) -> None:
        self.stop_started.set()
        await asyncio.Future()


async def wait_for_frames(
    streamer: RealtimeEMGStreamer,
    count: int,
    timeout: float = 1.0,
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if streamer.statistics.frames_acquired >= count:
            return
        await asyncio.sleep(0.001)
    pytest.fail(
        f"Expected {count} frames, received "
        f"{streamer.statistics.frames_acquired}"
    )


@pytest.mark.asyncio
async def test_stop_before_start_is_safe() -> None:
    acquisition = FakeAcquisition()
    streamer = RealtimeEMGStreamer(acquisition)

    await streamer.stop()

    assert not streamer.is_running
    assert acquisition.stop_calls == 0
    assert streamer._task is None


@pytest.mark.asyncio
async def test_stop_is_idempotent() -> None:
    acquisition = FakeAcquisition()
    streamer = RealtimeEMGStreamer(
        acquisition,
        chunk_duration_seconds=0.002,
        read_timeout=0.01,
    )

    await streamer.start()
    await wait_for_frames(streamer, 3)
    await streamer.stop()
    await streamer.stop()

    assert acquisition.stopped
    assert acquisition.stop_calls == 1
    assert not streamer.is_running
    assert streamer._task is None


@pytest.mark.asyncio
async def test_stop_flushes_the_final_partial_chunk() -> None:
    acquisition = FakeAcquisition(frame_count=3)
    streamer = RealtimeEMGStreamer(
        acquisition,
        chunk_duration_seconds=0.002,  # 2 samples per complete chunk
        read_timeout=0.01,
    )

    await streamer.start()
    await wait_for_frames(streamer, 3)
    await streamer.stop(timeout_seconds=0.5)

    first = await streamer.get_chunk()
    partial = await streamer.get_chunk()

    assert first.sample_count == 2
    assert partial.sample_count == 1
    assert partial.first_sample_index == 2
    assert streamer._producer_done is not None
    assert streamer._producer_done.is_set()


@pytest.mark.asyncio
async def test_stop_cancels_blocked_read_and_stops_hardware() -> None:
    acquisition = BlockingReadAcquisition()
    streamer = RealtimeEMGStreamer(acquisition, read_timeout=1.0)

    await streamer.start()
    await acquisition.read_started.wait()

    await asyncio.wait_for(
        streamer.stop(timeout_seconds=0.5),
        timeout=1.0,
    )

    assert acquisition.read_cancelled.is_set()
    assert acquisition.stopped
    assert acquisition.stop_calls == 1
    assert not streamer.is_running
    assert streamer._task is None


@pytest.mark.asyncio
async def test_stop_attempts_hardware_stop_even_if_producer_is_slow_to_cancel() -> None:
    acquisition = BlockingReadAcquisition()
    acquisition.delay_cancellation_cleanup = True
    streamer = RealtimeEMGStreamer(acquisition, read_timeout=1.0)

    await streamer.start()
    await acquisition.read_started.wait()

    with pytest.raises(TimeoutError, match="producer task has not terminated"):
        await streamer.stop(timeout_seconds=0.1)

    assert acquisition.read_cancelled.is_set()
    assert acquisition.stopped
    assert acquisition.stop_calls == 1
    assert streamer._task is not None
    assert not streamer._task.done()

    # Release the simulated slow cancellation cleanup and avoid leaking a task.
    acquisition.release_cancel.set()
    await asyncio.wait_for(
        asyncio.gather(streamer._task, return_exceptions=True),
        timeout=1.0,
    )
    streamer._task = None


@pytest.mark.asyncio
async def test_stop_raises_when_hardware_stop_fails() -> None:
    acquisition = StopFailingAcquisition()
    streamer = RealtimeEMGStreamer(acquisition, read_timeout=1.0)

    await streamer.start()
    await acquisition.read_started.wait()

    with pytest.raises(
        RuntimeError,
        match="Failed to stop I24 acquisition",
    ):
        await streamer.stop(timeout_seconds=0.5)

    assert acquisition.read_cancelled.is_set()
    assert acquisition.stop_calls == 1
    assert not streamer.is_running


@pytest.mark.asyncio
async def test_stop_times_out_if_hardware_stop_does_not_return() -> None:
    acquisition = SlowStopAcquisition()
    streamer = RealtimeEMGStreamer(acquisition, read_timeout=1.0)

    await streamer.start()
    await acquisition.read_started.wait()

    with pytest.raises(
        RuntimeError,
        match="Failed to stop I24 acquisition",
    ):
        await streamer.stop(timeout_seconds=0.03)

    assert acquisition.stop_started.is_set()
    assert not streamer.is_running


@pytest.mark.parametrize(
    "timeout_seconds",
    [0, -1, True, math.nan, math.inf, "0.5"],
)
@pytest.mark.asyncio
async def test_stop_rejects_invalid_timeout(timeout_seconds) -> None:
    streamer = RealtimeEMGStreamer(FakeAcquisition())

    with pytest.raises(ValueError, match="timeout_seconds"):
        await streamer.stop(timeout_seconds=timeout_seconds)


@pytest.mark.asyncio
async def test_stop_none_keeps_graceful_shutdown_behavior() -> None:
    acquisition = FakeAcquisition(frame_count=3)
    streamer = RealtimeEMGStreamer(
        acquisition,
        chunk_duration_seconds=0.002,
        read_timeout=0.01,
    )

    await streamer.start()
    await wait_for_frames(streamer, 3)
    await streamer.stop(timeout_seconds=None)

    assert acquisition.stopped
    assert streamer._task is None
    assert not streamer.is_running
