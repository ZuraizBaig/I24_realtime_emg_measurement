
"""
Tests: I24 Real-Time EMG Streaming Engine

Tests:
    - Streamer initialization
    - Acquisition lifecycle
    - Chunk generation
    - Partial chunk flushing
    - EMG1/EMG2 synchronization
    - Queue overflow behavior
    - Producer statistics
    - Throughput calculation
    - Consumer timeout handling
    - Producer termination handling
    - Configuration validation
"""

import asyncio

from types import SimpleNamespace

import numpy as np
import pytest

from i24_realtime_emg_measurement.acquisition.models import (
    I24Channel,
    ChannelSample,
    EMGFrame,
)

from i24_realtime_emg_measurement.streaming.stream_runner import (
    RealtimeEMGStreamer,
    StreamStatistics,
)


# =========================================================
# FAKE ACQUISITION
# =========================================================

class FakeAcquisition:
    """
    Simulated I24 acquisition controller.

    Generates synchronized EMG1 and EMG2 frames
    without requiring physical hardware.
    """

    def __init__(
        self,
        frame_count=5,
        sampling_rate=1000,
        enabled_channels=None,
    ):

        self.is_initialized = True

        self.is_running = False

        self.sampling_info = SimpleNamespace(
            sampling_rate_hz=sampling_rate,
            number_of_samples=0,
        )

        self.config = SimpleNamespace(
            enabled_channels=(
                enabled_channels
                if enabled_channels is not None
                else (
                    I24Channel.EMG1,
                    I24Channel.EMG2,
                )
            )
        )

        self.frame_count = frame_count

        self.index = 0

        self.started = False

        self.stopped = False

    async def start(self):

        self.started = True

        self.is_running = True

    async def stop(self):

        self.stopped = True

        self.is_running = False

    async def read_frame(
        self,
        timeout=1.0,
    ):
        """
        Generate one simulated EMG acquisition frame.

        After the requested frame count is reached,
        simulate a packet read timeout.
        """

        if self.index >= self.frame_count:

            await asyncio.sleep(timeout)

            raise TimeoutError(
                "No more simulated frames."
            )

        await asyncio.sleep(0)

        value = float(self.index)

        samples = []

        channel_definitions = (
            (I24Channel.EMG1, 2, 1.0),
            (I24Channel.EMG2, 3, 2.0),
        )

        for channel, packet_index, multiplier in (
            channel_definitions
        ):

            if channel in self.config.enabled_channels:

                samples.append(
                    ChannelSample(
                        channel=channel,
                        value=value * multiplier,
                        packet_index=packet_index,
                    )
                )

        frame = EMGFrame(
            samples=tuple(samples),
            time_offset=self.index,
        )

        self.index += 1

        self.sampling_info.number_of_samples += 1

        return frame


# =========================================================
# TEST UTILITIES
# =========================================================

async def wait_for_frames(
    runner,
    target,
):
    """
    Wait until the producer acquires the requested
    number of frames.

    A timeout prevents tests from hanging indefinitely.
    """

    for _ in range(200):

        if runner.statistics.frames_acquired >= target:
            return

        await asyncio.sleep(0.001)

    pytest.fail(
        f"Expected {target} frames, but received "
        f"{runner.statistics.frames_acquired}."
    )


# =========================================================
# FIXTURES
# =========================================================

@pytest.fixture
def acquisition():

    return FakeAcquisition(
        frame_count=5,
        sampling_rate=1000,
    )


@pytest.fixture
def runner(acquisition):

    return RealtimeEMGStreamer(
        acquisition=acquisition,
        chunk_duration_seconds=0.002,
        queue_size=10,
        read_timeout=0.02,
    )


# =========================================================
# INITIALIZATION TESTS
# =========================================================

def test_chunk_size(runner):

    assert runner.chunk_size_samples is None


def test_initial_streaming_statistics(runner):

    stats = runner.statistics

    assert isinstance(stats, StreamStatistics)

    assert stats.frames_acquired == 0

    assert stats.chunks_produced == 0

    assert stats.chunks_dropped == 0

    assert stats.read_timeouts == 0

    assert stats.producer_elapsed_seconds == 0

    assert stats.effective_frames_per_second == 0


def test_queue_capacity(runner):

    assert runner.queue_capacity == 10


# =========================================================
# LIFECYCLE TESTS
# =========================================================

@pytest.mark.asyncio
async def test_start_requires_initialization(acquisition):

    acquisition.is_initialized = False

    runner = RealtimeEMGStreamer(
        acquisition
    )

    with pytest.raises(RuntimeError):

        await runner.start()


@pytest.mark.asyncio
async def test_start_acquisition(
    runner,
    acquisition,
):

    await runner.start()

    assert runner.is_running

    assert acquisition.started

    assert runner.sampling_rate_hz == 1000

    assert runner.chunk_size_samples == 2

    await runner.stop()


@pytest.mark.asyncio
async def test_stop_idempotent(
    runner,
    acquisition,
):

    await runner.start()

    await wait_for_frames(runner, 5)

    await runner.stop()

    await runner.stop()

    assert acquisition.stopped

    assert not runner.is_running


@pytest.mark.asyncio
async def test_start_twice_not_allowed(runner):

    await runner.start()

    with pytest.raises(RuntimeError):

        await runner.start()

    await runner.stop()


# =========================================================
# CHUNK GENERATION TESTS
# =========================================================

@pytest.mark.asyncio
async def test_chunks_and_partial_chunk(
    runner,
    acquisition,
):

    await runner.start()

    await wait_for_frames(runner, 5)

    await runner.stop()

    chunks = []

    for _ in range(3):

        chunks.append(
            await runner.get_chunk()
        )

    # Five frames with two samples per chunk.
    # The final chunk contains one sample.

    assert [
        chunk.sample_count
        for chunk in chunks
    ] == [2, 2, 1]

    assert [
        chunk.first_sample_index
        for chunk in chunks
    ] == [0, 2, 4]

    assert acquisition.stopped


@pytest.mark.asyncio
async def test_chunk_channel_values(runner):

    await runner.start()

    await wait_for_frames(runner, 5)

    await runner.stop()

    first_chunk = await runner.get_chunk()

    assert np.array_equal(
        first_chunk.emg1,
        np.array([0.0, 1.0]),
    )

    assert np.array_equal(
        first_chunk.emg2,
        np.array([0.0, 2.0]),
    )


@pytest.mark.asyncio
async def test_chunk_duration(runner):

    await runner.start()

    await wait_for_frames(runner, 5)

    await runner.stop()

    first_chunk = await runner.get_chunk()

    assert first_chunk.duration_seconds == pytest.approx(
        0.002
    )


@pytest.mark.asyncio
async def test_statistics(runner):

    await runner.start()

    await wait_for_frames(runner, 5)

    await runner.stop()

    stats = runner.statistics

    assert stats.frames_acquired == 5

    assert stats.chunks_produced == 3

    assert stats.chunks_dropped == 0


@pytest.mark.asyncio
async def test_single_channel_stream():

    acquisition = FakeAcquisition(
        frame_count=4,
        sampling_rate=1000,
        enabled_channels=(
            I24Channel.EMG1,
        ),
    )

    runner = RealtimeEMGStreamer(
        acquisition=acquisition,
        chunk_duration_seconds=0.002,
        read_timeout=0.02,
    )

    await runner.start()

    await wait_for_frames(runner, 4)

    await runner.stop()

    chunk = await runner.get_chunk()

    assert chunk.emg1 is not None

    assert chunk.emg2 is None

    assert chunk.sample_count == 2


# =========================================================
# QUEUE OVERFLOW TESTS
# =========================================================

@pytest.mark.asyncio
async def test_queue_overflow_drops_oldest():

    acquisition = FakeAcquisition(
        frame_count=8,
        sampling_rate=1000,
    )

    runner = RealtimeEMGStreamer(
        acquisition=acquisition,
        chunk_duration_seconds=0.002,
        queue_size=1,
        read_timeout=0.02,
    )

    await runner.start()

    await wait_for_frames(runner, 8)

    await runner.stop()

    stats = runner.statistics

    # Eight frames produce four complete chunks.
    assert stats.chunks_produced == 4

    # Queue capacity is one.
    # Three older chunks are discarded.
    assert stats.chunks_dropped == 3

    assert runner.queue_size == 1

    latest_chunk = await runner.get_chunk()

    assert latest_chunk.first_sample_index == 6


# =========================================================
# PRODUCER PERFORMANCE TESTS
# =========================================================

@pytest.mark.asyncio
async def test_producer_runtime_statistics(runner):

    await runner.start()

    await wait_for_frames(runner, 5)

    await runner.stop()

    stats = runner.statistics

    assert stats.producer_elapsed_seconds > 0

    assert stats.effective_frames_per_second > 0

    expected_rate = (
        stats.frames_acquired
        / stats.producer_elapsed_seconds
    )

    assert stats.effective_frames_per_second == pytest.approx(
        expected_rate
    )


@pytest.mark.asyncio
async def test_producer_runtime_stops_changing(runner):

    await runner.start()

    await wait_for_frames(runner, 5)

    await runner.stop()

    first_runtime = (
        runner.statistics.producer_elapsed_seconds
    )

    await asyncio.sleep(0.02)

    second_runtime = (
        runner.statistics.producer_elapsed_seconds
    )

    assert second_runtime == first_runtime


# =========================================================
# CONSUMER TESTS
# =========================================================

@pytest.mark.asyncio
async def test_get_chunk_timeout():

    acquisition = FakeAcquisition(
        frame_count=0,
    )

    runner = RealtimeEMGStreamer(
        acquisition,
        read_timeout=0.05,
    )

    await runner.start()

    with pytest.raises(TimeoutError):

        await runner.get_chunk(
            timeout=0.001
        )

    await runner.stop()


@pytest.mark.asyncio
async def test_get_chunk_after_stream_stops(runner):

    await runner.start()

    await wait_for_frames(runner, 5)

    await runner.stop()

    # Drain all available chunks.
    while runner.queue_size:

        await runner.get_chunk()

    with pytest.raises(RuntimeError):

        await runner.get_chunk()


@pytest.mark.asyncio
async def test_waiting_consumer_wakes_on_stop():

    acquisition = FakeAcquisition(
        frame_count=0,
    )

    runner = RealtimeEMGStreamer(
        acquisition,
        read_timeout=0.05,
    )

    await runner.start()

    waiting_consumer = asyncio.create_task(
        runner.get_chunk(timeout=None)
    )

    await asyncio.sleep(0.001)

    await runner.stop()

    with pytest.raises(RuntimeError):

        await waiting_consumer


@pytest.mark.asyncio
async def test_chunk_after_stop_remains_available(runner):

    await runner.start()

    await wait_for_frames(runner, 5)

    await runner.stop()

    # The final partial chunk should remain accessible.
    chunks = []

    while runner.queue_size:

        chunks.append(
            await runner.get_chunk()
        )

    assert len(chunks) == 3

    assert chunks[-1].sample_count == 1


# =========================================================
# INPUT VALIDATION TESTS
# =========================================================

@pytest.mark.parametrize(
    "duration",
    [0, -1, float("nan"), True],
)
def test_invalid_chunk_duration(
    acquisition,
    duration,
):

    with pytest.raises(ValueError):

        RealtimeEMGStreamer(
            acquisition,
            chunk_duration_seconds=duration,
        )


@pytest.mark.parametrize(
    "queue_size",
    [0, -1, 1.5, True],
)
def test_invalid_queue_size(
    acquisition,
    queue_size,
):

    with pytest.raises(ValueError):

        RealtimeEMGStreamer(
            acquisition,
            queue_size=queue_size,
        )


@pytest.mark.parametrize(
    "timeout",
    [0, -1, float("nan"), True],
)
def test_invalid_read_timeout(
    acquisition,
    timeout,
):

    with pytest.raises(ValueError):

        RealtimeEMGStreamer(
            acquisition,
            read_timeout=timeout,
        )
