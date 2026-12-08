
"""
I24 Real-Time EMG Measurement
Real-Time Streaming Engine

Continuously reads I24 EMG frames, groups them into
synchronized chunks and delivers them through a bounded
asynchronous queue.

Features:
    - Independent asynchronous acquisition producer
    - Configurable chunk duration
    - Synchronized EMG channel chunks
    - Bounded producer-consumer queue
    - Drop-oldest queue policy
    - Partial chunk flushing on shutdown
    - Producer runtime measurement
    - Effective frame-rate calculation
    - Read-timeout monitoring
    - Graceful producer shutdown
"""

from __future__ import annotations

import asyncio
import math
import time

from dataclasses import dataclass

from ..acquisition.models import I24Channel
from .data_models import EMGChunk
import numpy as np


# =========================================================
# STREAM STATISTICS
# =========================================================

@dataclass(frozen=True)
class StreamStatistics:
    """
    Immutable snapshot of streaming performance statistics.

    All counters describe the current streaming session.
    """

    frames_acquired: int = 0

    chunks_produced: int = 0

    chunks_dropped: int = 0

    read_timeouts: int = 0

    producer_elapsed_seconds: float = 0.0

    effective_frames_per_second: float = 0.0


# =========================================================
# REAL-TIME EMG STREAMER
# =========================================================

class RealtimeEMGStreamer:
    """
    Real-time EMG streaming engine.

    Responsibilities:
        - Manage acquisition start and stop.
        - Continuously retrieve I24 EMG frames.
        - Group frames into synchronized chunks.
        - Maintain sequential sample indices.
        - Timestamp chunks using a monotonic clock.
        - Deliver chunks through a bounded async queue.
        - Monitor dropped chunks and read timeouts.
        - Measure producer runtime and throughput.

    Queue policy:
        If the consumer queue is full, the oldest
        queued chunk is discarded and the newest
        chunk is retained.

    The streamer owns the acquisition lifecycle after
    start() has been called.
    """

    def __init__(
        self,
        acquisition,
        chunk_duration_seconds: float = 0.020,
        queue_size: int = 10,
        read_timeout: float = 1.0,
    ) -> None:

        # -------------------------------------------------
        # Validate chunk duration
        # -------------------------------------------------

        if (
            isinstance(chunk_duration_seconds, bool)
            or not isinstance(
                chunk_duration_seconds,
                (int, float),
            )
            or not math.isfinite(chunk_duration_seconds)
            or chunk_duration_seconds <= 0
        ):
            raise ValueError(
                "chunk_duration_seconds must be "
                "a finite positive number."
            )

        # -------------------------------------------------
        # Validate queue capacity
        # -------------------------------------------------

        if (
            isinstance(queue_size, bool)
            or not isinstance(queue_size, int)
            or queue_size <= 0
        ):
            raise ValueError(
                "queue_size must be a positive integer."
            )

        # -------------------------------------------------
        # Validate packet read timeout
        # -------------------------------------------------

        if (
            isinstance(read_timeout, bool)
            or not isinstance(read_timeout, (int, float))
            or not math.isfinite(read_timeout)
            or read_timeout <= 0
        ):
            raise ValueError(
                "read_timeout must be a finite positive number."
            )

        self._acquisition = acquisition

        self._chunk_duration = float(
            chunk_duration_seconds
        )

        self._queue_capacity = queue_size

        self._read_timeout = float(read_timeout)

        # -------------------------------------------------
        # Asynchronous components
        # -------------------------------------------------

        self._queue: asyncio.Queue[EMGChunk] = (
            asyncio.Queue(maxsize=queue_size)
        )

        self._task: asyncio.Task | None = None

        self._stop_event: asyncio.Event | None = None

        # Signals producer termination to waiting consumers.
        self._producer_done: asyncio.Event | None = None

        # -------------------------------------------------
        # Runtime state
        # -------------------------------------------------

        self._running = False

        self._error: Exception | None = None

        self._sampling_rate_hz: float | None = None

        self._chunk_size_samples: int | None = None

        self._next_sample_index = 0

        # -------------------------------------------------
        # Producer timing
        # -------------------------------------------------

        self._producer_started_at: float | None = None

        self._producer_stopped_at: float | None = None

        # -------------------------------------------------
        # Streaming statistics
        # -------------------------------------------------

        self._frames_acquired = 0

        self._chunks_produced = 0

        self._chunks_dropped = 0

        self._read_timeouts = 0

    # =====================================================
    # LIFECYCLE
    # =====================================================

    async def start(self) -> None:
        """
        Start continuous I24 EMG streaming.

        The I24 acquisition controller must already
        be initialized.

        This method starts hardware acquisition and
        launches the independent producer task.

        Raises:
            RuntimeError:
                If acquisition is not initialized or
                this streaming session has already started.
        """

        if self._task is not None:
            raise RuntimeError(
                "Streamer has already been started. "
                "Call stop() before restarting."
            )

        if not self._acquisition.is_initialized:
            raise RuntimeError(
                "I24 acquisition must be initialized "
                "before starting the streamer."
            )

        # -------------------------------------------------
        # Obtain device sampling frequency
        # -------------------------------------------------

        sampling_rate = float(
            self._acquisition.sampling_info.sampling_rate_hz
        )

        if (
            not math.isfinite(sampling_rate)
            or sampling_rate <= 0
        ):
            raise ValueError(
                "Invalid device sampling frequency."
            )

        self._sampling_rate_hz = sampling_rate

        # -------------------------------------------------
        # Calculate samples per chunk
        # -------------------------------------------------

        self._chunk_size_samples = max(
            1,
            int(
                round(
                    self._chunk_duration * sampling_rate
                )
            ),
        )

        # -------------------------------------------------
        # Continue existing sample numbering
        # -------------------------------------------------

        self._next_sample_index = (
            self._acquisition.sampling_info.number_of_samples
        )

        # -------------------------------------------------
        # Reset session statistics
        # -------------------------------------------------

        self._frames_acquired = 0

        self._chunks_produced = 0

        self._chunks_dropped = 0

        self._read_timeouts = 0

        self._error = None

        self._producer_started_at = None

        self._producer_stopped_at = None

        # -------------------------------------------------
        # Create fresh asynchronous components
        # -------------------------------------------------

        self._queue = asyncio.Queue(
            maxsize=self._queue_capacity
        )

        self._stop_event = asyncio.Event()

        self._producer_done = asyncio.Event()

        # -------------------------------------------------
        # Start hardware acquisition
        # -------------------------------------------------

        await self._acquisition.start()

        self._running = True

        # Start producer timing after acquisition starts.
        self._producer_started_at = time.monotonic()

        # -------------------------------------------------
        # Launch producer task
        # -------------------------------------------------

        self._task = asyncio.create_task(
            self._run(),
            name="I24-EMG-Streaming-Producer",
        )

    async def stop(
        self,
        timeout_seconds: float | None = 2.0,
    ) -> None:
        """Stop the producer and physical acquisition safely.

        The producer receives a brief opportunity to stop normally and
        flush its final partial chunk. If it is blocked in a read, it is
        cancelled, after which stopping the hardware is attempted
        independently. All waits are bounded unless ``timeout_seconds``
        is ``None``.

        Calling this method repeatedly is safe.
        """

        if timeout_seconds is not None:
            if (
                isinstance(timeout_seconds, bool)
                or not isinstance(timeout_seconds, (int, float))
                or not math.isfinite(timeout_seconds)
                or timeout_seconds <= 0
            ):
                raise ValueError(
                    "timeout_seconds must be a finite positive number or None."
                )

        task = self._task

        # Nothing was started; do not call acquisition.stop() on a device
        # that this streamer never started.
        if task is None and not self._acquisition.is_running:
            self._running = False
            return

        if self._stop_event is not None:
            self._stop_event.set()

        producer_error: BaseException | None = None
        hardware_error: BaseException | None = None
        producer_timed_out = False

        # Give the producer an opportunity to leave read_frame() normally.
        if task is not None and not task.done():
            if timeout_seconds is None:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    producer_error = exc
            else:
                grace_period = min(0.25, timeout_seconds / 2.0)
                done, _ = await asyncio.wait(
                    {task},
                    timeout=grace_period,
                )
                if not done:
                    task.cancel()

        # Stop physical acquisition regardless of whether producer
        # cancellation/cleanup has completed.
        try:
            if self._acquisition.is_running:
                stop_operation = self._acquisition.stop()
                if timeout_seconds is None:
                    await stop_operation
                else:
                    await asyncio.wait_for(
                        stop_operation,
                        timeout=timeout_seconds,
                    )
        except BaseException as exc:
            hardware_error = exc

        # Allow cancelled producer cleanup (including partial-chunk flush)
        # to complete. Do not lose the task reference if it remains alive.
        if task is not None and not task.done():
            if timeout_seconds is None:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    if producer_error is None:
                        producer_error = exc
            else:
                done, _ = await asyncio.wait(
                    {task},
                    timeout=min(0.25, timeout_seconds),
                )
                producer_timed_out = not bool(done)

        if task is not None and task.done():
            try:
                task.result()
            except asyncio.CancelledError:
                # Cancellation is an expected shutdown path.
                pass
            except Exception as exc:
                if producer_error is None:
                    producer_error = exc
            finally:
                self._task = None

        self._running = False

        if hardware_error is not None:
            raise RuntimeError(
                "Failed to stop I24 acquisition: "
                f"{hardware_error}"
            ) from hardware_error

        if producer_timed_out:
            raise TimeoutError(
                "Timed out: producer task has not terminated after cancellation; "
                "hardware stop was attempted, but producer cleanup "
                "has not finished."
            )

        if producer_error is not None:
            raise RuntimeError(
                "EMG streaming producer failed during shutdown: "
                f"{producer_error}"
            ) from producer_error

    # =====================================================
    # STREAMING PRODUCER
    # =====================================================

    async def _run(self) -> None:
        """
        Continuously retrieve acquisition frames and
        construct synchronized EMG chunks.
        """

        channels = tuple(
            self._acquisition.config.enabled_channels
        )

        pending = {
            channel: []
            for channel in channels
        }

        pending_count = 0

        chunk_first_sample_index = (
            self._next_sample_index
        )

        chunk_timestamp = 0.0

        try:

            if not channels:
                raise RuntimeError(
                    "No EMG channels are enabled."
                )

            while not self._stop_event.is_set():

                # -----------------------------------------
                # Read one EMG frame
                # -----------------------------------------

                try:

                    frame = await self._acquisition.read_frame(
                        timeout=self._read_timeout
                    )

                except TimeoutError:

                    # A timeout caused by shutdown is not
                    # counted as an acquisition timeout.
                    if self._stop_event.is_set():
                        break

                    self._read_timeouts += 1

                    continue

                # -----------------------------------------
                # Initialize metadata for a new chunk
                # -----------------------------------------

                if pending_count == 0:

                    chunk_first_sample_index = (
                        self._next_sample_index
                    )

                    chunk_timestamp = time.monotonic()

                # -----------------------------------------
                # Extract synchronized channel samples
                # -----------------------------------------

                for channel in channels:

                    sample = frame.get_channel(
                        channel
                    )

                    if sample is None:

                        raise RuntimeError(
                            f"Missing {channel.value} sample "
                            "in acquired EMG frame."
                        )

                    pending[channel].append(
                        float(sample.value)
                    )

                # -----------------------------------------
                # Update counters
                # -----------------------------------------

                self._frames_acquired += 1

                self._next_sample_index += 1

                pending_count += 1

                # -----------------------------------------
                # Emit completed chunk
                # -----------------------------------------

                if pending_count >= self._chunk_size_samples:

                    self._emit_chunk(
                        pending=pending,
                        sample_count=pending_count,
                        first_sample_index=(
                        chunk_first_sample_index
                        ),
                        timestamp=chunk_timestamp,
                    )

                    pending = {
                        channel: []
                        for channel in channels
                    }

                    pending_count = 0

    # IMPORTANT:
    # Yield control to the asyncio event loop.
    # This allows the processing consumer to retrieve
    # and process the newly emitted EMG chunk.
                    await asyncio.sleep(0)

        except Exception as exc:

            # Store producer errors for the consumer.
            # Do not leave an unhandled background task exception.
            self._error = exc

        finally:

            # ---------------------------------------------
            # Flush the final partial chunk
            # ---------------------------------------------

            try:

                if pending_count > 0:

                    self._emit_chunk(
                        pending=pending,
                        sample_count=pending_count,
                        first_sample_index=(
                            chunk_first_sample_index
                        ),
                        timestamp=chunk_timestamp,
                    )

            except Exception as exc:

                if self._error is None:
                    self._error = exc

            finally:

                # -----------------------------------------
                # Record producer termination time
                # -----------------------------------------

                self._running = False

                self._producer_stopped_at = (
                    time.monotonic()
                )

                # Wake waiting consumers.
                if self._producer_done is not None:
                    self._producer_done.set()

    # =====================================================
    # CHUNK CONSTRUCTION AND QUEUE DELIVERY
    # =====================================================

    def _emit_chunk(
        self,
        pending: dict[I24Channel, list[float]],
        sample_count: int,
        first_sample_index: int,
        timestamp: float,
    ) -> None:
        """
        Convert accumulated samples into an EMGChunk
        and place it into the bounded queue.

        If the queue is full, its oldest chunk is removed.
        """

        if self._sampling_rate_hz is None:
            raise RuntimeError(
                "Sampling rate is unavailable."
            )

        # ---------------------------------------------
        # Convert lists into NumPy arrays
        # ---------------------------------------------

        channel_data = {

            channel: np.asarray(
                values,
                dtype=np.float64,
            )

            for channel, values in pending.items()

        }

        chunk = EMGChunk(
            channel_data=channel_data,
            sampling_rate_hz=self._sampling_rate_hz,
            first_sample_index=first_sample_index,
            timestamp_monotonic=timestamp,
        )

        if chunk.sample_count != sample_count:
            raise RuntimeError(
                "Constructed chunk has an unexpected sample count."
            )

        self._chunks_produced += 1

        # ---------------------------------------------
        # Drop oldest chunk if queue is full
        # ---------------------------------------------

        if self._queue.full():

            try:

                self._queue.get_nowait()

                self._chunks_dropped += 1

            except asyncio.QueueEmpty:
                pass

        self._queue.put_nowait(chunk)

    # =====================================================
    # ASYNCHRONOUS CONSUMER INTERFACE
    # =====================================================

    async def get_chunk(
        self,
        timeout: float | None = 1.0,
    ) -> EMGChunk:
        """
        Retrieve the next available EMG chunk.

        This method is intended for the processing
        pipeline and visualization consumer.

        It also detects producer termination and errors.

        Args:
            timeout:
                Maximum waiting time in seconds.
                None means wait until a chunk arrives
                or the producer terminates.

        Returns:
            EMGChunk

        Raises:
            ValueError:
                If the timeout is invalid.

            TimeoutError:
                If no chunk arrives within the timeout.

            RuntimeError:
                If streaming has stopped or failed
                and no chunks remain.
        """

        # -------------------------------------------------
        # Validate timeout
        # -------------------------------------------------

        if timeout is not None:

            if (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout)
                or timeout <= 0
            ):
                raise ValueError(
                    "timeout must be a finite positive "
                    "number or None."
                )

        # -------------------------------------------------
        # Immediately return available chunks
        # -------------------------------------------------

        try:

            return self._queue.get_nowait()

        except asyncio.QueueEmpty:
            pass

        # -------------------------------------------------
        # Validate streaming session
        # -------------------------------------------------

        if self._producer_done is None:

            raise RuntimeError(
                "Streamer has not been started."
            )

        if self._producer_done.is_set():

            self._raise_stream_ended()

        # -------------------------------------------------
        # Wait for either a chunk or producer termination
        # -------------------------------------------------

        queue_task = asyncio.create_task(
            self._queue.get()
        )

        done_task = asyncio.create_task(
            self._producer_done.wait()
        )

        try:

            completed, _ = await asyncio.wait(
                (queue_task, done_task),
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )

            # ---------------------------------------------
            # Chunk arrived
            # ---------------------------------------------

            if queue_task in completed:

                return queue_task.result()

            # ---------------------------------------------
            # Producer terminated
            # ---------------------------------------------

            if done_task in completed:

                # Allow any remaining queued chunks to
                # be consumed before reporting termination.
                try:

                    return self._queue.get_nowait()

                except asyncio.QueueEmpty:

                    self._raise_stream_ended()

            # ---------------------------------------------
            # Consumer timeout
            # ---------------------------------------------

            raise TimeoutError(
                f"No EMG chunk received within "
                f"{timeout:.3f} seconds."
            )

        finally:

            # Cancel whichever waiter is still pending.
            for task in (queue_task, done_task):

                if not task.done():
                    task.cancel()

            # Ensure cancelled waiters are cleaned up.
            await asyncio.gather(
                queue_task,
                done_task,
                return_exceptions=True,
            )

    def _raise_stream_ended(self) -> None:
        """
        Raise an informative exception when the producer
        terminates and no chunks remain.
        """

        if self._error is not None:

            raise RuntimeError(
                "Real-time EMG streaming failed."
            ) from self._error

        raise RuntimeError(
            "Streamer has stopped and no chunks remain."
        )

    # =====================================================
    # STREAMING STATUS
    # =====================================================

    @property
    def is_running(self) -> bool:
        """Return the current producer state."""

        return self._running

    @property
    def sampling_rate_hz(self) -> float | None:
        """Return the device-reported sampling rate."""

        return self._sampling_rate_hz

    @property
    def chunk_size_samples(self) -> int | None:
        """Return samples per channel in a full chunk."""

        return self._chunk_size_samples

    @property
    def queue_size(self) -> int:
        """Return the number of currently queued chunks."""

        return self._queue.qsize()

    @property
    def queue_capacity(self) -> int:
        """Return the maximum number of queued chunks."""

        return self._queue.maxsize

    @property
    def statistics(self) -> StreamStatistics:
        """
        Return an immutable snapshot of streaming statistics.

        Producer runtime starts immediately after successful
        hardware acquisition startup and ends after the final
        partial chunk has been flushed.
        """

        elapsed = 0.0

        if self._producer_started_at is not None:

            end_time = (
                self._producer_stopped_at
                if self._producer_stopped_at is not None
                else time.monotonic()
            )

            elapsed = max(
                0.0,
                end_time - self._producer_started_at,
            )

        effective_rate = (
            self._frames_acquired / elapsed
            if elapsed > 0
            else 0.0
        )

        return StreamStatistics(
            frames_acquired=self._frames_acquired,
            chunks_produced=self._chunks_produced,
            chunks_dropped=self._chunks_dropped,
            read_timeouts=self._read_timeouts,
            producer_elapsed_seconds=elapsed,
            effective_frames_per_second=effective_rate,
        )

    @property
    def error(self) -> Exception | None:
        """Return the last producer error, if any."""

        return self._error
