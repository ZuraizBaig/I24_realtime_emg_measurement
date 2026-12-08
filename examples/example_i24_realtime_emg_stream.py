
"""
Example: I24 Real-Time EMG Streaming

Connects to HASOMED I24 and continuously acquires
EMG1 and EMG2 signals.

Features:
    - Continuous asynchronous acquisition
    - Synchronized EMG chunk generation
    - Bounded consumer queue
    - Producer throughput monitoring
    - Dropped chunk detection
    - Sample continuity monitoring
    - Acquisition buffer overflow statistics
    - Graceful hardware cleanup

This example performs RAW EMG streaming only.

No filtering, RMS processing or visualization
is performed.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import time

from science_mode_4 import (
    DeviceI24,
    SerialPortConnection,
)

from science_mode_4.dyscom.ads129x.ads129x_config_register_1 import (
    Ads129xOutputDataRate,
    Ads129xPowerMode,
)

from science_mode_4.dyscom.dyscom_types import (
    DyscomPowerModuleType,
)

from i24_realtime_emg_measurement.acquisition import (
    DyscomBackend,
    I24Acquisition,
    I24AcquisitionConfig,
    I24Channel,
)

from i24_realtime_emg_measurement.streaming import (
    RealtimeEMGStreamer,
)


# =========================================================
# DEFAULT CONFIGURATION
# =========================================================

DEFAULT_BUFFER_SIZE = 20_000

DEFAULT_CHUNK_DURATION_MS = 20.0

DEFAULT_QUEUE_SIZE = 10

DEFAULT_EXPECTED_SAMPLING_RATE = 4000

DEFAULT_REPORT_INTERVAL = 1.0

DEFAULT_READ_TIMEOUT = 1.0


# =========================================================
# MONITOR INITIALIZATION
# =========================================================

def create_monitor(
    initial_sample_index: int = 0,
) -> dict:
    """
    Initialize consumer monitoring statistics.

    Tracks:
        - Consumed chunks
        - Consumed samples
        - Missing sample indices
        - Overlapping sample indices
        - Latest received chunk
    """

    return {
        "chunks_consumed": 0,
        "samples_consumed": 0,
        "sample_gaps": 0,
        "overlapping_samples": 0,
        "expected_next_index": initial_sample_index,
        "latest_chunk": None,
    }


# =========================================================
# CHUNK MONITORING
# =========================================================

def record_chunk(
    chunk,
    monitor: dict,
) -> None:
    """
    Update consumer statistics for each received chunk.

    Detects missing or overlapping sample indices.
    """

    expected_index = monitor["expected_next_index"]

    actual_index = chunk.first_sample_index

    difference = actual_index - expected_index

    if difference > 0:

        monitor["sample_gaps"] += difference

    elif difference < 0:

        monitor["overlapping_samples"] += abs(
            difference
        )

    monitor["expected_next_index"] = (
        chunk.end_sample_index
    )

    monitor["chunks_consumed"] += 1

    monitor["samples_consumed"] += (
        chunk.sample_count
    )

    monitor["latest_chunk"] = chunk


# =========================================================
# SIGNAL RANGE INFORMATION
# =========================================================

def print_channel_range(
    chunk,
    channel: I24Channel,
) -> str:
    """
    Return minimum and maximum values for one channel.
    """

    values = chunk.get_channel(channel)

    if values is None:
        return "Not enabled"

    return (
        f"{values.min():.5f} / "
        f"{values.max():.5f}"
    )


# =========================================================
# PERIODIC STATUS REPORT
# =========================================================

def print_stream_status(
    streamer: RealtimeEMGStreamer,
    monitor: dict,
    session_elapsed: float,
) -> None:
    """
    Display current streaming and acquisition statistics.
    """

    stats = streamer.statistics

    latest = monitor["latest_chunk"]

    print("\n" + "-" * 75)

    print(
        f"Elapsed session time     : "
        f"{session_elapsed:.2f} s"
    )

    print(
        f"Producer runtime         : "
        f"{stats.producer_elapsed_seconds:.2f} s"
    )

    print(
        f"Frames acquired          : "
        f"{stats.frames_acquired}"
    )

    print(
        f"Chunks produced          : "
        f"{stats.chunks_produced}"
    )

    print(
        f"Chunks consumed          : "
        f"{monitor['chunks_consumed']}"
    )

    print(
        f"Chunks dropped           : "
        f"{stats.chunks_dropped}"
    )

    print(
        f"Read timeouts            : "
        f"{stats.read_timeouts}"
    )

    print(
        f"Consumer sample gaps     : "
        f"{monitor['sample_gaps']}"
    )

    print(
        f"Overlapping samples      : "
        f"{monitor['overlapping_samples']}"
    )

    print(
        f"Effective producer rate  : "
        f"{stats.effective_frames_per_second:.2f} frames/s"
    )

    print(
        f"Queue occupancy          : "
        f"{streamer.queue_size}/{streamer.queue_capacity}"
    )

    if latest is not None:

        print(
            f"Latest chunk index       : "
            f"{latest.first_sample_index}"
        )

        print(
            f"Latest chunk samples     : "
            f"{latest.sample_count}"
        )

        print(
            f"EMG1 min/max             : "
            f"{print_channel_range(latest, I24Channel.EMG1)}"
        )

        print(
            f"EMG2 min/max             : "
            f"{print_channel_range(latest, I24Channel.EMG2)}"
        )

    print("-" * 75)


# =========================================================
# STREAM CONSUMER
# =========================================================

async def consume_stream(
    streamer: RealtimeEMGStreamer,
    duration: float,
    report_interval: float,
    monitor: dict,
) -> None:
    """
    Continuously consume incoming EMG chunks.

    Args:
        streamer:
            Active RealtimeEMGStreamer.

        duration:
            Duration in seconds.
            Zero means continuous streaming.

        report_interval:
            Interval between terminal reports.

        monitor:
            Consumer monitoring statistics.
    """

    session_start = time.monotonic()

    deadline = (
        None
        if duration == 0
        else session_start + duration
    )

    next_report = (
        session_start + report_interval
    )

    print("\n" + "=" * 75)
    print("REAL-TIME EMG STREAMING STARTED")
    print("=" * 75)

    print(
        f"Sampling rate          : "
        f"{streamer.sampling_rate_hz} Hz"
    )

    print(
        f"Chunk size             : "
        f"{streamer.chunk_size_samples} samples/channel"
    )

    print(
        f"Nominal chunk duration : "
        f"{streamer.chunk_size_samples / streamer.sampling_rate_hz * 1000:.2f} ms"
    )

    print(
        f"Queue capacity         : "
        f"{streamer.queue_capacity} chunks"
    )

    print("-" * 75)

    if duration == 0:

        print(
            "Continuous acquisition. Press CTRL+C to stop."
        )

    else:

        print(
            f"Acquisition duration: {duration:.2f} seconds."
        )

    # -----------------------------------------------------
    # Consumer loop
    # -----------------------------------------------------

    while True:

        now = time.monotonic()

        # Check duration.
        if deadline is not None:

            remaining = deadline - now

            if remaining <= 0:
                break

            timeout = min(
                0.5,
                remaining,
            )

        else:

            timeout = 0.5

        # -------------------------------------------------
        # Retrieve next chunk
        # -------------------------------------------------

        try:

            chunk = await streamer.get_chunk(
                timeout=timeout
            )

            record_chunk(
                chunk,
                monitor,
            )

        except TimeoutError:

            # No chunk available during this interval.
            # Check the producer status again.
            pass

        except RuntimeError:

            if streamer.error is not None:

                raise RuntimeError(
                    "The EMG streaming producer failed."
                ) from streamer.error

            break

        # -------------------------------------------------
        # Periodic reporting
        # -------------------------------------------------

        now = time.monotonic()

        if now >= next_report:

            print_stream_status(
                streamer=streamer,
                monitor=monitor,
                session_elapsed=now - session_start,
            )

            next_report = (
                now + report_interval
            )


# =========================================================
# FINAL STATISTICS
# =========================================================

def print_final_statistics(
    streamer: RealtimeEMGStreamer,
    acquisition: I24Acquisition,
    monitor: dict,
    sampling_rate: float,
    test_elapsed: float,
) -> None:
    """
    Display final streaming and acquisition statistics.
    """

    stats = streamer.statistics

    buffer = acquisition.buffer

    # -----------------------------------------------------
    # Producer throughput
    # -----------------------------------------------------

    effective_rate = (
        stats.effective_frames_per_second
    )

    throughput_percentage = (
        effective_rate / sampling_rate * 100
        if sampling_rate > 0
        else 0.0
    )

    # -----------------------------------------------------
    # Acquisition history buffer
    # -----------------------------------------------------

    buffer_capacity_seconds = (
        buffer.max_size / sampling_rate
    )

    buffer_retained_seconds = (
        len(buffer) / sampling_rate
    )

    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL EMG STREAMING STATISTICS")
    print("=" * 75)

    print(
        f"Total test elapsed time       : "
        f"{test_elapsed:.3f} seconds"
    )

    print(
        f"Actual producer runtime      : "
        f"{stats.producer_elapsed_seconds:.3f} seconds"
    )

    print(
        f"Device sampling rate         : "
        f"{sampling_rate} Hz"
    )

    print("-" * 75)

    print(
        f"Total frames acquired        : "
        f"{stats.frames_acquired}"
    )

    print(
        f"Effective producer rate      : "
        f"{effective_rate:.2f} frames/s"
    )

    print(
        f"Nominal rate comparison      : "
        f"{throughput_percentage:.2f}%"
    )

    print("-" * 75)

    print(
        f"Total chunks produced        : "
        f"{stats.chunks_produced}"
    )

    print(
        f"Total chunks consumed        : "
        f"{monitor['chunks_consumed']}"
    )

    print(
        f"Total samples consumed       : "
        f"{monitor['samples_consumed']}"
    )

    print(
        f"Dropped streaming chunks     : "
        f"{stats.chunks_dropped}"
    )

    print(
        f"Consumer sample gaps         : "
        f"{monitor['sample_gaps']}"
    )

    print(
        f"Overlapping samples          : "
        f"{monitor['overlapping_samples']}"
    )

    print(
        f"Read timeouts                : "
        f"{stats.read_timeouts}"
    )

    print("-" * 75)

    print(
        f"Acquisition buffer capacity  : "
        f"{buffer.max_size} frames"
    )

    print(
        f"Acquisition buffer occupancy : "
        f"{len(buffer)} frames"
    )

    print(
        f"Maximum history retention    : "
        f"{buffer_capacity_seconds:.2f} seconds"
    )

    print(
        f"Currently retained history   : "
        f"{buffer_retained_seconds:.2f} seconds"
    )

    print(
        f"Overwritten history frames   : "
        f"{buffer.dropped_frames}"
    )

    print("=" * 75)


# =========================================================
# MAIN ACQUISITION AND STREAMING
# =========================================================

async def main(args: argparse.Namespace) -> None:

    connection = None
    backend = None
    acquisition = None
    streamer = None

    measurement_powered_on = False

    stream_start_time = None
    stream_end_time = None

    monitor = None

    sampling_rate = None

    print("=" * 75)
    print("I24 REAL-TIME EMG MEASUREMENT")
    print("=" * 75)

    print(f"COM Port          : {args.com_port}")

    print(f"Duration          : {args.duration} seconds")

    print(f"Chunk duration    : {args.chunk_ms} ms")

    print(f"Queue capacity    : {args.queue_size}")

    print(f"Buffer capacity   : {args.buffer_size}")

    try:

        # -------------------------------------------------
        # 1. Open serial connection
        # -------------------------------------------------

        print("\n[1] Opening serial connection...")

        connection = SerialPortConnection(
            args.com_port
        )

        connection.open()

        print("    Connection opened successfully.")

        # -------------------------------------------------
        # 2. Initialize I24 device
        # -------------------------------------------------

        print("\n[2] Initializing I24 device...")

        device = DeviceI24(connection)

        await device.initialize()

        print("    I24 initialized successfully.")

        # -------------------------------------------------
        # 3. Create Dyscom backend
        # -------------------------------------------------

        print("\n[3] Creating Dyscom backend...")

        dyscom = device.get_layer_dyscom()

        backend = DyscomBackend(dyscom)

        print("    DyscomBackend created.")

        # -------------------------------------------------
        # 4. Power on measurement module
        # -------------------------------------------------

        print("\n[4] Powering measurement module ON...")

        await backend.power_on(
            DyscomPowerModuleType.MEASUREMENT
        )

        measurement_powered_on = True

        print("    Measurement module powered ON.")

        # -------------------------------------------------
        # 5. Configure acquisition
        # -------------------------------------------------

        print("\n[5] Configuring I24 acquisition...")

        config = I24AcquisitionConfig(
            buffer_size=args.buffer_size,

            enabled_channels=(
                I24Channel.EMG1,
                I24Channel.EMG2,
            ),
        )

        # -------------------------------------------------
        # 6. Configure ADS129x
        # -------------------------------------------------

        init_params = config.init_params

        init_params.register_map_ads129x.config_register_1.output_data_rate = (
            Ads129xOutputDataRate.HR_MODE_4_KSPS__LP_MODE_2_KSPS
        )

        init_params.register_map_ads129x.config_register_1.power_mode = (
            Ads129xPowerMode.HIGH_RESOLUTION
        )

        print("    ADS129x configuration applied.")

        # -------------------------------------------------
        # 7. Create acquisition controller
        # -------------------------------------------------

        print("\n[6] Creating acquisition controller...")

        acquisition = I24Acquisition(
            backend=backend,
            config=config,
        )

        print("    I24Acquisition created.")

        # -------------------------------------------------
        # 8. Initialize hardware
        # -------------------------------------------------

        print("\n[7] Initializing acquisition...")

        await acquisition.initialize()

        sampling_rate = (
            acquisition.sampling_info.sampling_rate_hz
        )

        print(
            f"    Device sampling rate: {sampling_rate} Hz"
        )

        print(
            f"    Device frequency enum: {backend.frequency_out}"
        )

        if sampling_rate != args.expected_rate:

            raise RuntimeError(
                f"Expected {args.expected_rate} Hz, "
                f"but I24 reported {sampling_rate} Hz."
            )

        # -------------------------------------------------
        # 9. Initialize monitor
        # -------------------------------------------------

        monitor = create_monitor(
            initial_sample_index=(
                acquisition.sampling_info.number_of_samples
            )
        )

        # -------------------------------------------------
        # 10. Create streamer
        # -------------------------------------------------

        print("\n[8] Creating real-time streamer...")

        streamer = RealtimeEMGStreamer(
            acquisition=acquisition,

            chunk_duration_seconds=(
                args.chunk_ms / 1000.0
            ),

            queue_size=args.queue_size,

            read_timeout=args.read_timeout,
        )

        print(
            f"    Samples per chunk: "
            f"{round(sampling_rate * args.chunk_ms / 1000)}"
        )

        # -------------------------------------------------
        # 11. Start acquisition
        # -------------------------------------------------

        print("\n[9] Starting continuous acquisition...")

        await streamer.start()

        print("    Real-time streaming started.")

        stream_start_time = time.monotonic()

        # -------------------------------------------------
        # 12. Consume chunks
        # -------------------------------------------------

        await consume_stream(
            streamer=streamer,
            duration=args.duration,
            report_interval=args.report_interval,
            monitor=monitor,
        )

        # -------------------------------------------------
        # 13. Stop streaming
        # -------------------------------------------------

        print("\nStopping real-time streaming...")

        await streamer.stop()

        stream_end_time = time.monotonic()

        print("    Streaming stopped.")

        # -------------------------------------------------
        # 14. Drain remaining queued chunks
        # -------------------------------------------------

        # Include any chunks that were still waiting
        # in the queue when the consumer stopped.

        while streamer.queue_size > 0:

            chunk = await streamer.get_chunk(
                timeout=None
            )

            record_chunk(
                chunk,
                monitor,
            )

        # -------------------------------------------------
        # 15. Final statistics
        # -------------------------------------------------

        test_elapsed = (
            stream_end_time - stream_start_time
        )

        print_final_statistics(
            streamer=streamer,
            acquisition=acquisition,
            monitor=monitor,
            sampling_rate=sampling_rate,
            test_elapsed=test_elapsed,
        )

        print("\nI24 REAL-TIME EMG STREAMING COMPLETED")

    except Exception as exc:

        print("\n" + "=" * 75)
        print("I24 REAL-TIME EMG STREAMING FAILED")
        print("=" * 75)

        print(
            f"{type(exc).__name__}: {exc}"
        )

        raise

    finally:

        # -------------------------------------------------
        # 16. Stop streamer/acquisition
        # -------------------------------------------------

        if streamer is not None:

            try:

                await streamer.stop()

            except Exception as exc:

                print(
                    f"Warning during streamer cleanup: {exc}"
                )

        elif (
            acquisition is not None
            and acquisition.is_running
        ):

            try:

                await acquisition.stop()

            except Exception as exc:

                print(
                    f"Warning during acquisition cleanup: {exc}"
                )

        # -------------------------------------------------
        # 17. Power off measurement module
        # -------------------------------------------------

        if backend is not None and measurement_powered_on:

            try:

                print("\nPowering measurement module OFF...")

                await backend.power_off(
                    DyscomPowerModuleType.MEASUREMENT
                )

                print("    Measurement module powered OFF.")

            except Exception as exc:

                print(
                    f"Warning during power-off: {exc}"
                )

        # -------------------------------------------------
        # 18. Close serial connection
        # -------------------------------------------------

        if connection is not None:

            try:

                connection.close()

                print("Serial connection closed.")

            except Exception as exc:

                print(
                    f"Warning while closing connection: {exc}"
                )

        print("I24 cleanup completed.")


# =========================================================
# COMMAND-LINE ARGUMENTS
# =========================================================

def parse_arguments() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Real-time EMG acquisition and streaming "
            "using HASOMED I24."
        )
    )

    parser.add_argument(
        "com_port",
        type=str,
        help="I24 serial COM port, e.g. COM5.",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Duration in seconds. Use 0 for continuous acquisition.",
    )

    parser.add_argument(
        "--chunk-ms",
        type=float,
        default=DEFAULT_CHUNK_DURATION_MS,
        help="Chunk duration in milliseconds.",
    )

    parser.add_argument(
        "--queue-size",
        type=int,
        default=DEFAULT_QUEUE_SIZE,
        help="Maximum number of queued chunks.",
    )

    parser.add_argument(
        "--buffer-size",
        type=int,
        default=DEFAULT_BUFFER_SIZE,
        help="Acquisition history buffer capacity.",
    )

    parser.add_argument(
        "--expected-rate",
        type=int,
        default=DEFAULT_EXPECTED_SAMPLING_RATE,
        help="Expected device sampling frequency.",
    )

    parser.add_argument(
        "--read-timeout",
        type=float,
        default=DEFAULT_READ_TIMEOUT,
        help="Maximum packet retrieval timeout in seconds.",
    )

    parser.add_argument(
        "--report-interval",
        type=float,
        default=DEFAULT_REPORT_INTERVAL,
        help="Interval between status reports in seconds.",
    )

    args = parser.parse_args()

    # -----------------------------------------------------
    # Validate numerical arguments
    # -----------------------------------------------------

    if (
        not math.isfinite(args.duration)
        or args.duration < 0
    ):
        parser.error(
            "Duration must be finite and non-negative."
        )

    if (
        not math.isfinite(args.chunk_ms)
        or args.chunk_ms <= 0
    ):
        parser.error(
            "Chunk duration must be finite and positive."
        )

    if args.queue_size <= 0:
        parser.error(
            "Queue size must be positive."
        )

    if args.buffer_size <= 0:
        parser.error(
            "Buffer size must be positive."
        )

    if args.expected_rate <= 0:
        parser.error(
            "Expected sampling rate must be positive."
        )

    if (
        not math.isfinite(args.read_timeout)
        or args.read_timeout <= 0
    ):
        parser.error(
            "Read timeout must be finite and positive."
        )

    if (
        not math.isfinite(args.report_interval)
        or args.report_interval <= 0
    ):
        parser.error(
            "Report interval must be finite and positive."
        )

    # The streamer calculates chunk size using rounded
    # integer sample counts. Reject configurations that
    # would produce a chunk shorter than one sample.
    if round(
        args.expected_rate * args.chunk_ms / 1000
    ) < 1:
        parser.error(
            "Chunk duration is too short for the expected sampling rate."
        )

    return args


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    arguments = parse_arguments()

    try:

        asyncio.run(
            main(arguments)
        )

    except KeyboardInterrupt:

        print("\nStreaming interrupted by user.")

    except Exception:

        print("\nProgram terminated due to an acquisition error.")

        raise
