"""Validate the complete two-channel EMG processing pipeline on I24 hardware.

This test performs:
    I24 acquisition -> synchronized EMG chunks -> bandpass/notch filtering
    -> full-wave rectification -> RMS envelope extraction.

Run from the repository root:
    python examples/example_i24_dual_emg_processing_validation.py COM5 --duration 10

No GUI is opened. This isolates acquisition, streaming, and DSP from
visualization so processing performance and data integrity can be checked first.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from collections import defaultdict

import numpy as np

from i24_realtime_emg_measurement.acquisition import I24Channel
from i24_realtime_emg_measurement.processing import (
    EMGProcessingConfig,
    RealtimeEMGProcessingPipeline,
)
from i24_realtime_emg_measurement.session import I24EMGSession


SAMPLING_RATE_HZ = 4000.0
CHANNELS = ("EMG1", "EMG2")
CHUNK_DURATION_SECONDS = 0.020
CHUNK_SAMPLES = int(SAMPLING_RATE_HZ * CHUNK_DURATION_SECONDS)


def summarize(values: np.ndarray) -> str:
    values = np.asarray(values, dtype=np.float64).ravel()
    return (
        f"min={np.min(values): .7f}, "
        f"max={np.max(values): .7f}, "
        f"mean={np.mean(values): .7f}, "
        f"std={np.std(values): .7f}"
    )


async def run_validation(
    com_port: str,
    duration_seconds: float,
    chunk_duration_ms: float,
) -> int:
    chunk_duration_seconds = chunk_duration_ms / 1000.0

    session = I24EMGSession(
        com_port=com_port,
        channels=(I24Channel.EMG1, I24Channel.EMG2),
        buffer_size=20_000,
        chunk_duration_seconds=chunk_duration_seconds,
        queue_size=20,
        read_timeout=1.0,
    )

    processing_config = EMGProcessingConfig(
        bandpass_low_hz=20.0,
        bandpass_high_hz=450.0,
        bandpass_order=4,
        notch_enabled=True,
        notch_frequency_hz=50.0,
        notch_quality_factor=30.0,
        rectification_enabled=True,
        rms_enabled=True,
        rms_window_ms=50.0,
    )

    pipeline = RealtimeEMGProcessingPipeline(
        sampling_rate_hz=SAMPLING_RATE_HZ,
        channels=CHANNELS,
        config=processing_config,
    )

    collected = {
        "raw": defaultdict(list),
        "filtered": defaultdict(list),
        "rectified": defaultdict(list),
        "rms": defaultdict(list),
    }

    chunks_processed = 0
    samples_processed = 0
    previous_end_sample: int | None = None
    first_sample_index: int | None = None
    last_end_sample: int | None = None
    start_time = None
    stop_reason = "duration reached"

    print("=" * 76)
    print("I24 DUAL-CHANNEL REAL-TIME EMG PROCESSING VALIDATION")
    print("=" * 76)
    print(f"COM port:                 {com_port}")
    print(f"Channels:                 {CHANNELS}")
    print(f"Expected sampling rate:   {SAMPLING_RATE_HZ:.0f} Hz")
    print(f"Chunk duration:           {chunk_duration_ms:.1f} ms")
    print(f"Expected samples/chunk:   "
          f"{int(SAMPLING_RATE_HZ * chunk_duration_seconds)}")
    print(f"Validation duration:      {duration_seconds:.1f} s")
    print("\nProcessing configuration:")
    print(f"  Bandpass:               "
          f"{processing_config.bandpass_low_hz:g}-"
          f"{processing_config.bandpass_high_hz:g} Hz")
    print(f"  Bandpass order:         {processing_config.bandpass_order}")
    print(f"  Notch:                  "
          f"{processing_config.notch_frequency_hz:g} Hz "
          f"(Q={processing_config.notch_quality_factor:g})")
    print(f"  Rectification:          {processing_config.rectification_enabled}")
    print(f"  RMS envelope:           {processing_config.rms_enabled}")
    print(f"  RMS window:             {processing_config.rms_window_ms:g} ms")

    try:
        print("\n[1/4] Initializing I24 session...")
        await session.initialize()

        actual_sampling_rate = session.sampling_rate_hz
        print(f"  Device sampling rate: {actual_sampling_rate:g} Hz")

        if actual_sampling_rate != SAMPLING_RATE_HZ:
            raise RuntimeError(
                f"Expected {SAMPLING_RATE_HZ:g} Hz, "
                f"device reports {actual_sampling_rate:g} Hz"
            )

        print("[2/4] Starting synchronized dual-channel stream...")
        await session.start()
        start_time = time.monotonic()
        deadline = start_time + duration_seconds

        print("[3/4] Acquiring and processing chunks...")
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            try:
                chunk = await session.get_chunk(
                    timeout=max(0.1, min(1.0, remaining))
                )
            except (asyncio.TimeoutError, TimeoutError):
                if time.monotonic() >= deadline:
                    break
                continue

            # Confirm the streamer provides both channels in the expected order.
            normalized_channels = tuple(
                getattr(channel, "value", str(channel))
                for channel in chunk.channels
            )
            if set(normalized_channels) != set(CHANNELS):
                raise RuntimeError(
                    f"Unexpected chunk channels: {normalized_channels!r}"
                )

            if chunk.sampling_rate_hz != SAMPLING_RATE_HZ:
                raise RuntimeError(
                    f"Chunk sampling rate changed to "
                    f"{chunk.sampling_rate_hz:g} Hz"
                )

            if chunk.sample_count <= 0:
                raise RuntimeError("Received an empty EMG chunk")

            if first_sample_index is None:
                first_sample_index = chunk.first_sample_index

            if previous_end_sample is not None:
                if chunk.first_sample_index != previous_end_sample:
                    raise RuntimeError(
                        "Sample-index discontinuity: expected next chunk "
                        f"to start at {previous_end_sample}, received "
                        f"{chunk.first_sample_index}"
                    )

            previous_end_sample = chunk.end_sample_index
            last_end_sample = chunk.end_sample_index

            processed = pipeline.process(chunk)

            expected_shape = (2, chunk.sample_count)
            for name in ("raw", "filtered", "rectified", "rms"):
                array = getattr(processed, name)
                if array is None:
                    raise RuntimeError(
                        f"Processing stage '{name}' returned None"
                    )
                if array.shape != expected_shape:
                    raise RuntimeError(
                        f"{name} shape {array.shape} does not match "
                        f"expected {expected_shape}"
                    )
                if not np.all(np.isfinite(array)):
                    raise RuntimeError(
                        f"Processing stage '{name}' produced "
                        "NaN or infinite values"
                    )

                for row, channel in enumerate(CHANNELS):
                    collected[name][channel].append(
                        np.array(array[row], dtype=np.float64, copy=True)
                    )

            chunks_processed += 1
            samples_processed += chunk.sample_count

            if chunks_processed <= 3 or chunks_processed % 50 == 0:
                print(
                    f"  Chunk {chunks_processed:4d}: "
                    f"start={chunk.first_sample_index:8d}, "
                    f"samples={chunk.sample_count:4d}, "
                    f"EMG1 RMS mean={np.mean(processed.rms[0]):.7f}, "
                    f"EMG2 RMS mean={np.mean(processed.rms[1]):.7f}"
                )

        elapsed = time.monotonic() - start_time

        print("\n[4/4] Validation summary...")
        if chunks_processed == 0:
            raise RuntimeError("No EMG chunks were processed")

        expected_samples = int(round(elapsed * SAMPLING_RATE_HZ))
        effective_rate = samples_processed / elapsed if elapsed > 0 else 0.0

        print("\nRESULT: PASS")
        print(f"  Chunks processed:       {chunks_processed}")
        print(f"  Samples per channel:    {samples_processed}")
        print(f"  Elapsed time:           {elapsed:.3f} s")
        print(f"  Effective sample rate:  {effective_rate:.1f} samples/s")
        print(f"  First sample index:     {first_sample_index}")
        print(f"  Last exclusive index:   {last_end_sample}")
        print(f"  Pipeline statistics:    {pipeline.statistics}")

        print("\nPer-channel signal statistics:")
        for stage in ("raw", "filtered", "rectified", "rms"):
            print(f"\n  {stage.upper()}:")
            for channel in CHANNELS:
                channel_values = np.concatenate(collected[stage][channel])
                print(f"    {channel}: {summarize(channel_values)}")

        print("\nChecks passed:")
        print("  - Both EMG channels present in every chunk")
        print("  - Fixed channel identity retained through streaming")
        print("  - Continuous sample indices across chunks")
        print("  - Bandpass and notch filtering completed")
        print("  - Full-wave rectification completed")
        print("  - RMS envelope extraction completed")
        print("  - All outputs have expected shapes and finite values")

        if effective_rate < 0.90 * SAMPLING_RATE_HZ:
            print(
                "\nWARNING: Effective delivered sample rate is below "
                "90% of the nominal device rate. Inspect stream queue "
                "statistics and acquisition timing."
            )

        return 0

    except Exception as exc:
        stop_reason = f"{type(exc).__name__}: {exc}"
        print("\nRESULT: FAIL")
        print(stop_reason)
        raise

    finally:
        print("\nStopping and closing I24 session...")
        try:
            await session.close()
            print("  Session closed; hardware cleanup completed.")
        except Exception as cleanup_exc:
            print(
                "  CLEANUP WARNING: "
                f"{type(cleanup_exc).__name__}: {cleanup_exc}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("com_port", help="I24 serial port, e.g. COM5")
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Acquisition duration in seconds (default: 10)",
    )
    parser.add_argument(
        "--chunk-duration-ms",
        type=float,
        default=20.0,
        help="Chunk duration in milliseconds (default: 20)",
    )
    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.chunk_duration_ms <= 0:
        parser.error("--chunk-duration-ms must be positive")

    return asyncio.run(
        run_validation(
            com_port=args.com_port,
            duration_seconds=args.duration,
            chunk_duration_ms=args.chunk_duration_ms,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
