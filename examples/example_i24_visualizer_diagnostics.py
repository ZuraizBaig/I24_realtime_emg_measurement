"""Instrumented real-I24 visualizer test.

Runs the production I24EMGVisualizer and records timing/queue metrics without
changing the production acquisition, processing, or GUI implementation.

Usage:
    python examples/example_i24_visualizer_diagnostics.py COM5 --duration 60
    python examples/example_i24_visualizer_diagnostics.py COM5 --duration 300
    python examples/example_i24_visualizer_diagnostics.py COM5 --channels EMG1
"""

from __future__ import annotations

import argparse
import math
import statistics
import threading
import time
from typing import Callable

from i24_realtime_emg_measurement.visualization.realtime_visualizer import (
    I24EMGVisualizer,
)


class Diagnostics:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.gui_intervals_ms: list[float] = []
        self.gui_callback_ms: list[float] = []
        self.plot_refresh_ms: list[float] = []
        self.update_data_ms: list[float] = []
        self.dsp_ms: list[float] = []
        self.get_chunk_wait_ms: list[float] = []
        self.session_start_ms: list[float] = []
        self.session_close_ms: list[float] = []
        self.queue_depth_max = 0
        self.stream_queue_depth_max = 0
        self.chunks_received = 0
        self.sample_gaps = 0
        self.out_of_order_chunks = 0
        self.expected_next_sample: int | None = None
        self.shutdown_requested_at: float | None = None
        self.worker_finished_at: float | None = None

    def append(self, name: str, value: float) -> None:
        with self.lock:
            getattr(self, name).append(float(value))

    def observe_queue(self, depth: int) -> None:
        with self.lock:
            self.queue_depth_max = max(self.queue_depth_max, int(depth))

    def observe_stream_queue(self, depth: int) -> None:
        with self.lock:
            self.stream_queue_depth_max = max(
                self.stream_queue_depth_max, int(depth)
            )

    def observe_chunk(self, chunk) -> None:
        with self.lock:
            self.chunks_received += 1
            start = int(chunk.first_sample_index)
            count = int(chunk.sample_count)
            if self.expected_next_sample is not None:
                if start > self.expected_next_sample:
                    self.sample_gaps += start - self.expected_next_sample
                elif start < self.expected_next_sample:
                    self.out_of_order_chunks += 1
            self.expected_next_sample = start + count


def _summary(values: list[float]) -> str:
    if not values:
        return "n/a"
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    return (
        f"mean/p95/max = {statistics.fmean(values):.3f} / "
        f"{p95:.3f} / {max(values):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure responsiveness of the production I24 EMG visualizer."
    )
    parser.add_argument("com_port", nargs="?", default="COM5")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--channels", default="EMG1,EMG2")
    parser.add_argument("--gui-update-ms", type=int, default=50)
    args = parser.parse_args()

    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a finite positive number.")
    if args.gui_update_ms <= 0:
        parser.error("--gui-update-ms must be positive.")

    channels = tuple(
        item.strip().upper()
        for item in args.channels.split(",")
        if item.strip()
    )
    if not channels:
        parser.error("Select at least one channel.")

    diagnostics = Diagnostics()

    visualizer = I24EMGVisualizer(
        com_port=args.com_port,
        channels=channels,
        gui_update_interval_ms=args.gui_update_ms,
        display_queue_size=100,
        max_gui_chunks_per_update=10,
    )

    # Instrument the existing DSP call. Processing remains in the normal
    # I24 worker thread.
    original_process: Callable = visualizer.pipeline.process

    def measured_process(chunk):
        started = time.perf_counter()
        try:
            return original_process(chunk)
        finally:
            diagnostics.append(
                "dsp_ms", (time.perf_counter() - started) * 1000.0
            )

    visualizer.pipeline.process = measured_process

    # Instrument session startup, chunk retrieval and cleanup without
    # changing their behavior.
    original_start = visualizer.session.start
    original_get_chunk = visualizer.session.get_chunk
    original_close = visualizer.session.close

    async def measured_start():
        started = time.perf_counter()
        try:
            return await original_start()
        finally:
            diagnostics.append(
                "session_start_ms", (time.perf_counter() - started) * 1000.0
            )

    async def measured_get_chunk(timeout=1.0):
        started = time.perf_counter()
        try:
            chunk = await original_get_chunk(timeout=timeout)
            if chunk is not None:
                diagnostics.observe_chunk(chunk)
            streamer = visualizer.session.streamer
            if streamer is not None:
                diagnostics.observe_stream_queue(streamer.queue_size)
            return chunk
        finally:
            diagnostics.append(
                "get_chunk_wait_ms",
                (time.perf_counter() - started) * 1000.0,
            )

    async def measured_close():
        started = time.perf_counter()
        try:
            return await original_close()
        finally:
            diagnostics.append(
                "session_close_ms", (time.perf_counter() - started) * 1000.0
            )

    visualizer.session.start = measured_start
    visualizer.session.get_chunk = measured_get_chunk
    visualizer.session.close = measured_close

    # Instrument the GUI timer callback and request window closure after the
    # selected duration. This uses the same closeEvent path as clicking X.
    original_poll = visualizer._poll_worker_data
    started_at = time.monotonic()
    previous_poll_at: float | None = None
    duration_close_requested = False

    def measured_poll():
        nonlocal previous_poll_at, duration_close_requested

        callback_started = time.perf_counter()
        now = time.monotonic()

        if previous_poll_at is not None:
            diagnostics.append(
                "gui_intervals_ms",
                (now - previous_poll_at) * 1000.0,
            )
        previous_poll_at = now

        diagnostics.observe_queue(visualizer._display_queue.qsize())

        if (
            not duration_close_requested
            and now - started_at >= args.duration
            and visualizer.window is not None
            and not visualizer.stop_event.is_set()
        ):
            duration_close_requested = True
            print(
                f"\nRequested normal window shutdown after "
                f"{args.duration:.1f} seconds."
            )
            visualizer.window.close()

        try:
            return original_poll()
        finally:
            diagnostics.append(
                "gui_callback_ms",
                (time.perf_counter() - callback_started) * 1000.0,
            )
            if visualizer.window is not None:
                diagnostics.append(
                    "plot_refresh_ms",
                    visualizer.window.last_plot_refresh_ms,
                )
                diagnostics.append(
                    "update_data_ms",
                    visualizer.window.last_update_data_ms,
                )
            if visualizer.stop_event.is_set():
                with diagnostics.lock:
                    if diagnostics.shutdown_requested_at is None:
                        diagnostics.shutdown_requested_at = time.monotonic()
            if visualizer.worker_finished.is_set():
                with diagnostics.lock:
                    if diagnostics.worker_finished_at is None:
                        diagnostics.worker_finished_at = time.monotonic()

    visualizer._poll_worker_data = measured_poll

    print("=" * 66)
    print("I24 REAL-HARDWARE VISUALIZER DIAGNOSTICS")
    print(f"COM port:             {args.com_port}")
    print(f"Channels:             {', '.join(channels)}")
    print(f"Target duration:      {args.duration:.1f} s")
    print(f"GUI polling interval: {args.gui_update_ms} ms")
    print("Close the window manually to test the same shutdown path.")
    print("=" * 66)

    run_started = time.monotonic()
    try:
        visualizer.run()
    except KeyboardInterrupt:
        print("\nKeyboardInterrupt: requesting shutdown.")
        visualizer.stop()
    finally:
        elapsed = time.monotonic() - run_started

    streamer = visualizer.session.streamer
    stream_stats = streamer.statistics if streamer is not None else None

    with diagnostics.lock:
        gui_intervals = list(diagnostics.gui_intervals_ms)
        gui_callbacks = list(diagnostics.gui_callback_ms)
        plot_refresh = list(diagnostics.plot_refresh_ms)
        update_data = list(diagnostics.update_data_ms)
        dsp = list(diagnostics.dsp_ms)
        get_wait = list(diagnostics.get_chunk_wait_ms)
        start_times = list(diagnostics.session_start_ms)
        close_times = list(diagnostics.session_close_ms)
        max_display_queue = diagnostics.queue_depth_max
        max_stream_queue = diagnostics.stream_queue_depth_max
        chunks_received = diagnostics.chunks_received
        sample_gaps = diagnostics.sample_gaps
        out_of_order = diagnostics.out_of_order_chunks
        shutdown_requested_at = diagnostics.shutdown_requested_at
        worker_finished_at = diagnostics.worker_finished_at

    print("\n" + "=" * 66)
    print("I24 VISUALIZER DIAGNOSTICS SUMMARY")
    print("=" * 66)
    print(f"Elapsed runtime:                 {elapsed:.2f} s")
    print(f"Session start:                   {_summary(start_times)} ms")
    print(f"Chunks received by visualizer:   {chunks_received}")
    print(f"Missing sample indices:          {sample_gaps}")
    print(f"Out-of-order chunks:              {out_of_order}")
    print(f"Maximum display queue depth:      {max_display_queue} / 100")
    print(f"Maximum stream queue depth:       {max_stream_queue}")
    print(f"DSP processing:                   {_summary(dsp)} ms/chunk")
    print(f"get_chunk await:                  {_summary(get_wait)} ms")
    print(f"GUI timer interval:               {_summary(gui_intervals)} ms")
    print(f"GUI callback execution:           {_summary(gui_callbacks)} ms")
    print(f"plot refresh:                     {_summary(plot_refresh)} ms")
    print(f"update_data:                      {_summary(update_data)} ms")
    print(f"Session close:                    {_summary(close_times)} ms")

    if stream_stats is not None:
        print("\nSTREAMER STATISTICS")
        print(f"Frames acquired:                  {stream_stats.frames_acquired}")
        print(f"Chunks produced:                  {stream_stats.chunks_produced}")
        print(f"Chunks dropped by streamer:       {stream_stats.chunks_dropped}")
        print(f"Read timeouts:                    {stream_stats.read_timeouts}")
        print(
            "Effective acquisition rate:       "
            f"{stream_stats.effective_frames_per_second:.1f} frames/s"
        )

    if shutdown_requested_at is not None and worker_finished_at is not None:
        print(
            "Shutdown request -> worker done: "
            f"{(worker_finished_at - shutdown_requested_at):.3f} s"
        )
    else:
        print("Shutdown request -> worker done: n/a")

    worker_alive = (
        visualizer._worker_thread is not None
        and visualizer._worker_thread.is_alive()
    )
    print(f"Worker thread alive after run:    {worker_alive}")
    print("=" * 66)

    if worker_alive:
        print("RESULT: WARNING — worker thread did not finish before run() returned.")
    elif sample_gaps or out_of_order:
        print("RESULT: CHECK — sample continuity problems were observed.")
    elif stream_stats and stream_stats.read_timeouts:
        print("RESULT: CHECK — acquisition read timeouts were observed.")
    else:
        print("RESULT: COMPLETED — inspect timing metrics and confirm signal quality.")


if __name__ == "__main__":
    main()
