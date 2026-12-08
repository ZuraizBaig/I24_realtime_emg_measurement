"""Synthetic, hardware-free stress test for the EMG GUI and DSP pipeline.

This test deliberately uses a worker thread for signal generation and DSP,
then transfers processed chunks through a bounded queue to the Qt GUI thread.
It measures GUI timer jitter, processing time, plot-update time, queue drops,
and Python-tracked memory. No I24 device or COM port is required.

Run from the repository root:
    python examples/example_synthetic_gui_stress_test.py --duration 300
"""

from __future__ import annotations

import argparse
import queue
import statistics
import sys
import threading
import time
import tracemalloc
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication

from i24_realtime_emg_measurement.processing.config import EMGProcessingConfig
from i24_realtime_emg_measurement.processing.pipeline import (
    RealtimeEMGProcessingPipeline,
)
from i24_realtime_emg_measurement.visualization.live_plot import LiveEMGPlot


FS = 4000
CHUNK_SIZE = 80                 # 20 ms at 4000 Hz
CHUNK_PERIOD_SECONDS = CHUNK_SIZE / FS
CHANNELS = ("EMG1", "EMG2")
QUEUE_CAPACITY = 100
GUI_UPDATE_INTERVAL_MS = 50
MAX_GUI_CHUNKS_PER_UPDATE = 10


@dataclass
class EMGChunk:
    """Minimal chunk interface used by the processing pipeline example."""

    data: np.ndarray
    channels: tuple[str, ...]
    sampling_rate_hz: float
    start_sample: int


@dataclass
class Metrics:
    chunks_generated: int = 0
    chunks_displayed: int = 0
    samples_generated: int = 0
    dropped_display_chunks: int = 0
    max_queue_depth: int = 0
    processing_ms: list[float] = field(default_factory=list)
    gui_interval_ms: list[float] = field(default_factory=list)
    gui_update_ms: list[float] = field(default_factory=list)


class SyntheticEMGSource:
    """Generate two deterministic-frequency EMG-like channels with noise."""

    def __init__(self) -> None:
        self.sample_index = 0
        self.rng = np.random.default_rng()

    def generate(self) -> tuple[np.ndarray, int]:
        indices = np.arange(CHUNK_SIZE, dtype=np.float64) + self.sample_index
        t = indices / FS

        activation = 0.3 + 0.7 * (np.sin(2.0 * np.pi * 0.5 * t) > 0)
        emg1 = activation * (
            0.4 * np.sin(2.0 * np.pi * 80.0 * t)
            + 0.2 * np.sin(2.0 * np.pi * 150.0 * t)
            + 0.15 * self.rng.standard_normal(CHUNK_SIZE)
        )
        emg2 = activation * (
            0.35 * np.sin(2.0 * np.pi * 100.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.15 * self.rng.standard_normal(CHUNK_SIZE)
        )

        start_sample = self.sample_index
        self.sample_index += CHUNK_SIZE
        return np.vstack((emg1, emg2)), start_sample


class StressTestPlot(LiveEMGPlot):
    def __init__(self, stop_event: threading.Event) -> None:
        self._stop_event = stop_event
        super().__init__(
            sampling_rate_hz=FS,
            channels=CHANNELS,
            display_seconds=5.0,
            refresh_rate_hz=20.0,
        )
        self.setWindowTitle("Synthetic EMG GUI Stress Test — No I24 Hardware")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming convention
        self._stop_event.set()
        super().closeEvent(event)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def mean_or_zero(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=300.0,
                        help="Test duration in seconds (default: 300)")
    parser.add_argument("--queue-size", type=int, default=QUEUE_CAPACITY,
                        help=f"Display queue capacity (default: {QUEUE_CAPACITY})")
    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.queue_size <= 0:
        parser.error("--queue-size must be positive")

    app = QApplication.instance() or QApplication(sys.argv)
    stop_event = threading.Event()
    worker_finished = threading.Event()
    display_queue: queue.Queue[tuple[np.ndarray, np.ndarray]] = queue.Queue(
        maxsize=args.queue_size
    )
    metrics = Metrics()
    metrics_lock = threading.Lock()
    worker_error: list[str] = []

    config = EMGProcessingConfig(
        bandpass_low_hz=20,
        bandpass_high_hz=450,
        bandpass_order=4,
        notch_enabled=True,
        notch_frequency_hz=50,
        notch_quality_factor=30,
        rectification_enabled=True,
        rms_enabled=True,
        rms_window_ms=50,
    )
    pipeline = RealtimeEMGProcessingPipeline(
        config=config,
        sampling_rate_hz=FS,
        channels=CHANNELS,
    )
    source = SyntheticEMGSource()

    def producer() -> None:
        next_deadline = time.perf_counter()
        try:
            while not stop_event.is_set():
                raw, start_sample = source.generate()
                chunk = EMGChunk(
                    data=raw,
                    channels=CHANNELS,
                    sampling_rate_hz=FS,
                    start_sample=start_sample,
                )

                started = time.perf_counter()
                processed = pipeline.process(chunk)
                processing_ms = (time.perf_counter() - started) * 1000.0

                filtered = np.asarray(processed.filtered, dtype=np.float64)
                rms = np.asarray(processed.rms, dtype=np.float64)
                if filtered.shape != (len(CHANNELS), CHUNK_SIZE):
                    raise RuntimeError(f"Unexpected filtered shape: {filtered.shape}")
                if rms.shape != filtered.shape:
                    raise RuntimeError(f"Unexpected RMS shape: {rms.shape}")
                if not np.all(np.isfinite(filtered)) or not np.all(np.isfinite(rms)):
                    raise RuntimeError("DSP output contains NaN or infinite values")

                item = (
                    np.array(filtered, dtype=np.float64, copy=True),
                    np.array(rms, dtype=np.float64, copy=True),
                )
                try:
                    display_queue.put_nowait(item)
                except queue.Full:
                    try:
                        display_queue.get_nowait()
                        with metrics_lock:
                            metrics.dropped_display_chunks += 1
                    except queue.Empty:
                        pass
                    try:
                        display_queue.put_nowait(item)
                    except queue.Full:
                        with metrics_lock:
                            metrics.dropped_display_chunks += 1

                with metrics_lock:
                    metrics.max_queue_depth = max(
                        metrics.max_queue_depth, display_queue.qsize()
                    )
                    metrics.chunks_generated += 1
                    metrics.samples_generated += CHUNK_SIZE
                    metrics.processing_ms.append(processing_ms)

                next_deadline += CHUNK_PERIOD_SECONDS
                now = time.perf_counter()
                if next_deadline > now:
                    stop_event.wait(next_deadline - now)
                elif now - next_deadline > CHUNK_PERIOD_SECONDS:
                    # Do not try to "catch up" by flooding the display queue.
                    next_deadline = now
        except Exception as exc:  # surfaced on the GUI and in final report
            worker_error.append(f"{type(exc).__name__}: {exc}")
            stop_event.set()
        finally:
            worker_finished.set()

    plot = StressTestPlot(stop_event)
    worker = threading.Thread(target=producer, name="Synthetic-EMG-DSP", daemon=False)

    last_gui_tick: float | None = None
    first_gui_tick_delay_ms = 0.0
    run_started = time.perf_counter()
    cpu_started = time.process_time()
    tracemalloc.start()

    def poll_display_queue() -> None:
        nonlocal last_gui_tick, first_gui_tick_delay_ms
        now = time.perf_counter()
        if last_gui_tick is None:
            # The first callback includes Qt event-loop startup and window
            # exposure; report it separately, not as steady-state jitter.
            first_gui_tick_delay_ms = (now - event_loop_started) * 1000.0
            last_gui_tick = now
        else:
            interval_ms = (now - last_gui_tick) * 1000.0
            last_gui_tick = now
            with metrics_lock:
                metrics.gui_interval_ms.append(interval_ms)

        batch: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(MAX_GUI_CHUNKS_PER_UPDATE):
            try:
                batch.append(display_queue.get_nowait())
            except queue.Empty:
                break

        if batch:
            filtered = np.concatenate([item[0] for item in batch], axis=1)
            rms = np.concatenate([item[1] for item in batch], axis=1)
            started = time.perf_counter()
            plot.update_data(filtered, rms)
            update_ms = (time.perf_counter() - started) * 1000.0
            with metrics_lock:
                metrics.chunks_displayed += len(batch)
                metrics.gui_update_ms.append(update_ms)

        if worker_error:
            plot.status_label.setText(f"Synthetic worker error: {worker_error[0]}")
            plot.close()
        elif worker_finished.is_set() and stop_event.is_set():
            plot.close()

    gui_timer = QTimer(plot)
    gui_timer.setTimerType(Qt.TimerType.PreciseTimer)
    gui_timer.timeout.connect(poll_display_queue)
    gui_timer.start(GUI_UPDATE_INTERVAL_MS)

    # A separate timer closes the window at the requested duration.
    QTimer.singleShot(int(args.duration * 1000), plot.close)

    worker.start()
    plot.show()
    event_loop_started = time.perf_counter()
    print("Synthetic GUI stress test started (no I24 connection).")
    print(f"Duration: {args.duration:.1f} s | GUI poll: {GUI_UPDATE_INTERVAL_MS} ms | "
          f"Plot refresh: 20 Hz | Queue capacity: {args.queue_size}")
    app.exec()

    stop_event.set()
    gui_timer.stop()
    worker.join(timeout=5.0)
    elapsed = time.perf_counter() - run_started
    cpu_seconds = time.process_time() - cpu_started
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if worker.is_alive():
        print("FAIL: synthetic DSP worker did not stop within 5 seconds.")
        return 2

    with metrics_lock:
        snapshot = Metrics(
            chunks_generated=metrics.chunks_generated,
            chunks_displayed=metrics.chunks_displayed,
            samples_generated=metrics.samples_generated,
            dropped_display_chunks=metrics.dropped_display_chunks,
            max_queue_depth=metrics.max_queue_depth,
            processing_ms=list(metrics.processing_ms),
            gui_interval_ms=list(metrics.gui_interval_ms),
            gui_update_ms=list(metrics.gui_update_ms),
        )

    print("\n========== GUI STRESS TEST SUMMARY ==========")
    print(f"Elapsed time:                  {elapsed:.2f} s")
    print(f"Steady-state GUI timer samples: {len(snapshot.gui_interval_ms)}")
    print(f"Chunks generated:              {snapshot.chunks_generated}")
    print(f"Chunks displayed:              {snapshot.chunks_displayed}")
    print(f"Samples generated/channel:     {snapshot.samples_generated}")
    print(f"Display chunks dropped:        {snapshot.dropped_display_chunks}")
    print(f"Maximum observed queue depth:  {snapshot.max_queue_depth} / {args.queue_size}")
    print(f"DSP processing mean/max:       {mean_or_zero(snapshot.processing_ms):.3f} / "
          f"{max(snapshot.processing_ms, default=0.0):.3f} ms/chunk")
    print(f"First GUI timer callback:       {first_gui_tick_delay_ms:.2f} ms (startup; excluded below)")
    print(f"GUI timer interval mean/p95:   {mean_or_zero(snapshot.gui_interval_ms):.2f} / "
          f"{percentile(snapshot.gui_interval_ms, 95):.2f} ms")
    print(f"GUI timer interval max:        {max(snapshot.gui_interval_ms, default=0.0):.2f} ms")
    print(f"plot.update_data mean/max:     {mean_or_zero(snapshot.gui_update_ms):.3f} / "
          f"{max(snapshot.gui_update_ms, default=0.0):.3f} ms")
    print(f"Last plot refresh time:        {plot.last_plot_refresh_ms:.3f} ms")
    print(f"Process CPU time:              {cpu_seconds:.2f} s ({100.0 * cpu_seconds / max(elapsed, 1e-9):.1f}% of one core)")
    print(f"Python-tracked memory current: {current_mem / (1024 ** 2):.2f} MiB")
    print(f"Python-tracked memory peak:    {peak_mem / (1024 ** 2):.2f} MiB")
    print(f"Worker shutdown:               {'PASS' if not worker.is_alive() else 'FAIL'}")

    if worker_error:
        print(f"Worker error:                  {worker_error[0]}")
        return 1
    if snapshot.chunks_generated == 0 or snapshot.chunks_displayed == 0:
        print("RESULT: FAIL — no chunks were generated or displayed.")
        return 1

    print("RESULT: PASS — synthetic GUI/DSP stress test completed.")
    print("Note: this validates the GUI + DSP thread/queue path, not I24 hardware acquisition.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
