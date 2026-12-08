"""Optimized real-time EMG plotting using PySide6 and PyQtGraph.

The display uses fixed-capacity circular buffers and explicit min/max
 downsampling. Acquisition and DSP must not call this class directly from a
 worker thread: update_data() is intended to run on the Qt GUI thread.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Tuple

import numpy as np
import pyqtgraph as pg

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QLabel, QMainWindow, QVBoxLayout, QWidget


class LiveEMGPlot(QMainWindow):
    """Display filtered EMG and RMS envelopes with bounded rendering work."""

    def __init__(
        self,
        sampling_rate_hz: float = 4000.0,
        channels: tuple[str, ...] = ("EMG1", "EMG2"),
        display_seconds: float = 5.0,
        refresh_rate_hz: float = 20.0,
        max_plot_points: int = 1600,
        y_range_update_interval_seconds: float = 1.0,
    ) -> None:
        super().__init__()

        if not math.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError("Sampling rate must be finite and positive.")
        if not channels:
            raise ValueError("At least one channel is required.")
        if not math.isfinite(display_seconds) or display_seconds <= 0:
            raise ValueError("Display duration must be finite and positive.")
        if not math.isfinite(refresh_rate_hz) or refresh_rate_hz <= 0:
            raise ValueError("Refresh rate must be finite and positive.")
        if (
            isinstance(max_plot_points, bool)
            or not isinstance(max_plot_points, int)
            or max_plot_points < 100
        ):
            raise ValueError("max_plot_points must be an integer >= 100.")
        if (
            not math.isfinite(y_range_update_interval_seconds)
            or y_range_update_interval_seconds <= 0
        ):
            raise ValueError(
                "y_range_update_interval_seconds must be finite and positive."
            )

        self.sampling_rate_hz = float(sampling_rate_hz)
        self.channels = tuple(channels)
        self.display_seconds = float(display_seconds)
        self.refresh_rate_hz = float(refresh_rate_hz)
        self.max_plot_points = int(max_plot_points)
        self.y_range_update_interval_seconds = float(
            y_range_update_interval_seconds
        )

        self.display_samples = max(
            1, int(round(self.sampling_rate_hz * self.display_seconds))
        )

        # Fixed-size display buffers. The buffers themselves are never replaced.
        self._filtered_buffers: Dict[str, np.ndarray] = {
            channel: np.zeros(self.display_samples, dtype=np.float64)
            for channel in self.channels
        }
        self._rms_buffers: Dict[str, np.ndarray] = {
            channel: np.zeros(self.display_samples, dtype=np.float64)
            for channel in self.channels
        }

        # Ring-buffer metadata. _oldest_index points to the oldest valid sample.
        self._oldest_index = 0
        self._valid_samples = 0
        self._samples_received = 0
        self._data_dirty = False

        # Preserve the fixed time-axis object for the lifetime of the plot.
        # The newest sample is at t=0; the oldest full-window sample is
        # -(display_samples - 1) / sampling_rate_hz.
        self._time_axis = (
            np.arange(self.display_samples, dtype=np.float64)
            - (self.display_samples - 1)
        ) / self.sampling_rate_hz

        # Scratch arrays are used only when the ring buffer wraps.
        self._filtered_linear: Dict[str, np.ndarray] = {
            channel: np.empty(self.display_samples, dtype=np.float64)
            for channel in self.channels
        }
        self._rms_linear: Dict[str, np.ndarray] = {
            channel: np.empty(self.display_samples, dtype=np.float64)
            for channel in self.channels
        }

        # At most max_plot_points values are submitted to each curve.
        self._max_buckets = max(1, self.max_plot_points // 2)
        self._max_bucket_width = max(
            1, int(math.ceil(self.display_samples / self._max_buckets))
        )
        work_capacity = self.display_samples + self._max_bucket_width

        self._plot_x: Dict[Tuple[str, str], np.ndarray] = {}
        self._plot_y: Dict[Tuple[str, str], np.ndarray] = {}
        self._downsample_work: Dict[Tuple[str, str], np.ndarray] = {}
        self._plot_indices: Dict[Tuple[str, str], np.ndarray] = {}
        self._plot_lengths: Dict[Tuple[str, str], int] = {}

        for channel in self.channels:
            for signal_name in ("filtered", "rms"):
                key = (channel, signal_name)
                self._plot_x[key] = np.empty(
                    self.max_plot_points, dtype=np.float64
                )
                self._plot_y[key] = np.empty(
                    self.max_plot_points, dtype=np.float64
                )
                self._downsample_work[key] = np.empty(
                    work_capacity, dtype=np.float64
                )
                self._plot_indices[key] = np.empty(
                    self.max_plot_points, dtype=np.int64
                )
                self._plot_lengths[key] = 0

        self._filtered_curves = {}
        self._rms_curves = {}
        self.filtered_plots = {}
        self.rms_plots = {}

        self.last_plot_refresh_ms = 0.0
        self.last_update_data_ms = 0.0
        self._last_status_update = 0.0
        self._last_y_range_update = 0.0

        self.setWindowTitle("Real-Time EMG Monitor")
        self.resize(1200, 900)
        self._build_ui()

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._refresh_plots)
        self.timer.start(max(1, round(1000.0 / self.refresh_rate_hz)))

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central_widget = QWidget(self)
        layout = QVBoxLayout(central_widget)

        self.status_label = QLabel("Waiting for EMG data...", central_widget)
        layout.addWidget(self.status_label)

        self.graphics = pg.GraphicsLayoutWidget()
        layout.addWidget(self.graphics)

        for channel_index, channel in enumerate(self.channels):
            filtered_plot = self.graphics.addPlot(
                row=channel_index * 2,
                col=0,
                title=f"{channel} — Filtered EMG",
            )
            filtered_plot.setLabel("left", "Amplitude")
            filtered_plot.setLabel("bottom", "Time", units="s")
            filtered_plot.showGrid(x=True, y=True, alpha=0.25)
            filtered_plot.setXRange(
                -self.display_seconds, 0.0, padding=0.0
            )
            filtered_plot.enableAutoRange(axis="x", enable=False)
            filtered_plot.enableAutoRange(axis="y", enable=False)
            filtered_plot.setDownsampling(auto=False)
            # Let PyQtGraph clip drawing to the visible plot region.
            # Our own min/max downsampling still preserves EMG peaks.
            filtered_plot.setClipToView(True)
            filtered_plot.setYRange(-1.0, 1.0, padding=0.0)

            filtered_curve = filtered_plot.plot(
                pen=pg.mkPen(width=1.0), antialias=False
            )

            rms_plot = self.graphics.addPlot(
                row=channel_index * 2 + 1,
                col=0,
                title=f"{channel} — RMS Envelope",
            )
            rms_plot.setLabel("left", "RMS Amplitude")
            rms_plot.setLabel("bottom", "Time", units="s")
            rms_plot.showGrid(x=True, y=True, alpha=0.25)
            rms_plot.setXRange(
                -self.display_seconds, 0.0, padding=0.0
            )
            rms_plot.enableAutoRange(axis="x", enable=False)
            rms_plot.enableAutoRange(axis="y", enable=False)
            rms_plot.setDownsampling(auto=False)
            rms_plot.setClipToView(True)
            rms_plot.setYRange(0.0, 1.0, padding=0.0)

            rms_curve = rms_plot.plot(
                pen=pg.mkPen(width=1.5), antialias=False
            )

            self.filtered_plots[channel] = filtered_plot
            self.rms_plots[channel] = rms_plot
            self._filtered_curves[channel] = filtered_curve
            self._rms_curves[channel] = rms_curve

        self.setCentralWidget(central_widget)

    # ------------------------------------------------------------------
    # Ring-buffer operations
    # ------------------------------------------------------------------

    @staticmethod
    def _write_ring(
        buffer: np.ndarray,
        data: np.ndarray,
        oldest_index: int,
        valid_samples: int,
    ) -> tuple[int, int]:
        """Append data to a fixed-size ring and return new (oldest, valid)."""
        capacity = int(buffer.size)
        n_samples = int(data.size)

        if n_samples == 0:
            return oldest_index, valid_samples

        if n_samples >= capacity:
            np.copyto(buffer, data[-capacity:])
            return 0, capacity

        # Keep the first short batch at the end of the array. This preserves
        # the established buffer-tail convention used by existing tests.
        if valid_samples == 0:
            start = capacity - n_samples
            new_oldest = start
        else:
            start = (oldest_index + valid_samples) % capacity
            overflow = max(0, valid_samples + n_samples - capacity)
            new_oldest = (oldest_index + overflow) % capacity

        first_count = min(n_samples, capacity - start)
        buffer[start:start + first_count] = data[:first_count]
        remaining = n_samples - first_count
        if remaining:
            buffer[:remaining] = data[first_count:]

        new_valid = min(capacity, valid_samples + n_samples)
        return new_oldest, new_valid

    def _chronological_view(
        self,
        buffer: np.ndarray,
        scratch: np.ndarray,
    ) -> np.ndarray:
        """Return the valid ring contents in oldest-to-newest order."""
        count = self._valid_samples
        if count == 0:
            return buffer[:0]

        start = self._oldest_index
        first_count = min(count, buffer.size - start)

        if first_count == count:
            return buffer[start:start + count]

        scratch[:first_count] = buffer[start:]
        remaining = count - first_count
        scratch[first_count:count] = buffer[:remaining]
        return scratch[:count]

    @staticmethod
    def _append_to_buffer(buffer: np.ndarray, data: np.ndarray) -> None:
        """Legacy chronological append helper retained for compatibility."""
        data = np.asarray(data, dtype=np.float64)
        if buffer.ndim != 1:
            raise ValueError("Buffer must be one-dimensional.")
        if data.ndim != 1:
            raise ValueError("Incoming data must be one-dimensional.")
        if data.size == 0:
            return

        capacity = buffer.size
        if data.size >= capacity:
            buffer[:] = data[-capacity:]
            return

        shift = data.size
        buffer[:-shift] = buffer[shift:]
        buffer[-shift:] = data

    # ------------------------------------------------------------------
    # Data input
    # ------------------------------------------------------------------

    def update_data(self, filtered: np.ndarray, rms: np.ndarray) -> None:
        """Append one batch of filtered/RMS samples. Call from GUI thread."""
        started = time.perf_counter()

        filtered = np.asarray(filtered, dtype=np.float64)
        rms = np.asarray(rms, dtype=np.float64)

        if filtered.ndim != 2 or rms.ndim != 2:
            raise ValueError("Signals must be 2D arrays.")
        if filtered.shape != rms.shape:
            raise ValueError("Filtered and RMS shapes must match.")
        if filtered.shape[0] != len(self.channels):
            raise ValueError("Signal channel count is incorrect.")
        if filtered.shape[1] == 0:
            return
        if not np.all(np.isfinite(filtered)):
            raise ValueError("Filtered data contains invalid values.")
        if not np.all(np.isfinite(rms)):
            raise ValueError("RMS data contains invalid values.")

        n_samples = int(filtered.shape[1])
        next_oldest = self._oldest_index
        next_valid = self._valid_samples

        for channel_index, channel in enumerate(self.channels):
            next_oldest, next_valid = self._write_ring(
                self._filtered_buffers[channel],
                filtered[channel_index],
                self._oldest_index,
                self._valid_samples,
            )
            # Both buffers have the same capacity and receive equal-length
            # data, so the ring metadata is identical for the RMS channel.
            self._write_ring(
                self._rms_buffers[channel],
                rms[channel_index],
                self._oldest_index,
                self._valid_samples,
            )

        self._oldest_index = next_oldest
        self._valid_samples = next_valid
        self._samples_received += n_samples
        self._data_dirty = True
        self.last_update_data_ms = (
            time.perf_counter() - started
        ) * 1000.0

    # ------------------------------------------------------------------
    # Peak-preserving min/max downsampling
    # ------------------------------------------------------------------

    def _prepare_plot_data(
        self,
        values: np.ndarray,
        key: Tuple[str, str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Prepare chronological points, preserving each bucket's extrema."""
        n_samples = int(values.size)
        if n_samples == 0:
            self._plot_lengths[key] = 0
            return self._plot_x[key][:0], self._plot_y[key][:0]

        x = self._plot_x[key]
        y = self._plot_y[key]
        time_values = self._time_axis[-n_samples:]

        if n_samples <= self.max_plot_points:
            np.copyto(x[:n_samples], time_values)
            np.copyto(y[:n_samples], values)
            self._plot_lengths[key] = n_samples
            return x[:n_samples], y[:n_samples]

        bucket_width = int(
            math.ceil(n_samples / self._max_buckets)
        )
        bucket_count = int(
            math.ceil(n_samples / bucket_width)
        )
        padded_size = bucket_count * bucket_width

        work = self._downsample_work[key]
        work[:n_samples] = values
        if padded_size > n_samples:
            work[n_samples:padded_size] = values[-1]

        matrix = work[:padded_size].reshape(
            bucket_count, bucket_width
        )
        min_offsets = np.argmin(matrix, axis=1)
        max_offsets = np.argmax(matrix, axis=1)
        bases = np.arange(bucket_count, dtype=np.int64) * bucket_width

        output_count = 2 * bucket_count
        indices = self._plot_indices[key][:output_count]
        min_indices = bases + min_offsets
        max_indices = bases + max_offsets
        indices[0::2] = np.minimum(min_indices, max_indices)
        indices[1::2] = np.maximum(min_indices, max_indices)
        np.minimum(indices, n_samples - 1, out=indices)

        np.take(time_values, indices, out=x[:output_count])
        np.take(values, indices, out=y[:output_count])
        self._plot_lengths[key] = output_count
        return x[:output_count], y[:output_count]

    # ------------------------------------------------------------------
    # Axis and rendering
    # ------------------------------------------------------------------

    @staticmethod
    def _update_y_range(plot, values: np.ndarray, include_zero: bool) -> None:
        if values.size == 0:
            return

        low = float(np.min(values))
        high = float(np.max(values))
        if include_zero:
            low = min(0.0, low)

        span = high - low
        if span < 1e-12:
            scale = max(abs(low), abs(high), 1.0)
            span = 0.1 * scale

        padding = 0.08 * span
        plot.setYRange(low - padding, high + padding, padding=0.0)

    def _refresh_plots(self) -> None:
        """Submit only bounded, downsampled arrays to the four plot curves."""
        if not self._data_dirty:
            return

        started = time.perf_counter()

        for channel in self.channels:
            filtered_values = self._chronological_view(
                self._filtered_buffers[channel],
                self._filtered_linear[channel],
            )
            rms_values = self._chronological_view(
                self._rms_buffers[channel],
                self._rms_linear[channel],
            )

            filtered_x, filtered_y = self._prepare_plot_data(
                filtered_values, (channel, "filtered")
            )
            rms_x, rms_y = self._prepare_plot_data(
                rms_values, (channel, "rms")
            )

            self._filtered_curves[channel].setData(
                filtered_x, filtered_y
            )
            self._rms_curves[channel].setData(
                rms_x, rms_y
            )

        self.last_plot_refresh_ms = (
            time.perf_counter() - started
        ) * 1000.0
        self._data_dirty = False

        now = time.monotonic()
        if (
            now - self._last_y_range_update
            >= self.y_range_update_interval_seconds
        ):
            for channel in self.channels:
                filtered_key = (channel, "filtered")
                rms_key = (channel, "rms")
                self._update_y_range(
                    self.filtered_plots[channel],
                    self._plot_y[filtered_key][
                        :self._plot_lengths[filtered_key]
                    ],
                    include_zero=False,
                )
                self._update_y_range(
                    self.rms_plots[channel],
                    self._plot_y[rms_key][
                        :self._plot_lengths[rms_key]
                    ],
                    include_zero=True,
                )
            self._last_y_range_update = now

        if now - self._last_status_update >= 1.0:
            duration = self._samples_received / self.sampling_rate_hz
            self.status_label.setText(
                f"Samples received: {self._samples_received:,} | "
                f"Stream duration: {duration:.2f} s | "
                f"Plot refresh: {self.last_plot_refresh_ms:.2f} ms | "
                f"Data update: {self.last_update_data_ms:.2f} ms"
            )
            self._last_status_update = now

    # ------------------------------------------------------------------
    # Clear and cleanup
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Clear the display buffers and reset display counters."""
        for channel in self.channels:
            self._filtered_buffers[channel].fill(0.0)
            self._rms_buffers[channel].fill(0.0)

        self._oldest_index = 0
        self._valid_samples = 0
        self._samples_received = 0
        self._data_dirty = True
        self._refresh_plots()
        self.status_label.setText("Display cleared.")

    def stop_plotting(self) -> None:
        if self.timer.isActive():
            self.timer.stop()

    def closeEvent(self, event) -> None:
        self.stop_plotting()
        event.accept()
