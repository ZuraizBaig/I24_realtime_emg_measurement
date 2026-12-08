from __future__ import annotations

import asyncio
import queue
import threading
import traceback
from typing import Optional

import numpy as np

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication

from ..acquisition import I24Channel
from ..processing import (
    EMGProcessingConfig,
    RealtimeEMGProcessingPipeline,
)
from ..session import I24EMGSession
from .live_plot import LiveEMGPlot


_SUPPORTED_CHANNELS = frozenset({"EMG1", "EMG2"})


def _normalize_channels(channels: tuple[str, ...] | str) -> tuple[str, ...]:
    """Accept either a channel string or an iterable of channel names."""

    if isinstance(channels, str):
        normalized = tuple(
            name.strip().upper()
            for name in channels.split(",")
            if name.strip()
        )
    else:
        try:
            raw_channels = tuple(channels)
        except TypeError as exc:
            raise TypeError(
                "channels must be a string or an iterable of channel names."
            ) from exc

        names = []
        for name in raw_channels:
            if not isinstance(name, str):
                raise TypeError(
                    "Each channel must be a string: 'EMG1' or 'EMG2'."
                )
            cleaned = name.strip().upper()
            if cleaned:
                names.append(cleaned)

        normalized = tuple(names)

    if not normalized:
        raise ValueError("At least one EMG channel must be selected.")

    unsupported = tuple(
        name for name in normalized
        if name not in _SUPPORTED_CHANNELS
    )
    if unsupported:
        raise ValueError(
            f"Unsupported channel(s): {unsupported}. "
            "Supported channels are 'EMG1' and 'EMG2'."
        )

    if len(set(normalized)) != len(normalized):
        raise ValueError("Duplicate EMG channels are not allowed.")

    return normalized


class _EMGWindow(LiveEMGPlot):
    """EMG window that hides immediately and requests worker shutdown."""

    def __init__(
        self,
        stop_event: threading.Event,
        worker_finished: threading.Event,
        sampling_rate_hz: float,
        channels: tuple[str, ...],
        display_seconds: float,
    ) -> None:

        super().__init__(
            sampling_rate_hz=sampling_rate_hz,
            channels=channels,
            display_seconds=display_seconds,
            refresh_rate_hz=20.0,
        )

        self.stop_event = stop_event
        self.worker_finished = worker_finished
        self.shutdown_requested = False

        self.setWindowTitle("I24 Real-Time EMG")

    def closeEvent(self, event) -> None:

        if self.worker_finished.is_set():
            event.accept()
            return

        self.shutdown_requested = True
        self.stop_event.set()

        # Stop plotting to save CPU.
        self.timer.stop()

        self.status_label.setText(
            "Stopping measurement and hardware..."
        )

        # Hide immediately but retain the window object.
        self.hide()

        # Keep the Qt event loop alive during hardware cleanup.
        event.ignore()


class I24EMGVisualizer:
    """Threaded I24 EMG acquisition, processing and visualization."""

    def __init__(
        self,
        com_port: str,
        channels: tuple[str, ...] | str = ("EMG1", "EMG2"),
        processing_config: EMGProcessingConfig | None = None,
        display_seconds: float = 5.0,
        chunk_duration_ms: float = 20.0,
        queue_size: int = 10,
        buffer_size: int = 20_000,
        sampling_rate_hz: float = 4000.0,
        gui_update_interval_ms: int = 50,
        display_queue_size: int = 100,
        max_gui_chunks_per_update: int = 10,
    ) -> None:

        if gui_update_interval_ms <= 0:
            raise ValueError(
                "gui_update_interval_ms must be positive."
            )

        if display_queue_size <= 0:
            raise ValueError(
                "display_queue_size must be positive."
            )

        if max_gui_chunks_per_update <= 0:
            raise ValueError(
                "max_gui_chunks_per_update must be positive."
            )

        if sampling_rate_hz <= 0:
            raise ValueError(
                "sampling_rate_hz must be positive."
            )

        if display_seconds <= 0:
            raise ValueError(
                "display_seconds must be positive."
            )

        if chunk_duration_ms <= 0:
            raise ValueError(
                "chunk_duration_ms must be positive."
            )

        # Accept user input as either:
        #   "EMG1"
        #   "EMG1, EMG2"
        #   ("EMG1",)
        #   ("EMG1", "EMG2")
        self.com_port = com_port
        self.channels = _normalize_channels(channels)

        self.display_seconds = float(display_seconds)
        self.sampling_rate_hz = float(sampling_rate_hz)

        self.gui_update_interval_ms = int(
            gui_update_interval_ms
        )

        self.max_gui_chunks_per_update = int(
            max_gui_chunks_per_update
        )

        # -------------------------------------------------
        # Thread synchronization
        # -------------------------------------------------

        self.stop_event = threading.Event()
        self.worker_finished = threading.Event()

        self._data_lock = threading.Lock()

        # Latest-data snapshot retained for diagnostics
        # and backward compatibility.

        self._latest_filtered: Optional[np.ndarray] = None
        self._latest_rms: Optional[np.ndarray] = None

        self._latest_data_version = 0
        self._displayed_data_version = 0

        # -------------------------------------------------
        # Bounded display queue
        # -------------------------------------------------

        self._display_queue: queue.Queue[
            tuple[np.ndarray, np.ndarray]
        ] = queue.Queue(
            maxsize=display_queue_size
        )

        self._display_dropped_chunks = 0

        # -------------------------------------------------
        # Worker state
        # -------------------------------------------------

        self._worker_error: Optional[str] = None

        self._worker_thread: Optional[
            threading.Thread
        ] = None

        self._worker_error_reported = False

        # -------------------------------------------------
        # Processing configuration
        # -------------------------------------------------

        self.processing_config = (
            processing_config
            or EMGProcessingConfig()
        )

        # -------------------------------------------------
        # Hardware channels
        # -------------------------------------------------

        hardware_channels = tuple(
            getattr(I24Channel, channel)
            for channel in self.channels
        )

        # -------------------------------------------------
        # Hardware session
        # -------------------------------------------------

        self.session = I24EMGSession(
            com_port=com_port,
            channels=hardware_channels,
            buffer_size=buffer_size,
            chunk_duration_seconds=(
                chunk_duration_ms / 1000.0
            ),
            queue_size=queue_size,
        )

        # -------------------------------------------------
        # Processing pipeline
        # -------------------------------------------------

        self.pipeline = RealtimeEMGProcessingPipeline(
            config=self.processing_config,
            sampling_rate_hz=self.sampling_rate_hz,
            channels=self.channels,
        )

        # -------------------------------------------------
        # GUI references
        # -------------------------------------------------

        self.window: Optional[_EMGWindow] = None
        self.app: Optional[QApplication] = None
        self.gui_timer: Optional[QTimer] = None

        self._previous_quit_on_last_window_closed = None

    # =====================================================
    # WORKER: DISPLAY QUEUE
    # =====================================================

    def _enqueue_display_data(
        self,
        filtered: np.ndarray,
        rms: np.ndarray,
    ) -> None:
        """Enqueue processed data without blocking acquisition."""

        filtered_copy = np.array(
            filtered,
            dtype=np.float64,
            copy=True,
        )

        rms_copy = np.array(
            rms,
            dtype=np.float64,
            copy=True,
        )

        try:

            self._display_queue.put_nowait(
                (filtered_copy, rms_copy)
            )

        except queue.Full:

            # Drop the oldest display chunk.
            try:

                self._display_queue.get_nowait()

                self._display_dropped_chunks += 1

            except queue.Empty:
                pass

            try:

                self._display_queue.put_nowait(
                    (filtered_copy, rms_copy)
                )

            except queue.Full:

                self._display_dropped_chunks += 1

        # Maintain latest-data snapshot.

        with self._data_lock:

            self._latest_filtered = filtered_copy
            self._latest_rms = rms_copy

            self._latest_data_version += 1

    # =====================================================
    # WORKER: ACQUISITION AND PROCESSING
    # =====================================================

    async def _worker(self) -> None:

        try:

            await self.session.start()

            while not self.stop_event.is_set():

                try:

                    chunk = await self.session.get_chunk(
                        timeout=0.5
                    )

                except asyncio.TimeoutError:
                    continue

                if chunk is None or self.stop_event.is_set():
                    continue

                # -----------------------------------------
                # Signal processing
                # -----------------------------------------

                processed = self.pipeline.process(
                    chunk
                )

                filtered = np.asarray(
                    processed.filtered,
                    dtype=np.float64,
                )

                if processed.rms is None:

                    rms = np.zeros_like(filtered)

                else:

                    rms = np.asarray(
                        processed.rms,
                        dtype=np.float64,
                    )

                # -----------------------------------------
                # Validate output
                # -----------------------------------------

                if (
                    filtered.ndim != 2
                    or rms.shape != filtered.shape
                ):

                    raise ValueError(
                        "Processing output must contain matching "
                        "2D filtered and RMS arrays."
                    )

                if filtered.shape[0] != len(self.channels):

                    raise ValueError(
                        "Processing output channel count "
                        "does not match configured channels."
                    )

                # -----------------------------------------
                # Send processed data to GUI queue
                # -----------------------------------------

                self._enqueue_display_data(
                    filtered,
                    rms,
                )

        except Exception as exc:

            self._worker_error = (
                f"{type(exc).__name__}: {exc}"
            )

            traceback.print_exc()

            self.stop_event.set()

        finally:

            # -----------------------------------------
            # Hardware cleanup
            # -----------------------------------------

            try:

                await self.session.close()

            except Exception as exc:

                cleanup_error = (
                    f"Cleanup error: "
                    f"{type(exc).__name__}: {exc}"
                )

                traceback.print_exc()

                if self._worker_error is None:

                    self._worker_error = cleanup_error

            finally:

                self.worker_finished.set()

    # =====================================================
    # THREAD ENTRY POINT
    # =====================================================

    def _run_worker(self) -> None:

        try:

            asyncio.run(
                self._worker()
            )

        except Exception as exc:

            self._worker_error = (
                f"Worker thread error: "
                f"{type(exc).__name__}: {exc}"
            )

            traceback.print_exc()

        finally:

            self.worker_finished.set()

    # =====================================================
    # GUI: QUEUE CONSUMER
    # =====================================================

    def _take_display_batch(
        self,
    ) -> list[tuple[np.ndarray, np.ndarray]]:

        batch = []

        for _ in range(self.max_gui_chunks_per_update):

            try:

                batch.append(
                    self._display_queue.get_nowait()
                )

            except queue.Empty:
                break

        return batch

    # =====================================================
    # GUI: POLLING AND UPDATES
    # =====================================================

    def _poll_worker_data(self) -> None:

        if self.window is None:
            return

        window_closed = getattr(
            self.window,
            "shutdown_requested",
            False,
        )

        batch = self._take_display_batch()

        # ---------------------------------------------
        # Process queued chunks
        # ---------------------------------------------

        if batch and not window_closed:

            try:

                filtered = np.concatenate(
                    [item[0] for item in batch],
                    axis=1,
                )

                rms = np.concatenate(
                    [item[1] for item in batch],
                    axis=1,
                )

                self.window.update_data(
                    filtered,
                    rms,
                )

                with self._data_lock:

                    self._displayed_data_version = (
                        self._latest_data_version
                    )

            except Exception as exc:

                self._worker_error = (
                    f"GUI update error: "
                    f"{type(exc).__name__}: {exc}"
                )

                traceback.print_exc()

                self.stop_event.set()

        # ---------------------------------------------
        # Backward-compatible snapshot handling
        # ---------------------------------------------

        elif not batch and not window_closed:

            with self._data_lock:

                if (
                    self._latest_data_version
                    != self._displayed_data_version
                ):

                    snapshot = (
                        self._latest_filtered,
                        self._latest_rms,
                        self._latest_data_version,
                    )

                else:

                    snapshot = None

            if snapshot is not None:

                filtered, rms, version = snapshot

                if filtered is not None and rms is not None:

                    try:

                        self.window.update_data(
                            filtered,
                            rms,
                        )

                        self._displayed_data_version = version

                    except Exception as exc:

                        self._worker_error = (
                            f"GUI update error: "
                            f"{type(exc).__name__}: {exc}"
                        )

                        traceback.print_exc()

                        self.stop_event.set()

        # ---------------------------------------------
        # Report errors
        # ---------------------------------------------

        if (
            self._worker_error is not None
            and not window_closed
        ):

            if (
                self.window.status_label.text()
                != self._worker_error
            ):

                self.window.status_label.setText(
                    self._worker_error
                )

        # ---------------------------------------------
        # Shutdown coordination
        # ---------------------------------------------

        if self.worker_finished.is_set():

            if self.gui_timer is not None:

                self.gui_timer.stop()

            if (
                self._worker_error is not None
                and not self._worker_error_reported
            ):

                print(
                    "\nEMG Visualizer Error:",
                    self._worker_error,
                )

                self._worker_error_reported = True

            # This close is accepted because worker_finished
            # is now set.

            self.window.close()

            if self.app is not None:

                self.app.quit()

    # =====================================================
    # PUBLIC: RUN
    # =====================================================

    def run(self) -> None:

        if self._worker_thread is not None:

            raise RuntimeError(
                "This visualizer instance has already been used."
            )

        self.app = QApplication.instance()

        if self.app is None:

            self.app = QApplication([])

        # Prevent Qt from quitting when the window is hidden
        # during hardware cleanup.

        self._previous_quit_on_last_window_closed = (
            self.app.quitOnLastWindowClosed()
        )

        self.app.setQuitOnLastWindowClosed(False)

        # ---------------------------------------------
        # Create window
        # ---------------------------------------------

        self.window = _EMGWindow(
            stop_event=self.stop_event,
            worker_finished=self.worker_finished,
            sampling_rate_hz=self.sampling_rate_hz,
            channels=self.channels,
            display_seconds=self.display_seconds,
        )

        # ---------------------------------------------
        # GUI polling timer
        # ---------------------------------------------

        self.gui_timer = QTimer(self.window)
        self.gui_timer.setTimerType(Qt.TimerType.PreciseTimer)

        self.gui_timer.timeout.connect(
            self._poll_worker_data
        )

        self.gui_timer.start(
            self.gui_update_interval_ms
        )

        # ---------------------------------------------
        # Start worker thread
        # ---------------------------------------------

        self._worker_thread = threading.Thread(
            target=self._run_worker,
            name="I24-EMG-Worker",
            daemon=True,
        )

        self._worker_thread.start()

        self.window.show()

        # ---------------------------------------------
        # Qt event loop
        # ---------------------------------------------

        try:

            self.app.exec()

        finally:

            self.stop_event.set()

            if self.gui_timer is not None:
                self.gui_timer.stop()

            if self._worker_thread is not None:

                self._worker_thread.join(
                    timeout=2.0
                )

                if self._worker_thread.is_alive():

                    print(
                        "Warning: I24 worker is still running "
                        "after the GUI exited. Check hardware "
                        "cleanup and device state."
                    )

            if (
                self._previous_quit_on_last_window_closed
                is not None
            ):

                self.app.setQuitOnLastWindowClosed(
                    self._previous_quit_on_last_window_closed
                )

    # =====================================================
    # PUBLIC: STOP
    # =====================================================

    def stop(self) -> None:
        """Request a clean measurement shutdown."""

        self.stop_event.set()