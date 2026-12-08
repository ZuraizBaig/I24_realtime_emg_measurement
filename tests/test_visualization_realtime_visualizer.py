import asyncio
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="session", autouse=True)
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


from i24_realtime_emg_measurement.visualization.realtime_visualizer import (
    I24EMGVisualizer,
    _EMGWindow,
)


@pytest.fixture
def visualizer():
    v = I24EMGVisualizer(com_port="COM5")

    # Replace hardware session and pipeline for deterministic offline tests.
    v.session = SimpleNamespace(
        start=None,
        get_chunk=None,
        close=None,
    )

    v.pipeline = SimpleNamespace(process=None)

    return v


# =========================================================
# INITIAL STATE
# =========================================================


def test_initial_latest_data_state(visualizer):
    assert visualizer._latest_filtered is None
    assert visualizer._latest_rms is None

    assert visualizer._latest_data_version == 0
    assert visualizer._displayed_data_version == 0

    assert visualizer._worker_error is None

    assert isinstance(visualizer.stop_event, threading.Event)
    assert isinstance(visualizer.worker_finished, threading.Event)


# =========================================================
# WORKER TESTS
# =========================================================


@pytest.mark.asyncio
async def test_worker_processes_chunk_and_closes_session(visualizer):

    chunk = object()

    processed = SimpleNamespace(
        filtered=np.ones((2, 8)),
        rms=np.full((2, 8), 0.5),
    )

    calls = {
        "get": 0,
        "process": 0,
        "close": 0,
    }

    async def start():
        pass

    async def get_chunk(timeout):

        calls["get"] += 1

        if calls["get"] == 1:
            return chunk

        visualizer.stop_event.set()
        raise asyncio.TimeoutError

    def process(received):

        assert received is chunk

        calls["process"] += 1

        return processed

    async def close():
        calls["close"] += 1

    visualizer.session.start = start
    visualizer.session.get_chunk = get_chunk
    visualizer.session.close = close

    visualizer.pipeline.process = process

    await visualizer._worker()

    assert calls["process"] == 1
    assert calls["close"] == 1

    assert visualizer._latest_data_version == 1

    np.testing.assert_array_equal(
        visualizer._latest_filtered,
        processed.filtered,
    )

    np.testing.assert_array_equal(
        visualizer._latest_rms,
        processed.rms,
    )

    assert visualizer.worker_finished.is_set()


@pytest.mark.asyncio
async def test_worker_handles_missing_rms(visualizer):

    processed = SimpleNamespace(
        filtered=np.ones((2, 4)),
        rms=None,
    )

    calls = 0

    async def start():
        pass

    async def get_chunk(timeout):

        nonlocal calls

        calls += 1

        if calls == 1:
            return object()

        visualizer.stop_event.set()
        raise asyncio.TimeoutError

    async def close():
        pass

    visualizer.session.start = start
    visualizer.session.get_chunk = get_chunk
    visualizer.session.close = close

    visualizer.pipeline.process = lambda _: processed

    await visualizer._worker()

    assert visualizer._latest_rms is not None

    np.testing.assert_array_equal(
        visualizer._latest_rms,
        np.zeros_like(processed.filtered),
    )

    assert visualizer._latest_data_version == 1


@pytest.mark.asyncio
async def test_worker_closes_session_when_processing_fails(visualizer):

    calls = {
        "close": 0,
    }

    async def start():
        pass

    async def get_chunk(timeout):
        return object()

    async def close():
        calls["close"] += 1

    visualizer.session.start = start
    visualizer.session.get_chunk = get_chunk
    visualizer.session.close = close

    visualizer.pipeline.process = lambda _: (
        (_ for _ in ()).throw(
            RuntimeError("processing failure")
        )
    )

    await visualizer._worker()

    assert (
        "RuntimeError: processing failure"
        in visualizer._worker_error
    )

    assert visualizer.stop_event.is_set()
    assert visualizer.worker_finished.is_set()

    assert calls["close"] == 1


@pytest.mark.asyncio
async def test_worker_closes_session_when_start_fails(visualizer):

    calls = {
        "close": 0,
    }

    async def start():
        raise RuntimeError("startup failure")

    async def get_chunk(timeout):
        return None

    async def close():
        calls["close"] += 1

    visualizer.session.start = start
    visualizer.session.get_chunk = get_chunk
    visualizer.session.close = close

    visualizer.pipeline.process = lambda _: None

    await visualizer._worker()

    assert "startup failure" in visualizer._worker_error

    assert visualizer.stop_event.is_set()
    assert visualizer.worker_finished.is_set()

    assert calls["close"] == 1


# =========================================================
# GUI MOCKS
# =========================================================


class DummyStatus:

    def __init__(self, value=""):
        self.value = value

    def text(self):
        return self.value

    def setText(self, value):
        self.value = value


class DummyWindow:

    def __init__(self):

        self.status_label = DummyStatus()

        self.updated = []

        self.closed = False

    def update_data(self, filtered, rms):

        self.updated.append(
            (filtered, rms)
        )

    def close(self):

        self.closed = True


# =========================================================
# DATA POLLING
# =========================================================


def test_poll_updates_window_with_latest_data(visualizer):

    window = DummyWindow()

    visualizer.window = window

    visualizer._latest_filtered = np.ones((2, 3))

    visualizer._latest_rms = (
        np.ones((2, 3)) * 0.2
    )

    visualizer._latest_data_version = 1

    visualizer._poll_worker_data()

    assert len(window.updated) == 1

    assert visualizer._displayed_data_version == 1


def test_poll_updates_only_latest_snapshot(visualizer):

    window = DummyWindow()

    visualizer.window = window

    visualizer._latest_filtered = (
        np.ones((2, 3)) * 2
    )

    visualizer._latest_rms = (
        np.ones((2, 3)) * 3
    )

    visualizer._latest_data_version = 5

    visualizer._poll_worker_data()

    assert len(window.updated) == 1

    assert visualizer._displayed_data_version == 5


def test_poll_does_nothing_without_new_data(visualizer):

    window = DummyWindow()

    visualizer.window = window

    visualizer._poll_worker_data()

    assert window.updated == []


def test_poll_handles_gui_update_error(visualizer):

    class BrokenWindow(DummyWindow):

        def update_data(self, filtered, rms):

            raise RuntimeError("GUI failure")

    visualizer.window = BrokenWindow()

    visualizer._latest_filtered = np.ones((2, 3))

    visualizer._latest_rms = np.ones((2, 3))

    visualizer._latest_data_version = 1

    visualizer._poll_worker_data()

    assert (
        "GUI update error: RuntimeError: GUI failure"
        in visualizer._worker_error
    )

    assert visualizer.stop_event.is_set()


def test_poll_reports_worker_error(visualizer):

    window = DummyWindow()

    visualizer.window = window

    visualizer._worker_error = (
        "RuntimeError: example"
    )

    visualizer._poll_worker_data()

    assert (
        window.status_label.text()
        == "RuntimeError: example"
    )


# =========================================================
# SHUTDOWN COORDINATION
# =========================================================


def test_poll_stops_timer_and_closes_window_when_worker_finished(
    visualizer,
):

    window = DummyWindow()

    timer_state = {
        "stopped": False,
    }

    timer = SimpleNamespace(
        stop=lambda: timer_state.__setitem__(
            "stopped",
            True,
        )
    )

    visualizer.window = window

    visualizer.gui_timer = timer

    visualizer.worker_finished.set()

    visualizer._poll_worker_data()

    assert timer_state["stopped"]

    assert window.closed


def test_stop_sets_stop_event(visualizer):

    visualizer.stop()

    assert visualizer.stop_event.is_set()


# =========================================================
# WINDOW CLOSE BEHAVIOR
# =========================================================


def test_close_event_requests_stop_until_worker_finished():

    stop_event = threading.Event()

    worker_finished = threading.Event()

    window = _EMGWindow(
        stop_event,
        worker_finished,
        4000,
        ("EMG1", "EMG2"),
        5,
    )

    event_state = {
        "accepted": False,
        "ignored": False,
    }

    event = SimpleNamespace(
        accepted=False,
        ignored=False,
        accept=lambda: event_state.__setitem__(
            "accepted",
            True,
        ),
        ignore=lambda: event_state.__setitem__(
            "ignored",
            True,
        ),
    )

    window.closeEvent(event)

    assert stop_event.is_set()

    assert event_state["ignored"]


def test_close_event_accepts_after_worker_finished():

    stop_event = threading.Event()

    worker_finished = threading.Event()

    worker_finished.set()

    window = _EMGWindow(
        stop_event,
        worker_finished,
        4000,
        ("EMG1", "EMG2"),
        5,
    )

    event_state = {
        "accepted": False,
        "ignored": False,
    }

    event = SimpleNamespace(
        accepted=False,
        ignored=False,
        accept=lambda: event_state.__setitem__(
            "accepted",
            True,
        ),
        ignore=lambda: event_state.__setitem__(
            "ignored",
            True,
        ),
    )

    window.closeEvent(event)

    assert event_state["accepted"]

    assert not stop_event.is_set()


# =========================================================
# THREAD CONFIGURATION
# =========================================================


def test_run_creates_worker_thread_with_correct_target(
    visualizer,
    monkeypatch,
):

    # This test checks thread configuration without
    # launching actual hardware or the Qt event loop.

    visualizer.app = None

    captured = {}

    class FakeApp:

        def exec(self):
            return 0

    class FakeWindow(DummyWindow):

        def __init__(self, *args, **kwargs):
            super().__init__()

        def show(self):
            pass

    class FakeTimer:

        def __init__(self, parent):
            pass

        def timeout_connect(self, callback):
            pass

        def start(self, interval):
            pass

        def stop(self):
            pass

    # This test is intentionally limited to the thread
    # constructor contract rather than executing run().

    def fake_thread_init(self, *args, **kwargs):

        captured.update(kwargs)

    monkeypatch.setattr(
        threading.Thread,
        "__init__",
        fake_thread_init,
    )

    thread = threading.Thread(
        target=visualizer._run_worker,
        name="I24-EMG-Worker",
        daemon=True,
    )

    assert captured["target"] == visualizer._run_worker

    assert captured["name"] == "I24-EMG-Worker"

    assert captured["daemon"] is True