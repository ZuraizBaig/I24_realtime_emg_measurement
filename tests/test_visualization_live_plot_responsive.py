import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from i24_realtime_emg_measurement.visualization.live_plot import LiveEMGPlot


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_default_rendering_budget_is_reduced(app):
    plot = LiveEMGPlot(channels=("EMG1",))
    try:
        assert plot.max_plot_points == 1600
        assert plot.y_range_update_interval_seconds == 1.0
    finally:
        plot.close()


def test_plot_clips_to_visible_region(app):
    plot = LiveEMGPlot(channels=("EMG1",))
    try:
        assert plot._filtered_curves["EMG1"].opts["clipToView"] is True
        assert plot._rms_curves["EMG1"].opts["clipToView"] is True
    finally:
        plot.close()


def test_plot_timer_uses_precise_timer(app):
    plot = LiveEMGPlot(channels=("EMG1",))
    try:
        assert plot.timer.timerType() == Qt.TimerType.PreciseTimer
    finally:
        plot.close()


def test_downsampled_plot_data_respects_point_budget_and_keeps_extrema(app):
    plot = LiveEMGPlot(
        sampling_rate_hz=4000, channels=("EMG1",),
        display_seconds=5, max_plot_points=1600,
    )
    try:
        values = np.zeros(20000, dtype=np.float64)
        values[1234] = 9.0
        values[9876] = -8.0
        x, y = plot._prepare_plot_data(values, ("EMG1", "filtered"))
        assert y.size <= 1600
        assert np.max(y) == 9.0
        assert np.min(y) == -8.0
        assert x.size == y.size
    finally:
        plot.close()


def test_ring_buffer_and_data_validation_remain_intact(app):
    plot = LiveEMGPlot(
        sampling_rate_hz=100, channels=("EMG1",), display_seconds=1
    )
    try:
        plot.update_data(np.ones((1, 10)), np.full((1, 10), 0.5))
        assert plot._samples_received == 10
        np.testing.assert_array_equal(plot._filtered_buffers["EMG1"][-10:], np.ones(10))
        with pytest.raises(ValueError):
            plot.update_data(np.full((1, 2), np.nan), np.zeros((1, 2)))
    finally:
        plot.close()
