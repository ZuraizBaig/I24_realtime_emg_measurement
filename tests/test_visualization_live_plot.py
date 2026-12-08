import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

from PySide6.QtWidgets import QApplication

from i24_realtime_emg_measurement.visualization.live_plot import LiveEMGPlot


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance()

    if application is None:
        application = QApplication([])

    yield application


def test_live_plot_initialization(app):
    plot = LiveEMGPlot(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
        display_seconds=5,
        refresh_rate_hz=30,
    )

    assert plot is not None

    plot.close()


def test_live_plot_update_data(app):
    plot = LiveEMGPlot(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
        display_seconds=5,
        refresh_rate_hz=30,
    )

    n_samples = 80

    filtered = np.random.randn(2, n_samples)
    rms = np.abs(np.random.randn(2, n_samples))

    plot.update_data(filtered, rms)

    plot.close()


def test_live_plot_accepts_multiple_chunks(app):
    plot = LiveEMGPlot(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
        display_seconds=5,
        refresh_rate_hz=30,
    )

    for _ in range(10):
        filtered = np.random.randn(2, 80)
        rms = np.abs(np.random.randn(2, 80))

        plot.update_data(filtered, rms)

    plot.close()


def test_live_plot_clear(app):
    plot = LiveEMGPlot(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
        display_seconds=5,
        refresh_rate_hz=30,
    )

    filtered = np.random.randn(2, 80)
    rms = np.abs(np.random.randn(2, 80))

    plot.update_data(filtered, rms)

    plot.clear()

    plot.close()