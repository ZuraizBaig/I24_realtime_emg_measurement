import sys
import numpy as np

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from i24_realtime_emg_measurement.processing.config import EMGProcessingConfig
from i24_realtime_emg_measurement.processing.pipeline import (
    RealtimeEMGProcessingPipeline,
)
from i24_realtime_emg_measurement.visualization.live_plot import LiveEMGPlot


# ============================================================
# CONFIGURATION
# ============================================================

FS = 4000
CHUNK_SIZE = 80                 # 20 ms at 4000 Hz
CHANNELS = ("EMG1", "EMG2")


# ============================================================
# SYNTHETIC EMG SOURCE
# ============================================================

class SyntheticEMGSource:

    def __init__(self):
        self.sample_index = 0

    def generate(self):

        t = (
            np.arange(CHUNK_SIZE) + self.sample_index
        ) / FS

        # Alternating activation bursts
        activation = (
            0.3 + 0.7 * (np.sin(2 * np.pi * 0.5 * t) > 0)
        )

        emg1 = activation * (
            0.4 * np.sin(2 * np.pi * 80 * t)
            + 0.2 * np.sin(2 * np.pi * 150 * t)
            + 0.15 * np.random.randn(CHUNK_SIZE)
        )

        emg2 = activation * (
            0.35 * np.sin(2 * np.pi * 100 * t)
            + 0.25 * np.sin(2 * np.pi * 220 * t)
            + 0.15 * np.random.randn(CHUNK_SIZE)
        )

        data = np.vstack((emg1, emg2))

        start_sample = self.sample_index
        self.sample_index += CHUNK_SIZE

        return data, start_sample


# ============================================================
# MAIN
# ============================================================

def main():

    app = QApplication(sys.argv)

    # Full processing configuration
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

    plot = LiveEMGPlot(
        sampling_rate_hz=FS,
        channels=CHANNELS,
        display_seconds=5,
        refresh_rate_hz=30,
    )

    def update():

        data, start_sample = source.generate()

        # Create the chunk interface expected by the pipeline
        class EMGChunk:
            pass

        chunk = EMGChunk()
        chunk.data = data
        chunk.channels = CHANNELS
        chunk.sampling_rate_hz = FS
        chunk.start_sample = start_sample

        processed = pipeline.process(chunk)

        plot.update_data(
            processed.filtered,
            processed.rms,
        )

    timer = QTimer()
    timer.timeout.connect(update)
    timer.start(20)

    plot.show()

    # Keep objects alive
    plot.timer = timer
    plot.source = source
    plot.pipeline = pipeline

    sys.exit(app.exec())


if __name__ == "__main__":
    main()