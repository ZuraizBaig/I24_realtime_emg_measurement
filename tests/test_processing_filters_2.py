import numpy as np

from i24_realtime_emg_measurement.processing.config import (
    EMGProcessingConfig,
)
from i24_realtime_emg_measurement.processing.filters import (
    StatefulEMGFilter,
)

def test_bandpass_attenuates_10_hz():
    sampling_rate = 4000

    t = np.arange(4000) / sampling_rate

    signal = np.sin(2 * np.pi * 10 * t)

    filter_instance = StatefulEMGFilter(
        sampling_rate_hz=sampling_rate,
        channels=("EMG1",),
    )

    output = filter_instance.process(
        signal.reshape(1, -1)
    )[0]

    input_rms = np.sqrt(np.mean(signal[1000:] ** 2))
    output_rms = np.sqrt(np.mean(output[1000:] ** 2))

    assert output_rms < input_rms * 0.5


def test_notch_attenuates_50_hz():
    sampling_rate = 4000

    t = np.arange(8000) / sampling_rate

    signal = np.sin(2 * np.pi * 50 * t)

    config_with_notch = EMGProcessingConfig(
        notch_enabled=True,
    )

    config_without_notch = EMGProcessingConfig(
        notch_enabled=False,
    )

    filter_with_notch = StatefulEMGFilter(
        sampling_rate_hz=sampling_rate,
        channels=("EMG1",),
        config=config_with_notch,
    )

    filter_without_notch = StatefulEMGFilter(
        sampling_rate_hz=sampling_rate,
        channels=("EMG1",),
        config=config_without_notch,
    )

    output_with_notch = filter_with_notch.process(
        signal.reshape(1, -1)
    )[0]

    output_without_notch = filter_without_notch.process(
        signal.reshape(1, -1)
    )[0]

    segment = slice(2000, None)

    rms_with_notch = np.sqrt(
        np.mean(output_with_notch[segment] ** 2)
    )

    rms_without_notch = np.sqrt(
        np.mean(output_without_notch[segment] ** 2)
    )

    assert rms_with_notch < rms_without_notch * 0.5