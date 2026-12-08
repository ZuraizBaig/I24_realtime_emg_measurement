
import pytest

from i24_realtime_emg_measurement.processing.config import (
    EMGProcessingConfig,
)


def test_default_config():

    config = EMGProcessingConfig()

    assert config.bandpass_low_hz == 20.0

    assert config.bandpass_high_hz == 450.0

    assert config.notch_frequency_hz == 50.0

    assert config.rms_window_ms == 50.0


def test_rms_window_samples_4000_hz():

    config = EMGProcessingConfig()

    assert config.rms_window_samples(4000) == 200


def test_rms_window_samples_1000_hz():

    config = EMGProcessingConfig()

    assert config.rms_window_samples(1000) == 50


def test_valid_configuration():

    config = EMGProcessingConfig()

    config.validate(4000)


def test_invalid_sampling_rate():

    config = EMGProcessingConfig()

    with pytest.raises(ValueError):

        config.validate(0)


def test_invalid_bandpass():

    config = EMGProcessingConfig(
        bandpass_low_hz=500,
        bandpass_high_hz=450,
    )

    with pytest.raises(ValueError):

        config.validate(4000)


def test_bandpass_above_nyquist():

    config = EMGProcessingConfig(
        bandpass_high_hz=2500,
    )

    with pytest.raises(ValueError):

        config.validate(4000)


def test_invalid_bandpass_order():

    config = EMGProcessingConfig(
        bandpass_order=0,
    )

    with pytest.raises(ValueError):

        config.validate(4000)


def test_invalid_notch_frequency():

    config = EMGProcessingConfig(
        notch_frequency_hz=2500,
    )

    with pytest.raises(ValueError):

        config.validate(4000)


def test_invalid_notch_q():

    config = EMGProcessingConfig(
        notch_quality_factor=0,
    )

    with pytest.raises(ValueError):

        config.validate(4000)


def test_invalid_rms_window():

    config = EMGProcessingConfig(
        rms_window_ms=0,
    )

    with pytest.raises(ValueError):

        config.validate(4000)
