import numpy as np
import pytest

from i24_realtime_emg_measurement.processing.config import (
    EMGProcessingConfig,
)
from i24_realtime_emg_measurement.processing.filters import (
    StatefulEMGFilter,
)


@pytest.fixture
def filter_instance():
    return StatefulEMGFilter(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )


def test_filter_creation(filter_instance):
    assert filter_instance.channels == ("EMG1", "EMG2")
    assert filter_instance.sampling_rate_hz == 4000


def test_output_shape(filter_instance):
    data = np.random.randn(2, 80)

    output = filter_instance.process(data)

    assert output.shape == data.shape


def test_output_is_finite(filter_instance):
    data = np.random.randn(2, 80)

    output = filter_instance.process(data)

    assert np.all(np.isfinite(output))


def test_filter_accepts_multiple_chunks(filter_instance):
    chunk_1 = np.random.randn(2, 80)
    chunk_2 = np.random.randn(2, 80)

    output_1 = filter_instance.process(chunk_1)
    output_2 = filter_instance.process(chunk_2)

    assert output_1.shape == chunk_1.shape
    assert output_2.shape == chunk_2.shape


def test_chunked_processing_matches_continuous_processing():
    rng = np.random.default_rng(42)

    data = rng.standard_normal((2, 1000))

    continuous_filter = StatefulEMGFilter(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )

    chunked_filter = StatefulEMGFilter(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )

    continuous_output = continuous_filter.process(data)

    chunk_1 = data[:, :200]
    chunk_2 = data[:, 200:500]
    chunk_3 = data[:, 500:]

    chunked_output = np.concatenate(
        [
            chunked_filter.process(chunk_1),
            chunked_filter.process(chunk_2),
            chunked_filter.process(chunk_3),
        ],
        axis=1,
    )

    np.testing.assert_allclose(
        continuous_output,
        chunked_output,
        rtol=1e-10,
        atol=1e-10,
    )


def test_reset_reinitializes_filter():
    rng = np.random.default_rng(42)

    data = rng.standard_normal((2, 500))

    filter_instance = StatefulEMGFilter(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )

    first_output = filter_instance.process(data)

    filter_instance.reset()

    second_output = filter_instance.process(data)

    np.testing.assert_allclose(
        first_output,
        second_output,
        rtol=1e-10,
        atol=1e-10,
    )


def test_channel_independence():
    rng = np.random.default_rng(42)

    emg1 = rng.standard_normal(1000)
    emg2 = rng.standard_normal(1000)

    combined = np.vstack((emg1, emg2))

    multi_filter = StatefulEMGFilter(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )

    single_filter = StatefulEMGFilter(
        sampling_rate_hz=4000,
        channels=("EMG1",),
    )

    combined_output = multi_filter.process(combined)

    single_output = single_filter.process(
        emg1.reshape(1, -1)
    )

    np.testing.assert_allclose(
        combined_output[0],
        single_output[0],
        rtol=1e-10,
        atol=1e-10,
    )


def test_notch_disabled():
    config = EMGProcessingConfig(
        notch_enabled=False,
    )

    filter_instance = StatefulEMGFilter(
        sampling_rate_hz=4000,
        channels=("EMG1",),
        config=config,
    )

    data = np.random.randn(1, 1000)

    output = filter_instance.process(data)

    assert output.shape == data.shape
    assert np.all(np.isfinite(output))


def test_notch_enabled():
    config = EMGProcessingConfig(
        notch_enabled=True,
    )

    filter_instance = StatefulEMGFilter(
        sampling_rate_hz=4000,
        channels=("EMG1",),
        config=config,
    )

    data = np.random.randn(1, 1000)

    output = filter_instance.process(data)

    assert output.shape == data.shape
    assert np.all(np.isfinite(output))


def test_invalid_input_dimensions(filter_instance):
    data = np.random.randn(80)

    with pytest.raises(ValueError):
        filter_instance.process(data)


def test_wrong_channel_count(filter_instance):
    data = np.random.randn(1, 80)

    with pytest.raises(ValueError):
        filter_instance.process(data)


def test_empty_chunk(filter_instance):
    data = np.empty((2, 0))

    with pytest.raises(ValueError):
        filter_instance.process(data)


def test_nan_input(filter_instance):
    data = np.zeros((2, 80))
    data[0, 0] = np.nan

    with pytest.raises(ValueError):
        filter_instance.process(data)


def test_inf_input(filter_instance):
    data = np.zeros((2, 80))
    data[0, 0] = np.inf

    with pytest.raises(ValueError):
        filter_instance.process(data)


def test_duplicate_channels():
    with pytest.raises(ValueError):
        StatefulEMGFilter(
            sampling_rate_hz=4000,
            channels=("EMG1", "EMG1"),
        )


def test_empty_channels():
    with pytest.raises(ValueError):
        StatefulEMGFilter(
            sampling_rate_hz=4000,
            channels=(),
        )


def test_invalid_sampling_rate():
    with pytest.raises(ValueError):
        StatefulEMGFilter(
            sampling_rate_hz=0,
            channels=("EMG1",),
        )