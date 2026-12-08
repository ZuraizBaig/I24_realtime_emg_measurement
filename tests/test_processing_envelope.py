import numpy as np
import pytest

from i24_realtime_emg_measurement.processing.config import (
    EMGProcessingConfig,
)
from i24_realtime_emg_measurement.processing.envelope import (
    StatefulEMGEnvelope,
)


@pytest.fixture
def processor():
    return StatefulEMGEnvelope(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )


def test_creation(processor):
    assert processor.channels == ("EMG1", "EMG2")
    assert processor.sampling_rate_hz == 4000
    assert processor.window_samples == 200


def test_rectification(processor):
    data = np.array([
        [-1.0, 2.0, -3.0],
        [4.0, -5.0, 6.0],
    ])

    rectified, rms = processor.process(data)

    np.testing.assert_array_equal(
        rectified,
        np.abs(data),
    )

    assert rms.shape == data.shape


def test_output_shapes(processor):
    data = np.random.randn(2, 80)

    rectified, rms = processor.process(data)

    assert rectified.shape == data.shape
    assert rms.shape == data.shape


def test_rms_is_nonnegative(processor):
    data = np.random.randn(2, 80)

    _, rms = processor.process(data)

    assert np.all(rms >= 0)


def test_constant_signal_rms():
    processor = StatefulEMGEnvelope(
        sampling_rate_hz=1000,
        channels=("EMG1",),
        config=EMGProcessingConfig(
            rms_window_ms=10,
        ),
    )

    data = np.ones((1, 100))

    _, rms = processor.process(data)

    # Zero-padded window startup:
    # First output is 1/sqrt(10).
    assert rms[0, 0] == pytest.approx(
        1 / np.sqrt(10)
    )

    # After the complete 10-sample window fills,
    # RMS of a constant signal of amplitude 1 is 1.
    assert rms[0, 9] == pytest.approx(1.0)

    assert rms[0, -1] == pytest.approx(1.0)


def test_constant_signal_amplitude():
    processor = StatefulEMGEnvelope(
        sampling_rate_hz=1000,
        channels=("EMG1",),
        config=EMGProcessingConfig(
            rms_window_ms=10,
        ),
    )

    data = np.full((1, 100), 3.0)

    _, rms = processor.process(data)

    assert rms[0, -1] == pytest.approx(3.0)


def test_chunked_processing_matches_continuous():
    rng = np.random.default_rng(42)

    data = rng.standard_normal((2, 1000))

    continuous_processor = StatefulEMGEnvelope(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )

    chunked_processor = StatefulEMGEnvelope(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )

    _, continuous_rms = continuous_processor.process(data)

    chunks = [
        data[:, :200],
        data[:, 200:500],
        data[:, 500:],
    ]

    chunk_outputs = []

    for chunk in chunks:
        _, rms = chunked_processor.process(chunk)
        chunk_outputs.append(rms)

    chunked_rms = np.concatenate(
        chunk_outputs,
        axis=1,
    )

    np.testing.assert_allclose(
        continuous_rms,
        chunked_rms,
        rtol=1e-10,
        atol=1e-10,
    )


def test_reset():
    rng = np.random.default_rng(42)

    data = rng.standard_normal((2, 500))

    processor = StatefulEMGEnvelope(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )

    first_rectified, first_rms = processor.process(data)

    processor.reset()

    second_rectified, second_rms = processor.process(data)

    np.testing.assert_allclose(
        first_rectified,
        second_rectified,
    )

    np.testing.assert_allclose(
        first_rms,
        second_rms,
    )


def test_samples_processed():
    processor = StatefulEMGEnvelope(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )

    processor.process(np.ones((2, 80)))

    assert processor.samples_processed == 80

    processor.process(np.ones((2, 80)))

    assert processor.samples_processed == 160


def test_rms_disabled():
    config = EMGProcessingConfig(
        rms_enabled=False,
    )

    processor = StatefulEMGEnvelope(
        sampling_rate_hz=4000,
        channels=("EMG1",),
        config=config,
    )

    data = np.array([[-1.0, 2.0, -3.0]])

    rectified, rms = processor.process(data)

    np.testing.assert_array_equal(
        rectified,
        np.abs(data),
    )

    assert rms is None


def test_rectification_disabled():
    config = EMGProcessingConfig(
        rectification_enabled=False,
    )

    processor = StatefulEMGEnvelope(
        sampling_rate_hz=4000,
        channels=("EMG1",),
        config=config,
    )

    data = np.array([[-1.0, 2.0, -3.0]])

    rectified, rms = processor.process(data)

    np.testing.assert_array_equal(
        rectified,
        data,
    )

    assert rms is not None


def test_invalid_dimensions(processor):
    with pytest.raises(ValueError):
        processor.process(np.ones(80))


def test_wrong_channel_count(processor):
    with pytest.raises(ValueError):
        processor.process(np.ones((1, 80)))


def test_empty_chunk(processor):
    with pytest.raises(ValueError):
        processor.process(np.empty((2, 0)))


def test_nan_input(processor):
    data = np.zeros((2, 80))
    data[0, 0] = np.nan

    with pytest.raises(ValueError):
        processor.process(data)


def test_inf_input(processor):
    data = np.zeros((2, 80))
    data[0, 0] = np.inf

    with pytest.raises(ValueError):
        processor.process(data)


def test_duplicate_channels():
    with pytest.raises(ValueError):
        StatefulEMGEnvelope(
            sampling_rate_hz=4000,
            channels=("EMG1", "EMG1"),
        )


def test_empty_channels():
    with pytest.raises(ValueError):
        StatefulEMGEnvelope(
            sampling_rate_hz=4000,
            channels=(),
        )


def test_invalid_sampling_rate():
    with pytest.raises(ValueError):
        StatefulEMGEnvelope(
            sampling_rate_hz=0,
            channels=("EMG1",),
        )
