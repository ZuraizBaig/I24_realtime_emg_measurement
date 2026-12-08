import numpy as np
import pytest

from dataclasses import dataclass

from i24_realtime_emg_measurement.processing.config import (
    EMGProcessingConfig,
)

from i24_realtime_emg_measurement.processing.pipeline import (
    RealtimeEMGProcessingPipeline,
)


@dataclass
class FakeEMGChunk:
    data: np.ndarray
    channels: tuple[str, ...]
    sampling_rate_hz: float
    start_sample: int


@pytest.fixture
def pipeline():
    return RealtimeEMGProcessingPipeline(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )


@pytest.fixture
def chunk():
    return FakeEMGChunk(
        data=np.random.default_rng(42).standard_normal(
            (2, 80)
        ),
        channels=("EMG1", "EMG2"),
        sampling_rate_hz=4000,
        start_sample=0,
    )


def test_pipeline_creation(pipeline):
    assert pipeline.channels == ("EMG1", "EMG2")
    assert pipeline.sampling_rate_hz == 4000


def test_process_chunk(pipeline, chunk):
    result = pipeline.process(chunk)

    assert result.n_channels == 2
    assert result.n_samples == 80


def test_output_shapes(pipeline, chunk):
    result = pipeline.process(chunk)

    assert result.raw.shape == (2, 80)
    assert result.filtered.shape == (2, 80)
    assert result.rectified.shape == (2, 80)
    assert result.rms.shape == (2, 80)


def test_output_metadata(pipeline, chunk):
    result = pipeline.process(chunk)

    assert result.channels == chunk.channels
    assert result.sampling_rate_hz == 4000
    assert result.start_sample == 0


def test_output_is_finite(pipeline, chunk):
    result = pipeline.process(chunk)

    assert np.all(np.isfinite(result.filtered))
    assert np.all(np.isfinite(result.rectified))
    assert np.all(np.isfinite(result.rms))


def test_rectified_output_nonnegative(pipeline, chunk):
    result = pipeline.process(chunk)

    assert np.all(result.rectified >= 0)


def test_rms_output_nonnegative(pipeline, chunk):
    result = pipeline.process(chunk)

    assert np.all(result.rms >= 0)


def test_chunk_counter(pipeline, chunk):
    pipeline.process(chunk)

    assert pipeline.chunks_processed == 1

    pipeline.process(chunk)

    assert pipeline.chunks_processed == 2


def test_sample_counter(pipeline, chunk):
    pipeline.process(chunk)

    assert pipeline.samples_processed == 80

    pipeline.process(chunk)

    assert pipeline.samples_processed == 160


def test_reset(pipeline, chunk):
    pipeline.process(chunk)

    assert pipeline.chunks_processed == 1
    assert pipeline.samples_processed == 80

    pipeline.reset()

    assert pipeline.chunks_processed == 0
    assert pipeline.samples_processed == 0


def test_reset_reproduces_output(pipeline, chunk):
    first_result = pipeline.process(chunk)

    pipeline.reset()

    second_result = pipeline.process(chunk)

    np.testing.assert_allclose(
        first_result.filtered,
        second_result.filtered,
        rtol=1e-10,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        first_result.rms,
        second_result.rms,
        rtol=1e-10,
        atol=1e-10,
    )


def test_chunk_continuity(pipeline):
    rng = np.random.default_rng(42)

    data = rng.standard_normal((2, 1000))

    full_chunk = FakeEMGChunk(
        data=data,
        channels=("EMG1", "EMG2"),
        sampling_rate_hz=4000,
        start_sample=0,
    )

    continuous_pipeline = RealtimeEMGProcessingPipeline(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )

    continuous_result = continuous_pipeline.process(
        full_chunk
    )

    chunked_pipeline = RealtimeEMGProcessingPipeline(
        sampling_rate_hz=4000,
        channels=("EMG1", "EMG2"),
    )

    chunks = [
        data[:, :200],
        data[:, 200:500],
        data[:, 500:],
    ]

    filtered_outputs = []
    rms_outputs = []

    start_sample = 0

    for data_chunk in chunks:

        incoming = FakeEMGChunk(
            data=data_chunk,
            channels=("EMG1", "EMG2"),
            sampling_rate_hz=4000,
            start_sample=start_sample,
        )

        result = chunked_pipeline.process(incoming)

        filtered_outputs.append(result.filtered)
        rms_outputs.append(result.rms)

        start_sample += data_chunk.shape[1]

    filtered_chunked = np.concatenate(
        filtered_outputs,
        axis=1,
    )

    rms_chunked = np.concatenate(
        rms_outputs,
        axis=1,
    )

    np.testing.assert_allclose(
        continuous_result.filtered,
        filtered_chunked,
        rtol=1e-10,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        continuous_result.rms,
        rms_chunked,
        rtol=1e-10,
        atol=1e-10,
    )


def test_wrong_channels(pipeline):
    chunk = FakeEMGChunk(
        data=np.ones((1, 80)),
        channels=("EMG1",),
        sampling_rate_hz=4000,
        start_sample=0,
    )

    with pytest.raises(ValueError):
        pipeline.process(chunk)


def test_wrong_sampling_rate(pipeline):
    chunk = FakeEMGChunk(
        data=np.ones((2, 80)),
        channels=("EMG1", "EMG2"),
        sampling_rate_hz=1000,
        start_sample=0,
    )

    with pytest.raises(ValueError):
        pipeline.process(chunk)


def test_invalid_start_sample(pipeline):
    chunk = FakeEMGChunk(
        data=np.ones((2, 80)),
        channels=("EMG1", "EMG2"),
        sampling_rate_hz=4000,
        start_sample=-1,
    )

    with pytest.raises(ValueError):
        pipeline.process(chunk)


def test_invalid_dimensions(pipeline):
    chunk = FakeEMGChunk(
        data=np.ones(80),
        channels=("EMG1", "EMG2"),
        sampling_rate_hz=4000,
        start_sample=0,
    )

    with pytest.raises(ValueError):
        pipeline.process(chunk)


def test_empty_chunk(pipeline):
    chunk = FakeEMGChunk(
        data=np.empty((2, 0)),
        channels=("EMG1", "EMG2"),
        sampling_rate_hz=4000,
        start_sample=0,
    )

    with pytest.raises(ValueError):
        pipeline.process(chunk)


def test_nan_input(pipeline):
    data = np.zeros((2, 80))
    data[0, 0] = np.nan

    chunk = FakeEMGChunk(
        data=data,
        channels=("EMG1", "EMG2"),
        sampling_rate_hz=4000,
        start_sample=0,
    )

    with pytest.raises(ValueError):
        pipeline.process(chunk)


def test_inf_input(pipeline):
    data = np.zeros((2, 80))
    data[0, 0] = np.inf

    chunk = FakeEMGChunk(
        data=data,
        channels=("EMG1", "EMG2"),
        sampling_rate_hz=4000,
        start_sample=0,
    )

    with pytest.raises(ValueError):
        pipeline.process(chunk)


def test_rms_disabled():
    config = EMGProcessingConfig(
        rms_enabled=False,
    )

    pipeline = RealtimeEMGProcessingPipeline(
        sampling_rate_hz=4000,
        channels=("EMG1",),
        config=config,
    )

    chunk = FakeEMGChunk(
        data=np.ones((1, 80)),
        channels=("EMG1",),
        sampling_rate_hz=4000,
        start_sample=0,
    )

    result = pipeline.process(chunk)

    assert result.rms is None


def test_notch_disabled():
    config = EMGProcessingConfig(
        notch_enabled=False,
    )

    pipeline = RealtimeEMGProcessingPipeline(
        sampling_rate_hz=4000,
        channels=("EMG1",),
        config=config,
    )

    chunk = FakeEMGChunk(
        data=np.ones((1, 80)),
        channels=("EMG1",),
        sampling_rate_hz=4000,
        start_sample=0,
    )

    result = pipeline.process(chunk)

    assert result.filtered.shape == (1, 80)