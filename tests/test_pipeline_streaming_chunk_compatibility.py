
import numpy as np
import pytest

from i24_realtime_emg_measurement.acquisition.models import I24Channel
from i24_realtime_emg_measurement.processing import (
    EMGProcessingConfig,
    RealtimeEMGProcessingPipeline,
)
from i24_realtime_emg_measurement.streaming.data_models import EMGChunk


@pytest.fixture
def sampling_rate():
    return 4000.0


@pytest.fixture
def pipeline(sampling_rate):
    return RealtimeEMGProcessingPipeline(
        sampling_rate_hz=sampling_rate,
        channels=("EMG1", "EMG2"),
        config=EMGProcessingConfig(),
    )


@pytest.fixture
def sample_signals():
    samples = 1000

    t = np.arange(samples) / 4000.0

    emg1 = (
        0.5 * np.sin(2 * np.pi * 100 * t)
        + 0.1 * np.sin(2 * np.pi * 250 * t)
    )

    emg2 = (
        0.4 * np.sin(2 * np.pi * 80 * t)
        + 0.2 * np.sin(2 * np.pi * 180 * t)
    )

    return emg1, emg2


def create_emg_chunk(
    emg1,
    emg2,
    sampling_rate=4000.0,
    first_sample_index=0,
    reverse_mapping=False,
):

    channel_data = {
        I24Channel.EMG1: emg1,
        I24Channel.EMG2: emg2,
    }

    if reverse_mapping:

        channel_data = {
            I24Channel.EMG2: emg2,
            I24Channel.EMG1: emg1,
        }

    return EMGChunk(
        channel_data=channel_data,
        sampling_rate_hz=sampling_rate,
        first_sample_index=first_sample_index,
        timestamp_monotonic=1000.0,
    )


def test_actual_emg_chunk_is_accepted(
    pipeline,
    sample_signals,
    sampling_rate,
):

    emg1, emg2 = sample_signals

    chunk = create_emg_chunk(
        emg1,
        emg2,
        sampling_rate=sampling_rate,
    )

    processed = pipeline.process(chunk)

    assert processed.channels == ("EMG1", "EMG2")

    assert processed.sampling_rate_hz == sampling_rate

    assert processed.start_sample == 0

    assert processed.raw.shape == (2, 1000)

    assert processed.filtered.shape == (2, 1000)


def test_channel_mapping_is_correct(
    pipeline,
    sample_signals,
):

    emg1, emg2 = sample_signals

    chunk = create_emg_chunk(
        emg1,
        emg2,
    )

    processed = pipeline.process(chunk)

    np.testing.assert_array_equal(
        processed.raw[0],
        emg1,
    )

    np.testing.assert_array_equal(
        processed.raw[1],
        emg2,
    )


def test_first_sample_index_is_transferred(
    pipeline,
    sample_signals,
):

    emg1, emg2 = sample_signals

    chunk = create_emg_chunk(
        emg1,
        emg2,
        first_sample_index=5000,
    )

    processed = pipeline.process(chunk)

    assert processed.start_sample == 5000


def test_reverse_channel_mapping_is_supported(
    pipeline,
    sample_signals,
):

    emg1, emg2 = sample_signals

    chunk = create_emg_chunk(
        emg1,
        emg2,
        reverse_mapping=True,
    )

    processed = pipeline.process(chunk)

    np.testing.assert_array_equal(
        processed.raw[0],
        emg1,
    )

    np.testing.assert_array_equal(
        processed.raw[1],
        emg2,
    )


def test_processing_statistics_are_updated(
    pipeline,
    sample_signals,
):

    emg1, emg2 = sample_signals

    chunk = create_emg_chunk(
        emg1,
        emg2,
    )

    pipeline.process(chunk)

    assert pipeline.chunks_processed == 1

    assert pipeline.samples_processed == 1000


def test_statistics_accumulate_across_chunks(
    pipeline,
    sample_signals,
):

    emg1, emg2 = sample_signals

    chunk1 = create_emg_chunk(
        emg1[:500],
        emg2[:500],
        first_sample_index=0,
    )

    chunk2 = create_emg_chunk(
        emg1[500:],
        emg2[500:],
        first_sample_index=500,
    )

    pipeline.process(chunk1)

    pipeline.process(chunk2)

    assert pipeline.chunks_processed == 2

    assert pipeline.samples_processed == 1000


def test_pipeline_reset_clears_statistics(
    pipeline,
    sample_signals,
):

    emg1, emg2 = sample_signals

    chunk = create_emg_chunk(
        emg1,
        emg2,
    )

    pipeline.process(chunk)

    pipeline.reset()

    assert pipeline.chunks_processed == 0

    assert pipeline.samples_processed == 0


def test_wrong_sampling_rate_is_rejected(
    pipeline,
    sample_signals,
):

    emg1, emg2 = sample_signals

    chunk = create_emg_chunk(
        emg1,
        emg2,
        sampling_rate=2000.0,
    )

    with pytest.raises(
        ValueError,
        match="sampling rate",
    ):

        pipeline.process(chunk)


def test_missing_channel_is_rejected(
    pipeline,
    sample_signals,
):

    emg1, _ = sample_signals

    chunk = EMGChunk(
        channel_data={
            I24Channel.EMG1: emg1,
        },
        sampling_rate_hz=4000.0,
        first_sample_index=0,
        timestamp_monotonic=1000.0,
    )

    with pytest.raises(
        ValueError,
        match="Expected channel",
    ):

        pipeline.process(chunk)


def test_processed_data_contains_finite_values(
    pipeline,
    sample_signals,
):

    emg1, emg2 = sample_signals

    chunk = create_emg_chunk(
        emg1,
        emg2,
    )

    processed = pipeline.process(chunk)

    assert np.all(np.isfinite(processed.filtered))

    assert np.all(np.isfinite(processed.raw))

    if processed.rms is not None:

        assert np.all(np.isfinite(processed.rms))


def test_processed_chunk_contains_correct_dimensions(
    pipeline,
    sample_signals,
):

    emg1, emg2 = sample_signals

    chunk = create_emg_chunk(
        emg1,
        emg2,
    )

    processed = pipeline.process(chunk)

    assert processed.raw.shape == (2, 1000)

    assert processed.filtered.shape == (2, 1000)

    if processed.rectified is not None:

        assert processed.rectified.shape == (2, 1000)

    if processed.rms is not None:

        assert processed.rms.shape == (2, 1000)
