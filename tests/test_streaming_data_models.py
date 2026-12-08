
import numpy as np
import pytest

from i24_realtime_emg_measurement.acquisition.models import (
    I24Channel,
)

from i24_realtime_emg_measurement.streaming.data_models import (
    EMGChunk,
)


@pytest.fixture
def chunk():

    return EMGChunk(
        channel_data={
            I24Channel.EMG1: np.arange(80),
            I24Channel.EMG2: np.arange(80) * 2,
        },
        sampling_rate_hz=4000,
        first_sample_index=0,
        timestamp_monotonic=100.0,
    )


def test_chunk_initialization(chunk):

    assert chunk.sampling_rate_hz == 4000
    assert chunk.first_sample_index == 0
    assert len(chunk.channels) == 2


def test_sample_count(chunk):

    assert chunk.sample_count == 80


def test_chunk_duration(chunk):

    assert chunk.duration_seconds == 0.02


def test_end_sample_index(chunk):

    assert chunk.end_sample_index == 80


def test_emg1_data(chunk):

    assert np.array_equal(
        chunk.emg1,
        np.arange(80),
    )


def test_emg2_data(chunk):

    assert np.array_equal(
        chunk.emg2,
        np.arange(80) * 2,
    )


def test_channel_access(chunk):

    result = chunk.get_channel(
        I24Channel.EMG1
    )

    assert result is not None
    assert len(result) == 80


def test_single_channel_chunk():

    chunk = EMGChunk(
        channel_data={
            I24Channel.EMG1: np.arange(80),
        },
        sampling_rate_hz=4000,
        first_sample_index=100,
        timestamp_monotonic=200.0,
    )

    assert chunk.emg1 is not None
    assert chunk.emg2 is None
    assert chunk.sample_count == 80


def test_channel_arrays_are_read_only(chunk):

    with pytest.raises(ValueError):

        chunk.emg1[0] = 100


def test_channel_mapping_is_read_only(chunk):

    with pytest.raises(TypeError):

        chunk.channel_data[I24Channel.EMG1] = np.arange(10)


def test_mismatched_channel_lengths():

    with pytest.raises(ValueError):

        EMGChunk(
            channel_data={
                I24Channel.EMG1: np.arange(80),
                I24Channel.EMG2: np.arange(40),
            },
            sampling_rate_hz=4000,
            first_sample_index=0,
            timestamp_monotonic=100.0,
        )


def test_invalid_sampling_rate():

    with pytest.raises(ValueError):

        EMGChunk(
            channel_data={
                I24Channel.EMG1: np.arange(80),
            },
            sampling_rate_hz=0,
            first_sample_index=0,
            timestamp_monotonic=100.0,
        )


def test_invalid_sample_index():

    with pytest.raises(ValueError):

        EMGChunk(
            channel_data={
                I24Channel.EMG1: np.arange(80),
            },
            sampling_rate_hz=4000,
            first_sample_index=-1,
            timestamp_monotonic=100.0,
        )


def test_invalid_timestamp():

    with pytest.raises(ValueError):

        EMGChunk(
            channel_data={
                I24Channel.EMG1: np.arange(80),
            },
            sampling_rate_hz=4000,
            first_sample_index=0,
            timestamp_monotonic=float("inf"),
        )


def test_empty_channel_data():

    with pytest.raises(ValueError):

        EMGChunk(
            channel_data={},
            sampling_rate_hz=4000,
            first_sample_index=0,
            timestamp_monotonic=100.0,
        )


def test_invalid_channel():

    with pytest.raises(ValueError):

        EMGChunk(
            channel_data={
                "EMG3": np.arange(80),
            },
            sampling_rate_hz=4000,
            first_sample_index=0,
            timestamp_monotonic=100.0,
        )


def test_multidimensional_data():

    with pytest.raises(ValueError):

        EMGChunk(
            channel_data={
                I24Channel.EMG1: np.zeros((8, 10)),
            },
            sampling_rate_hz=4000,
            first_sample_index=0,
            timestamp_monotonic=100.0,
        )
