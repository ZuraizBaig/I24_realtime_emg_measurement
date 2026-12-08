import numpy as np
import pytest

from i24_realtime_emg_measurement.processing.models import (
    ProcessedEMGChunk,
)


@pytest.fixture
def chunk():
    raw = np.zeros((2, 80))
    filtered = np.zeros((2, 80))
    rectified = np.zeros((2, 80))
    rms = np.zeros((2, 80))

    return ProcessedEMGChunk(
        channels=("EMG1", "EMG2"),
        sampling_rate_hz=4000,
        start_sample=800,
        raw=raw,
        filtered=filtered,
        rectified=rectified,
        rms=rms,
    )


def test_chunk_creation(chunk):
    assert chunk.channels == ("EMG1", "EMG2")
    assert chunk.sampling_rate_hz == 4000
    assert chunk.start_sample == 800


def test_number_of_samples(chunk):
    assert chunk.n_samples == 80


def test_number_of_channels(chunk):
    assert chunk.n_channels == 2


def test_duration(chunk):
    assert chunk.duration_seconds == pytest.approx(0.02)


def test_end_sample(chunk):
    assert chunk.end_sample == 880


def test_time_start(chunk):
    assert chunk.time_start_seconds == pytest.approx(0.2)


def test_time_end(chunk):
    assert chunk.time_end_seconds == pytest.approx(0.22)


def test_channel_index(chunk):
    assert chunk.channel_index("EMG1") == 0
    assert chunk.channel_index("EMG2") == 1


def test_unknown_channel(chunk):
    with pytest.raises(ValueError):
        chunk.channel_index("EMG3")


def test_get_raw_channel(chunk):
    result = chunk.get_channel("EMG1", "raw")

    assert result.shape == (80,)


def test_get_filtered_channel(chunk):
    result = chunk.get_channel("EMG2", "filtered")

    assert result.shape == (80,)


def test_get_rms_channel(chunk):
    result = chunk.get_channel("EMG1", "rms")

    assert result.shape == (80,)


def test_missing_signal():
    chunk = ProcessedEMGChunk(
        channels=("EMG1",),
        sampling_rate_hz=4000,
        start_sample=0,
        raw=np.zeros((1, 80)),
        filtered=np.zeros((1, 80)),
    )

    with pytest.raises(ValueError):
        chunk.get_channel("EMG1", "rms")


def test_invalid_raw_shape():
    with pytest.raises(ValueError):
        ProcessedEMGChunk(
            channels=("EMG1",),
            sampling_rate_hz=4000,
            start_sample=0,
            raw=np.zeros(80),
            filtered=np.zeros((1, 80)),
        )


def test_mismatched_signal_shapes():
    with pytest.raises(ValueError):
        ProcessedEMGChunk(
            channels=("EMG1",),
            sampling_rate_hz=4000,
            start_sample=0,
            raw=np.zeros((1, 80)),
            filtered=np.zeros((1, 100)),
        )


def test_mismatched_channel_count():
    with pytest.raises(ValueError):
        ProcessedEMGChunk(
            channels=("EMG1", "EMG2"),
            sampling_rate_hz=4000,
            start_sample=0,
            raw=np.zeros((1, 80)),
            filtered=np.zeros((1, 80)),
        )


def test_invalid_sampling_rate():
    with pytest.raises(ValueError):
        ProcessedEMGChunk(
            channels=("EMG1",),
            sampling_rate_hz=0,
            start_sample=0,
            raw=np.zeros((1, 80)),
            filtered=np.zeros((1, 80)),
        )


def test_invalid_start_sample():
    with pytest.raises(ValueError):
        ProcessedEMGChunk(
            channels=("EMG1",),
            sampling_rate_hz=4000,
            start_sample=-1,
            raw=np.zeros((1, 80)),
            filtered=np.zeros((1, 80)),
        )


def test_rectified_shape_validation():
    with pytest.raises(ValueError):
        ProcessedEMGChunk(
            channels=("EMG1",),
            sampling_rate_hz=4000,
            start_sample=0,
            raw=np.zeros((1, 80)),
            filtered=np.zeros((1, 80)),
            rectified=np.zeros((1, 100)),
        )


def test_rms_shape_validation():
    with pytest.raises(ValueError):
        ProcessedEMGChunk(
            channels=("EMG1",),
            sampling_rate_hz=4000,
            start_sample=0,
            raw=np.zeros((1, 80)),
            filtered=np.zeros((1, 80)),
            rms=np.zeros((1, 100)),
        )