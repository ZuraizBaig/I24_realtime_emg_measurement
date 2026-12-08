
import pytest

from i24_realtime_emg_measurement.acquisition.models import (
    I24Channel,
    ChannelSample,
    EMGFrame,
)

from i24_realtime_emg_measurement.acquisition.buffer import (
    EMGBuffer,
)


def create_frame(value: float) -> EMGFrame:

    emg1 = ChannelSample(
        channel=I24Channel.EMG1,
        value=value,
        packet_index=2,
    )

    emg2 = ChannelSample(
        channel=I24Channel.EMG2,
        value=value * 2,
        packet_index=3,
    )

    return EMGFrame(
        samples=(emg1, emg2)
    )


def test_buffer_initialization():

    buffer = EMGBuffer(max_size=10)

    assert buffer.max_size == 10
    assert buffer.size == 0
    assert buffer.is_empty
    assert not buffer.is_full


def test_append_frames():

    buffer = EMGBuffer(max_size=5)

    frame = create_frame(10.0)

    buffer.append(frame)

    assert buffer.size == 1
    assert buffer.latest == frame


def test_fifo_overflow():

    buffer = EMGBuffer(max_size=3)

    frames = [
        create_frame(1.0),
        create_frame(2.0),
        create_frame(3.0),
        create_frame(4.0),
    ]

    for frame in frames:
        buffer.append(frame)

    stored = buffer.get_all()

    assert len(stored) == 3

    assert stored == tuple(frames[1:])

    assert buffer.dropped_frames == 1


def test_total_appended_counter():

    buffer = EMGBuffer(max_size=3)

    for i in range(5):
        buffer.append(create_frame(float(i)))

    assert buffer.total_appended == 5
    assert buffer.dropped_frames == 2


def test_get_latest():

    buffer = EMGBuffer(max_size=10)

    frames = [
        create_frame(float(i))
        for i in range(5)
    ]

    for frame in frames:
        buffer.append(frame)

    assert buffer.get_latest(2) == tuple(
        frames[-2:]
    )


def test_get_latest_more_than_available():

    buffer = EMGBuffer(max_size=10)

    buffer.append(create_frame(1.0))
    buffer.append(create_frame(2.0))

    assert len(buffer.get_latest(10)) == 2


def test_get_latest_nonpositive():

    buffer = EMGBuffer(max_size=5)

    assert buffer.get_latest(0) == ()
    assert buffer.get_latest(-1) == ()


def test_empty_buffer_latest():

    buffer = EMGBuffer(max_size=5)

    assert buffer.latest is None


def test_clear_preserves_counters():

    buffer = EMGBuffer(max_size=2)

    for i in range(3):
        buffer.append(create_frame(float(i)))

    assert buffer.dropped_frames == 1

    buffer.clear()

    assert buffer.is_empty
    assert buffer.total_appended == 3
    assert buffer.dropped_frames == 1


def test_clear_resets_counters():

    buffer = EMGBuffer(max_size=2)

    for i in range(3):
        buffer.append(create_frame(float(i)))

    buffer.clear(reset_counters=True)

    assert buffer.size == 0
    assert buffer.total_appended == 0
    assert buffer.dropped_frames == 0


def test_invalid_buffer_size():

    for size in (0, -1, 1.5, True):

        with pytest.raises(ValueError):
            EMGBuffer(max_size=size)


def test_invalid_frame_type():

    buffer = EMGBuffer(max_size=5)

    with pytest.raises(TypeError):
        buffer.append("invalid frame")


def test_invalid_latest_count_type():

    buffer = EMGBuffer(max_size=5)

    with pytest.raises(TypeError):
        buffer.get_latest("5")


def test_buffer_full():

    buffer = EMGBuffer(max_size=2)

    assert not buffer.is_full

    buffer.append(create_frame(1.0))
    buffer.append(create_frame(2.0))

    assert buffer.is_full
