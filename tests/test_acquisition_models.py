
import pytest

from i24_realtime_emg_measurement.acquisition.models import (
    I24Channel,
    ChannelSample,
    EMGFrame,
    SamplingInfo,
)


def test_channel_identification():

    assert I24Channel.EMG1.value == "EMG1"
    assert I24Channel.EMG2.value == "EMG2"


def test_channel_sample():

    sample = ChannelSample(
        channel=I24Channel.EMG1,
        value=12.5,
        packet_index=2,
        signal_type="EMG_1",
    )

    assert sample.channel == I24Channel.EMG1
    assert sample.value == 12.5
    assert sample.packet_index == 2
    assert sample.signal_type == "EMG_1"


def test_emg_frame():

    emg1 = ChannelSample(
        channel=I24Channel.EMG1,
        value=10.0,
        packet_index=2,
    )

    emg2 = ChannelSample(
        channel=I24Channel.EMG2,
        value=20.0,
        packet_index=3,
    )

    frame = EMGFrame(
        samples=(emg1, emg2),
        time_offset=100,
    )

    assert frame.emg1 == emg1
    assert frame.emg2 == emg2

    assert frame.get_channel(
        I24Channel.EMG1
    ) == emg1


def test_sampling_information():

    info = SamplingInfo(
        sampling_rate_hz=4000,
        number_of_samples=4000,
    )

    assert info.duration_seconds == 1.0


def test_invalid_sampling_rate():

    info = SamplingInfo(
        sampling_rate_hz=0
    )

    with pytest.raises(ValueError):
        _ = info.duration_seconds
