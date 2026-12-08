from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from i24_realtime_emg_measurement.acquisition.models import I24Channel
from i24_realtime_emg_measurement.acquisition.config import I24AcquisitionConfig
from i24_realtime_emg_measurement.acquisition.i24_acquisition import I24Acquisition


# Five fixed positions; all SDK identifiers intentionally say UNUSED because
# that is what the installed ScienceMode4 live packet actually reports.
def create_packet():
    values = [1.0, 11.0, 22.0, 33.0, 0.0]
    samples = [
        SimpleNamespace(value=value, signal_type="UNUSED", status={"OK"})
        for value in values
    ]
    return SimpleNamespace(samples=samples, number_of_channels=5, time_offset=12345)


class FakeBackend:
    def __init__(self, sampling_rate=4000):
        self.sampling_rate_hz = sampling_rate
        self.initialize = AsyncMock()
        self.start = AsyncMock()
        self.stop = AsyncMock()
        self.get_live_packet = AsyncMock(return_value=create_packet())


@pytest.mark.asyncio
async def test_initialize_passes_selected_hardware_signal_list():
    backend = FakeBackend()
    config = I24AcquisitionConfig(enabled_channels=(I24Channel.EMG1,))
    acquisition = I24Acquisition(backend, config)
    await acquisition.initialize()
    sent = backend.initialize.await_args.args[0]
    assert tuple(item.name for item in sent.signal_type) == ("BI", "EMG_1", "BREATHING")


@pytest.mark.asyncio
async def test_emg1_only_decodes_fixed_slot_one_even_when_signal_type_is_unused():
    backend = FakeBackend()
    config = I24AcquisitionConfig(enabled_channels=(I24Channel.EMG1,))
    acquisition = I24Acquisition(backend, config)
    await acquisition.initialize()
    await acquisition.start()
    frame = await acquisition.read_frame()
    assert len(frame.samples) == 1
    assert frame.samples[0].channel == I24Channel.EMG1
    assert frame.samples[0].value == 11.0
    assert frame.samples[0].packet_index == 1
    assert frame.samples[0].signal_type == "EMG_1"


@pytest.mark.asyncio
async def test_emg2_only_decodes_fixed_slot_two_not_compacted_slot_one():
    backend = FakeBackend()
    config = I24AcquisitionConfig(enabled_channels=(I24Channel.EMG2,))
    acquisition = I24Acquisition(backend, config)
    await acquisition.initialize()
    await acquisition.start()
    frame = await acquisition.read_frame()
    assert len(frame.samples) == 1
    assert frame.samples[0].channel == I24Channel.EMG2
    assert frame.samples[0].value == 22.0
    assert frame.samples[0].packet_index == 2


@pytest.mark.asyncio
async def test_both_channels_decode_fixed_slots_one_and_two():
    backend = FakeBackend()
    config = I24AcquisitionConfig()
    acquisition = I24Acquisition(backend, config)
    await acquisition.initialize()
    await acquisition.start()
    frame = await acquisition.read_frame()
    assert [(sample.channel, sample.packet_index, sample.value) for sample in frame.samples] == [
        (I24Channel.EMG1, 1, 11.0),
        (I24Channel.EMG2, 2, 22.0),
    ]


@pytest.mark.asyncio
async def test_missing_fixed_slot_raises_clear_error():
    backend = FakeBackend()
    packet = create_packet()
    packet.samples = packet.samples[:2]  # EMG2 slot [2] is absent
    backend.get_live_packet.return_value = packet
    config = I24AcquisitionConfig(enabled_channels=(I24Channel.EMG2,))
    acquisition = I24Acquisition(backend, config)
    await acquisition.initialize()
    await acquisition.start()
    with pytest.raises(RuntimeError, match="missing requested EMG channel"):
        await acquisition.read_frame()


@pytest.mark.asyncio
async def test_sampling_counter_and_packet_metadata():
    backend = FakeBackend()
    config = I24AcquisitionConfig(enabled_channels=(I24Channel.EMG1,))
    acquisition = I24Acquisition(backend, config)
    await acquisition.initialize()
    await acquisition.start()
    frame = await acquisition.read_frame()
    assert frame.time_offset == 12345
    assert acquisition.sampling_info.number_of_samples == 1
    assert frame.samples[0].status == frozenset({"OK"})
