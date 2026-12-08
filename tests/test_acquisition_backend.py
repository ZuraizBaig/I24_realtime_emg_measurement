
import pytest

from unittest.mock import AsyncMock, Mock
from types import SimpleNamespace

from science_mode_4.dyscom.dyscom_init import (
    DyscomInitParams,
)

from science_mode_4.dyscom.dyscom_types import (
    DyscomFrequencyOut,
    DyscomPowerModulePowerType,
    DyscomPowerModuleType,
)

from science_mode_4.protocol.commands import Commands

import i24_realtime_emg_measurement.acquisition.backend as backend_module

from i24_realtime_emg_measurement.acquisition.backend import (
    DyscomBackend,
)


class FakePacketBuffer:

    def __init__(self, packets=None):
        self.packets = list(packets or [])

    def get_packet_from_buffer(self):

        if self.packets:
            return self.packets.pop(0)

        return None


class FakeDyscom:

    def __init__(self):

        self.power_module = AsyncMock()

        self.init = AsyncMock(
            return_value=SimpleNamespace(
                frequency_out=DyscomFrequencyOut.SAMPLES_PER_SECOND_4K,
                register_map_ads129x="test_register_map",
                measurement_file_id="test_file_001",
            )
        )

        self.start = AsyncMock()
        self.stop = AsyncMock()

        self.packet_buffer = FakePacketBuffer()


@pytest.fixture
def fake_dyscom():

    return FakeDyscom()


@pytest.fixture
def backend(fake_dyscom):

    return DyscomBackend(fake_dyscom)


@pytest.mark.asyncio
async def test_power_on(backend, fake_dyscom):

    await backend.power_on(
        DyscomPowerModuleType.MEASUREMENT
    )

    fake_dyscom.power_module.assert_awaited_once_with(
        DyscomPowerModuleType.MEASUREMENT,
        DyscomPowerModulePowerType.SWITCH_ON,
    )


@pytest.mark.asyncio
async def test_power_off(backend, fake_dyscom):

    await backend.power_off(
        DyscomPowerModuleType.MEASUREMENT
    )

    fake_dyscom.power_module.assert_awaited_once_with(
        DyscomPowerModuleType.MEASUREMENT,
        DyscomPowerModulePowerType.SWITCH_OFF,
    )


@pytest.mark.asyncio
async def test_initialize(backend, fake_dyscom):

    params = DyscomInitParams()

    result = await backend.initialize(params)

    fake_dyscom.init.assert_awaited_once_with(params)

    assert result == backend.init_result
    assert backend.is_initialized


@pytest.mark.asyncio
async def test_start_without_initialization(backend):

    with pytest.raises(RuntimeError):

        await backend.start()


@pytest.mark.asyncio
async def test_start_acquisition(backend, fake_dyscom):

    backend._init_result = object()

    await backend.start()

    assert backend.is_running

    fake_dyscom.start.assert_awaited_once()


@pytest.mark.asyncio
async def test_start_is_idempotent(backend, fake_dyscom):

    backend._init_result = object()

    await backend.start()
    await backend.start()

    fake_dyscom.start.assert_awaited_once()


@pytest.mark.asyncio
async def test_stop_acquisition(backend, fake_dyscom):

    backend._running = True

    await backend.stop()

    assert not backend.is_running

    fake_dyscom.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_stop_when_not_running(backend, fake_dyscom):

    await backend.stop()

    fake_dyscom.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_cannot_initialize_while_running(backend):

    backend._running = True

    with pytest.raises(RuntimeError):

        await backend.initialize(
            DyscomInitParams()
        )


@pytest.mark.asyncio
async def test_cannot_power_off_while_running(backend):

    backend._running = True

    with pytest.raises(RuntimeError):

        await backend.power_off(
            DyscomPowerModuleType.MEASUREMENT
        )


@pytest.mark.asyncio
async def test_live_packet_without_acquisition(backend):

    with pytest.raises(RuntimeError):

        await backend.get_live_packet()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timeout",
    [0, -1, float("inf"), float("nan"), True],
)
async def test_invalid_timeout(backend, timeout):

    backend._running = True

    with pytest.raises(ValueError):

        await backend.get_live_packet(
            timeout=timeout
        )


@pytest.mark.asyncio
async def test_live_packet_timeout(backend):

    backend._running = True

    with pytest.raises(TimeoutError):

        await backend.get_live_packet(
            timeout=0.01
        )


def test_sampling_rate(backend):

    backend._init_result = SimpleNamespace(
        frequency_out=DyscomFrequencyOut.SAMPLES_PER_SECOND_4K
    )

    assert backend.sampling_rate_hz == 4000


def test_initialization_information(backend):

    backend._init_result = SimpleNamespace(
        frequency_out=DyscomFrequencyOut.SAMPLES_PER_SECOND_4K,
        register_map_ads129x="test_register_map",
        measurement_file_id="test_file_001",
    )

    assert backend.frequency_out == (
        DyscomFrequencyOut.SAMPLES_PER_SECOND_4K
    )

    assert backend.ads129x == "test_register_map"

    assert backend.measurement_file_id == "test_file_001"


def test_sampling_rate_before_initialization(backend):

    assert backend.sampling_rate_hz is None


@pytest.mark.asyncio
async def test_wrong_initialization_parameter_type(backend):

    with pytest.raises(TypeError):

        await backend.initialize(None)


@pytest.mark.asyncio
async def test_get_live_packet(backend, fake_dyscom, monkeypatch):

    class FakeLivePacket:

        command = Commands.DL_SEND_LIVE_DATA

    packet = FakeLivePacket()

    monkeypatch.setattr(
        backend_module,
        "PacketDyscomSendLiveData",
        FakeLivePacket,
    )

    fake_dyscom.packet_buffer = FakePacketBuffer(
        [packet]
    )

    backend._running = True

    result = await backend.get_live_packet()

    assert result is packet


@pytest.mark.asyncio
async def test_initialize_caches_device_information(
    backend,
    fake_dyscom,
):

    await backend.initialize(
        DyscomInitParams()
    )

    assert backend.is_initialized
    assert backend.sampling_rate_hz == 4000
