
import pytest

from i24_realtime_emg_measurement.session.emg_session import (
    I24EMGSession,
)


class FakeConnection:

    def __init__(self, port):
        self.port = port
        self.opened = False
        self.closed = False

    def open(self):
        self.opened = True

    def close(self):
        self.closed = True


class FakeDevice:

    def __init__(self, connection):
        self.connection = connection
        self.initialized = False

    async def initialize(self):
        self.initialized = True

    def get_layer_dyscom(self):
        return object()


class FakeBackend:

    def __init__(self, dyscom):
        self.dyscom = dyscom
        self.powered_on = False
        self.powered_off = False

    async def power_on(self, module):
        self.powered_on = True

    async def power_off(self, module):
        self.powered_off = True


class FakeStreamer:

    def __init__(
        self,
        acquisition,
        chunk_duration_seconds,
        queue_size,
        read_timeout,
    ):

        self.acquisition = acquisition
        self.chunk_duration_seconds = chunk_duration_seconds
        self.queue_size = queue_size
        self.read_timeout = read_timeout

        self.started = False
        self.stopped = False

    async def start(self):
        self.started = True

    async def stop(self):
        self.stopped = True

    async def get_chunk(self, timeout=1.0):
        return "fake_chunk"


class FakeAcquisition:

    def __init__(self, backend, config):

        self.backend = backend
        self.config = config

        self.initialized = False
        self.running = False

        self.sampling_info = type(
            "SamplingInfo",
            (),
            {"sampling_rate_hz": 4000},
        )()

    async def initialize(self):
        self.initialized = True


@pytest.fixture
def mocked_hardware(monkeypatch):

    import i24_realtime_emg_measurement.session.emg_session as module

    objects = {}

    def connection_factory(port):

        connection = FakeConnection(port)

        objects["connection"] = connection

        return connection

    def device_factory(connection):

        device = FakeDevice(connection)

        objects["device"] = device

        return device

    def backend_factory(dyscom):

        backend = FakeBackend(dyscom)

        objects["backend"] = backend

        return backend

    def acquisition_factory(backend, config):

        acquisition = FakeAcquisition(
            backend,
            config,
        )

        objects["acquisition"] = acquisition

        return acquisition

    def streamer_factory(
        acquisition,
        chunk_duration_seconds,
        queue_size,
        read_timeout,
    ):

        streamer = FakeStreamer(
            acquisition,
            chunk_duration_seconds,
            queue_size,
            read_timeout,
        )

        objects["streamer"] = streamer

        return streamer

    class FakeConfig:

        def __init__(
            self,
            buffer_size,
            enabled_channels,
        ):

            self.buffer_size = buffer_size
            self.enabled_channels = enabled_channels

            self.init_params = type(
                "InitParams",
                (),
                {
                    "register_map_ads129x": type(
                        "RegisterMap",
                        (),
                        {
                            "config_register_1": type(
                                "ConfigRegister",
                                (),
                                {},
                            )()
                        },
                    )()
                },
            )()

    monkeypatch.setattr(
        module,
        "SerialPortConnection",
        connection_factory,
    )

    monkeypatch.setattr(
        module,
        "DeviceI24",
        device_factory,
    )

    monkeypatch.setattr(
        module,
        "DyscomBackend",
        backend_factory,
    )

    monkeypatch.setattr(
        module,
        "I24AcquisitionConfig",
        FakeConfig,
    )

    monkeypatch.setattr(
        module,
        "I24Acquisition",
        acquisition_factory,
    )

    monkeypatch.setattr(
        module,
        "RealtimeEMGStreamer",
        streamer_factory,
    )

    return objects


# =========================================================
# INITIALIZATION
# =========================================================

@pytest.mark.asyncio
async def test_session_initialization(mocked_hardware):

    session = I24EMGSession("COM5")

    await session.initialize()

    assert session.is_initialized

    assert mocked_hardware["connection"].opened

    assert mocked_hardware["device"].initialized

    assert mocked_hardware["backend"].powered_on

    assert mocked_hardware["acquisition"].initialized

    assert mocked_hardware["streamer"] is not None

    assert session.sampling_rate_hz == 4000

    await session.close()


@pytest.mark.asyncio
async def test_initialize_is_idempotent(mocked_hardware):

    session = I24EMGSession("COM5")

    await session.initialize()

    first_streamer = session.streamer

    await session.initialize()

    assert session.streamer is first_streamer

    await session.close()


# =========================================================
# STREAMING
# =========================================================

@pytest.mark.asyncio
async def test_session_start(mocked_hardware):

    session = I24EMGSession("COM5")

    await session.start()

    assert session.is_initialized

    assert session.is_running

    assert mocked_hardware["streamer"].started

    await session.close()


@pytest.mark.asyncio
async def test_session_get_chunk(mocked_hardware):

    session = I24EMGSession("COM5")

    await session.start()

    chunk = await session.get_chunk()

    assert chunk == "fake_chunk"

    await session.close()


@pytest.mark.asyncio
async def test_get_chunk_without_start(mocked_hardware):

    session = I24EMGSession("COM5")

    with pytest.raises(RuntimeError):

        await session.get_chunk()

    await session.close()


@pytest.mark.asyncio
async def test_session_stop(mocked_hardware):

    session = I24EMGSession("COM5")

    await session.start()

    await session.stop()

    assert not session.is_running

    assert mocked_hardware["streamer"].stopped

    await session.close()


# =========================================================
# CLEANUP
# =========================================================

@pytest.mark.asyncio
async def test_session_close(mocked_hardware):

    session = I24EMGSession("COM5")

    await session.start()

    await session.close()

    assert not session.is_initialized

    assert not session.is_running

    assert mocked_hardware["backend"].powered_off

    assert mocked_hardware["connection"].closed


@pytest.mark.asyncio
async def test_close_without_initialization():

    session = I24EMGSession("COM5")

    await session.close()

    assert not session.is_initialized


@pytest.mark.asyncio
async def test_close_is_idempotent(mocked_hardware):

    session = I24EMGSession("COM5")

    await session.initialize()

    await session.close()

    await session.close()

    assert not session.is_initialized

    assert mocked_hardware["connection"].closed
