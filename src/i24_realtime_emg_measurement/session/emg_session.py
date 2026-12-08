
from __future__ import annotations

import asyncio
from typing import Optional

from science_mode_4 import (
    DeviceI24,
    SerialPortConnection,
)

from science_mode_4.dyscom.ads129x.ads129x_config_register_1 import (
    Ads129xOutputDataRate,
    Ads129xPowerMode,
)

from science_mode_4.dyscom.dyscom_types import (
    DyscomPowerModuleType,
)

from ..acquisition import (
    DyscomBackend,
    I24Acquisition,
    I24AcquisitionConfig,
    I24Channel,
)

from ..streaming import RealtimeEMGStreamer


class I24EMGSession:
    """Manage the complete I24 EMG hardware session."""

    def __init__(
        self,
        com_port: str,
        channels: tuple[I24Channel, ...] = (
            I24Channel.EMG1,
            I24Channel.EMG2,
        ),
        buffer_size: int = 20_000,
        chunk_duration_seconds: float = 0.020,
        queue_size: int = 10,
        read_timeout: float = 1.0,
        shutdown_timeout_seconds: float = 3.0,
    ):

        if not com_port:
            raise ValueError("COM port must not be empty.")

        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive.")

        if chunk_duration_seconds <= 0:
            raise ValueError(
                "chunk_duration_seconds must be positive."
            )

        if queue_size <= 0:
            raise ValueError("queue_size must be positive.")

        if read_timeout <= 0:
            raise ValueError("read_timeout must be positive.")

        if shutdown_timeout_seconds <= 0:
            raise ValueError(
                "shutdown_timeout_seconds must be positive."
            )

        self.com_port = com_port
        self.channels = channels

        self.buffer_size = buffer_size
        self.chunk_duration_seconds = chunk_duration_seconds
        self.queue_size = queue_size
        self.read_timeout = read_timeout

        self.shutdown_timeout_seconds = (
            shutdown_timeout_seconds
        )

        self.connection = None
        self.backend = None
        self.acquisition = None
        self.streamer = None

        self._measurement_powered_on = False
        self._initialized = False
        self._started = False
        self._closing = False

        self._cleanup_errors: list[str] = []

    # =====================================================
    # PROPERTIES
    # =====================================================

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def is_running(self) -> bool:
        return self._started

    @property
    def cleanup_errors(self) -> tuple[str, ...]:
        """Return errors encountered during hardware cleanup."""
        return tuple(self._cleanup_errors)

    @property
    def sampling_rate_hz(self) -> float:

        if not self._initialized:
            raise RuntimeError(
                "Session has not been initialized."
            )

        return (
            self.acquisition
            .sampling_info
            .sampling_rate_hz
        )

    # =====================================================
    # INITIALIZATION
    # =====================================================

    async def initialize(self) -> None:

        if self._initialized:
            return

        if self._closing:
            raise RuntimeError(
                "Cannot initialize while session is closing."
            )

        try:

            # ---------------------------------------------
            # Connect to I24
            # ---------------------------------------------

            self.connection = SerialPortConnection(
                self.com_port
            )

            self.connection.open()

            device = DeviceI24(
                self.connection
            )

            await device.initialize()

            # ---------------------------------------------
            # Initialize Dyscom backend
            # ---------------------------------------------

            dyscom = device.get_layer_dyscom()

            self.backend = DyscomBackend(
                dyscom
            )

            # ---------------------------------------------
            # Power measurement module
            # ---------------------------------------------

            await self.backend.power_on(
                DyscomPowerModuleType.MEASUREMENT
            )

            self._measurement_powered_on = True

            # ---------------------------------------------
            # Configure acquisition
            # ---------------------------------------------

            config = I24AcquisitionConfig(
                buffer_size=self.buffer_size,
                enabled_channels=self.channels,
            )

            init_params = config.init_params

            init_params.register_map_ads129x.config_register_1.output_data_rate = (
                Ads129xOutputDataRate.HR_MODE_4_KSPS__LP_MODE_2_KSPS
            )

            init_params.register_map_ads129x.config_register_1.power_mode = (
                Ads129xPowerMode.HIGH_RESOLUTION
            )

            # ---------------------------------------------
            # Create acquisition object
            # ---------------------------------------------

            self.acquisition = I24Acquisition(
                backend=self.backend,
                config=config,
            )

            await self.acquisition.initialize()

            # ---------------------------------------------
            # Create streamer
            # ---------------------------------------------

            self.streamer = RealtimeEMGStreamer(
                acquisition=self.acquisition,
                chunk_duration_seconds=(
                    self.chunk_duration_seconds
                ),
                queue_size=self.queue_size,
                read_timeout=self.read_timeout,
            )

            self._initialized = True

        except Exception:

            await self.close()

            raise

    # =====================================================
    # START
    # =====================================================

    async def start(self) -> None:

        if self._closing:
            raise RuntimeError(
                "Cannot start a session that is closing."
            )

        if not self._initialized:
            await self.initialize()

        if self._started:
            return

        try:

            await self.streamer.start()

            self._started = True

        except Exception:

            # A failed start may have partially started
            # physical acquisition. Attempt cleanup.

            try:
                await self.stop()

            except Exception:
                pass

            raise

    # =====================================================
    # GET CHUNK
    # =====================================================

    async def get_chunk(
        self,
        timeout: float | None = 1.0,
    ):

        if not self._started:
            raise RuntimeError(
                "Session is not running."
            )

        return await self.streamer.get_chunk(
            timeout=timeout
        )

    # =====================================================
    # INTERNAL TIMEOUT HELPER
    # =====================================================

    async def _run_with_timeout(
        self,
        operation,
        operation_name: str,
    ) -> None:
        """Execute an asynchronous cleanup operation with timeout."""

        await asyncio.wait_for(
            operation,
            timeout=self.shutdown_timeout_seconds,
        )

    # =====================================================
    # STOP
    # =====================================================

    async def stop(self) -> None:
        """
        Stop the streaming producer and physical acquisition.

        A direct acquisition stop is attempted if stopping the
        streamer fails or leaves acquisition running.
        """

        if self.streamer is None and self.acquisition is None:
            self._started = False
            return

        errors = []

        # ---------------------------------------------
        # Stop streaming
        # ---------------------------------------------

        if self.streamer is not None:

            try:

                await self._run_with_timeout(
                    self.streamer.stop(),
                    "streamer.stop",
                )

            except Exception as exc:

                message = (
                    f"Streamer stop failed: "
                    f"{type(exc).__name__}: {exc}"
                )

                errors.append(message)

        # ---------------------------------------------
        # Verify physical acquisition state
        # ---------------------------------------------

        acquisition_running = (
            self.acquisition is not None
            and getattr(
                self.acquisition,
                "is_running",
                False,
            )
        )

        # ---------------------------------------------
        # Fallback: stop acquisition directly
        # ---------------------------------------------

        if acquisition_running:

            try:

                await self._run_with_timeout(
                    self.acquisition.stop(),
                    "acquisition.stop",
                )

            except Exception as exc:

                errors.append(
                    f"Direct acquisition stop failed: "
                    f"{type(exc).__name__}: {exc}"
                )

        self._started = False

        if errors:

            raise RuntimeError(
                "I24 shutdown encountered errors: "
                + " | ".join(errors)
            )

    # =====================================================
    # CLOSE
    # =====================================================

    async def close(self) -> None:
        """
        Safely clean up all I24 hardware resources.

        Cleanup stages are independent: failure to stop
        streaming does not prevent attempts to power off
        the measurement module or close the serial connection.
        """

        if self._closing:
            return

        if (
            self.connection is None
            and self.backend is None
            and self.streamer is None
            and self.acquisition is None
        ):

            self._initialized = False
            self._started = False

            return

        self._closing = True
        self._cleanup_errors.clear()

        try:

            # -----------------------------------------
            # 1. Stop streaming and acquisition
            # -----------------------------------------

            try:

                await self.stop()

            except Exception as exc:

                self._cleanup_errors.append(
                    f"Streaming cleanup: {exc}"
                )

            # -----------------------------------------
            # 2. Ensure acquisition is stopped
            # -----------------------------------------

            if (
                self.acquisition is not None
                and getattr(
                    self.acquisition,
                    "is_running",
                    False,
                )
            ):

                try:

                    await self._run_with_timeout(
                        self.acquisition.stop(),
                        "acquisition.stop",
                    )

                except Exception as exc:

                    self._cleanup_errors.append(
                        f"Final acquisition stop: {exc}"
                    )

            # -----------------------------------------
            # 3. Power off measurement module
            # -----------------------------------------

            if (
                self.backend is not None
                and self._measurement_powered_on
            ):

                try:

                    await self._run_with_timeout(
                        self.backend.power_off(
                            DyscomPowerModuleType.MEASUREMENT
                        ),
                        "backend.power_off",
                    )

                except Exception as exc:

                    self._cleanup_errors.append(
                        f"Measurement module power-off: {exc}"
                    )

                finally:

                    self._measurement_powered_on = False

            # -----------------------------------------
            # 4. Close serial connection
            # -----------------------------------------

            if self.connection is not None:

                connection = self.connection

                try:

                    connection.close()

                except Exception as exc:

                    self._cleanup_errors.append(
                        f"Serial connection close: {exc}"
                    )

                finally:

                    self.connection = None

            # -----------------------------------------
            # 5. Reset session state
            # -----------------------------------------

            self._initialized = False
            self._started = False

        finally:

            self._closing = False

        # ---------------------------------------------
        # Report cleanup errors after all stages
        # ---------------------------------------------

        if self._cleanup_errors:

            raise RuntimeError(
                "I24 session cleanup completed with errors:\n"
                + "\n".join(self._cleanup_errors)
            )

    # =====================================================
    # ASYNC CONTEXT MANAGER
    # =====================================================

    async def __aenter__(self):

        await self.initialize()

        return self

    async def __aexit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        await self.close()
