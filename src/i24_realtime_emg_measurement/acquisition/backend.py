
"""
I24 Real-Time EMG Measurement
Dyscom Hardware Backend

Adapter between ScienceMode4 Dyscom and
the I24 real-time EMG acquisition library.

This class handles hardware communication only.
EMG signal interpretation belongs to I24Acquisition.
"""

from __future__ import annotations

import asyncio
import math
from typing import Optional

from science_mode_4.dyscom.dyscom_init import (
    DyscomInitParams,
    DyscomInitResult,
)

from science_mode_4.dyscom.dyscom_layer import (
    LayerDyscom,
)

from science_mode_4.dyscom.dyscom_send_live_data import (
    PacketDyscomSendLiveData,
)

from science_mode_4.dyscom.dyscom_types import (
    DyscomFrequencyOut,
    DyscomPowerModulePowerType,
    DyscomPowerModuleType,
)

from science_mode_4.protocol.commands import Commands


class DyscomBackend:
    """
    Hardware communication adapter for the HASOMED I24.

    ScienceMode4 handles the underlying communication
    and protocol.

    Responsibilities:
        - I24 measurement module power control
        - Dyscom initialization
        - Acquisition start/stop
        - Raw live-data packet retrieval
        - Initialization information
        - Device-reported sampling frequency
        - ADS129x register information

    This class does not interpret EMG channels.
    """

    # =====================================================
    # Device Sampling Frequency Mapping
    # =====================================================

    _FREQUENCY_MAP: dict[DyscomFrequencyOut, int] = {

        DyscomFrequencyOut.SAMPLES_PER_SECOND_32K: 32_000,
        DyscomFrequencyOut.SAMPLES_PER_SECOND_16K: 16_000,
        DyscomFrequencyOut.SAMPLES_PER_SECOND_8K: 8_000,
        DyscomFrequencyOut.SAMPLES_PER_SECOND_4K: 4_000,
        DyscomFrequencyOut.SAMPLES_PER_SECOND_2K: 2_000,
        DyscomFrequencyOut.SAMPLES_PER_SECOND_1K: 1_000,
        DyscomFrequencyOut.SAMPLES_PER_SECOND_500: 500,
        DyscomFrequencyOut.SAMPLES_PER_SECOND_250: 250,
    }

    def __init__(
        self,
        dyscom: LayerDyscom,
    ) -> None:

        self._dyscom = dyscom

        self._init_result: Optional[
            DyscomInitResult
        ] = None

        self._running = False

    # =====================================================
    # Power Management
    # =====================================================

    async def power_on(
        self,
        module: DyscomPowerModuleType,
    ) -> None:
        """
        Switch on an I24 measurement module.
        """

        await self._dyscom.power_module(
            module,
            DyscomPowerModulePowerType.SWITCH_ON,
        )

    async def power_off(
        self,
        module: DyscomPowerModuleType,
    ) -> None:
        """
        Switch off an I24 measurement module.
        """

        if self._running:
            raise RuntimeError(
                "Stop acquisition before powering off the module."
            )

        await self._dyscom.power_module(
            module,
            DyscomPowerModulePowerType.SWITCH_OFF,
        )

    # =====================================================
    # Hardware Initialization
    # =====================================================

    async def initialize(
        self,
        params: DyscomInitParams,
    ) -> DyscomInitResult:
        """
        Initialize the I24 using the supplied Dyscom
        initialization parameters.

        The initialization result provides device-reported
        information, including:

            - ADS129x register map
            - Measurement file ID
            - Initialization information
            - Output sampling frequency
        """

        if self._running:
            raise RuntimeError(
                "Cannot initialize I24 while acquisition is running."
            )

        if not isinstance(params, DyscomInitParams):
            raise TypeError(
                "params must be a DyscomInitParams object."
            )

        self._init_result = await self._dyscom.init(
            params
        )

        return self._init_result

    # =====================================================
    # Acquisition Control
    # =====================================================

    async def start(self) -> None:
        """
        Start I24 live acquisition.
        """

        if self._init_result is None:
            raise RuntimeError(
                "Dyscom must be initialized before acquisition can start."
            )

        if self._running:
            return

        await self._dyscom.start()

        self._running = True

    async def stop(self) -> None:
        """
        Stop I24 live acquisition.
        """

        if not self._running:
            return

        await self._dyscom.stop()

        self._running = False

    # =====================================================
    # Live Data Retrieval
    # =====================================================

    async def get_live_packet(
        self,
        timeout: float = 1.0,
    ) -> PacketDyscomSendLiveData:
        """
        Retrieve the next valid I24 live-data packet.

        Only DL_SEND_LIVE_DATA packets are returned.

        Other packet types are ignored.

        Args:
            timeout:
                Maximum waiting time in seconds.

        Returns:
            PacketDyscomSendLiveData

        Raises:
            RuntimeError:
                If acquisition is not running.

            ValueError:
                If timeout is invalid.

            TimeoutError:
                If no live-data packet is received
                within the specified time.
        """

        if not self._running:
            raise RuntimeError(
                "Live acquisition is not running."
            )

        # -------------------------------------------------
        # Validate timeout
        # -------------------------------------------------

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError(
                "timeout must be a finite positive number."
            )

        loop = asyncio.get_running_loop()

        deadline = loop.time() + timeout

        # -------------------------------------------------
        # Poll the ScienceMode4 packet buffer
        # -------------------------------------------------

        while True:

            packet = (
                self._dyscom
                .packet_buffer
                .get_packet_from_buffer()
            )

            if packet is not None:

                if (
                    packet.command == Commands.DL_SEND_LIVE_DATA
                    and isinstance(
                        packet,
                        PacketDyscomSendLiveData,
                    )
                ):

                    return packet

            # ---------------------------------------------
            # Check remaining timeout
            # ---------------------------------------------

            remaining = deadline - loop.time()

            if remaining <= 0:
                break

            # Avoid continuously blocking the event loop.
            await asyncio.sleep(
                min(0.001, remaining)
            )

        raise TimeoutError(
            "No I24 live-data packet received within "
            f"{timeout:.3f} seconds."
        )

    # =====================================================
    # Initialization Information
    # =====================================================

    @property
    def init_result(
        self,
    ) -> Optional[DyscomInitResult]:
        """
        Return the most recent I24 initialization result.
        """

        return self._init_result

    @property
    def frequency_out(
        self,
    ) -> Optional[DyscomFrequencyOut]:
        """
        Return the output frequency enum reported by I24.
        """

        if self._init_result is None:
            return None

        return self._init_result.frequency_out

    @property
    def sampling_rate_hz(
        self,
    ) -> Optional[int]:
        """
        Return the device-reported sampling frequency in Hz.

        This value is obtained from the Dyscom
        initialization response.
        """

        frequency = self.frequency_out

        if frequency is None:
            return None

        try:
            return self._FREQUENCY_MAP[frequency]

        except KeyError as exc:

            raise ValueError(
                f"Unsupported I24 frequency: {frequency!r}"
            ) from exc

    @property
    def ads129x(self):
        """
        Return the ADS129x register map reported by I24.
        """

        if self._init_result is None:
            return None

        return self._init_result.register_map_ads129x

    @property
    def measurement_file_id(
        self,
    ) -> Optional[str]:
        """
        Return the measurement file ID reported by I24.
        """

        if self._init_result is None:
            return None

        return self._init_result.measurement_file_id

    # =====================================================
    # Runtime Status
    # =====================================================

    @property
    def is_running(self) -> bool:
        """
        Return True when live acquisition is active.
        """

        return self._running

    @property
    def is_initialized(self) -> bool:
        """
        Return True if the hardware initialization
        has completed successfully.
        """

        return self._init_result is not None
