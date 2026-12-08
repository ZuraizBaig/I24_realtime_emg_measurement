
"""
Example: I24 Real-Time EMG Acquisition

Connects to the HASOMED I24, initializes the
measurement module and acquires simultaneous
EMG1 and EMG2 frames.

This example tests raw acquisition only.
No filtering, RMS processing or visualization
is performed yet.
"""

import asyncio
import sys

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

from i24_realtime_emg_measurement.acquisition import (
    DyscomBackend,
    I24Acquisition,
    I24AcquisitionConfig,
    I24Channel,
)


# =========================================================
# Acquisition Configuration
# =========================================================

BUFFER_SIZE = 10_000

NUMBER_OF_FRAMES = 20

EXPECTED_SAMPLING_RATE = 4000


# =========================================================
# Main Acquisition
# =========================================================

async def main(com_port: str) -> None:

    connection = None
    backend = None
    acquisition = None

    measurement_powered_on = False

    print("=" * 70)
    print("I24 REAL-TIME EMG ACQUISITION")
    print("=" * 70)

    print(f"\nCOM Port: {com_port}")

    try:

        # -------------------------------------------------
        # 1. Open serial connection
        # -------------------------------------------------

        print("\n[1] Opening serial connection...")

        connection = SerialPortConnection(com_port)

        connection.open()

        print("    Connection opened successfully.")

        # -------------------------------------------------
        # 2. Initialize I24 device
        # -------------------------------------------------

        print("\n[2] Initializing I24 device...")

        device = DeviceI24(connection)

        await device.initialize()

        print("    Device initialized successfully.")

        # -------------------------------------------------
        # 3. Obtain Dyscom communication layer
        # -------------------------------------------------

        print("\n[3] Accessing Dyscom layer...")

        dyscom = device.get_layer_dyscom()

        backend = DyscomBackend(dyscom)

        print("    DyscomBackend created.")

        # -------------------------------------------------
        # 4. Power on measurement module
        # -------------------------------------------------

        print("\n[4] Powering measurement module ON...")

        await backend.power_on(
            DyscomPowerModuleType.MEASUREMENT
        )

        measurement_powered_on = True

        print("    Measurement module powered ON.")

        # -------------------------------------------------
        # 5. Configure I24 acquisition
        # -------------------------------------------------

        print("\n[5] Configuring acquisition...")

        config = I24AcquisitionConfig(
            buffer_size=BUFFER_SIZE,
            enabled_channels=(
                I24Channel.EMG1,
                I24Channel.EMG2,
            ),
        )

        # -------------------------------------------------
        # 6. Configure ADS129x
        # -------------------------------------------------

        init_params = config.init_params

        init_params.register_map_ads129x.config_register_1.output_data_rate = (
            Ads129xOutputDataRate.HR_MODE_4_KSPS__LP_MODE_2_KSPS
        )

        init_params.register_map_ads129x.config_register_1.power_mode = (
            Ads129xPowerMode.HIGH_RESOLUTION
        )

        print("    ADS129x configured.")
        print("    Output data rate: 4 kSPS")
        print("    Power mode: HIGH_RESOLUTION")

        # -------------------------------------------------
        # 7. Create acquisition controller
        # -------------------------------------------------

        print("\n[6] Creating I24Acquisition...")

        acquisition = I24Acquisition(
            backend=backend,
            config=config,
        )

        print("    Acquisition controller created.")

        # -------------------------------------------------
        # 8. Initialize acquisition
        # -------------------------------------------------

        print("\n[7] Initializing acquisition...")

        await acquisition.initialize()

        sampling_rate = (
            acquisition.sampling_info.sampling_rate_hz
        )

        print(f"    Sampling rate: {sampling_rate} Hz")

        print(
            f"    Frequency enum: {backend.frequency_out}"
        )

        print(
            f"    Measurement ID: {backend.measurement_file_id}"
        )

        if sampling_rate != EXPECTED_SAMPLING_RATE:

            raise RuntimeError(
                f"Expected {EXPECTED_SAMPLING_RATE} Hz, "
                f"but I24 reported {sampling_rate} Hz."
            )

        # -------------------------------------------------
        # 9. Start acquisition
        # -------------------------------------------------

        print("\n[8] Starting EMG acquisition...")

        await acquisition.start()

        print("    Acquisition started.")

        # -------------------------------------------------
        # 10. Read live EMG frames
        # -------------------------------------------------

        print("\n[9] Reading live EMG data...")

        print("-" * 70)

        print(
            f"{'FRAME':<10}"
            f"{'EMG1':<20}"
            f"{'EMG2':<20}"
        )

        print("-" * 70)

        for index in range(NUMBER_OF_FRAMES):

            frame = await acquisition.read_frame(
                timeout=2.0
            )

            emg1 = frame.get_channel(
                I24Channel.EMG1
            )

            emg2 = frame.get_channel(
                I24Channel.EMG2
            )

            if emg1 is None or emg2 is None:

                raise RuntimeError(
                    "Expected both EMG1 and EMG2 samples."
                )

            print(
                f"{index + 1:<10}"
                f"{emg1.value:<20.6f}"
                f"{emg2.value:<20.6f}"
            )

        print("-" * 70)

        # -------------------------------------------------
        # 11. Acquisition statistics
        # -------------------------------------------------

        info = acquisition.sampling_info

        print("\n[10] Acquisition statistics")

        print(
            f"    Frames acquired: {info.number_of_samples}"
        )

        print(
            f"    Buffer length: {len(acquisition.buffer)}"
        )

        print(
            f"    Sampling rate: {info.sampling_rate_hz} Hz"
        )

        print(
            f"    Acquisition duration: "
            f"{info.duration_seconds:.6f} seconds"
        )

        print(
            f"    Dropped buffer frames: "
            f"{acquisition.buffer.dropped_frames}"
        )

        print("\n" + "=" * 70)
        print("I24 EMG ACQUISITION TEST PASSED")
        print("=" * 70)

    except Exception as exc:

        print("\n" + "=" * 70)
        print("I24 EMG ACQUISITION FAILED")
        print("=" * 70)

        print(f"{type(exc).__name__}: {exc}")

        raise

    finally:

        # -------------------------------------------------
        # 12. Stop acquisition
        # -------------------------------------------------

        if acquisition is not None and acquisition.is_running:

            try:

                print("\nStopping acquisition...")

                await acquisition.stop()

                print("    Acquisition stopped.")

            except Exception as exc:

                print(f"Warning while stopping: {exc}")

        # -------------------------------------------------
        # 13. Power off measurement module
        # -------------------------------------------------

        if backend is not None and measurement_powered_on:

            try:

                print("Powering measurement module OFF...")

                await backend.power_off(
                    DyscomPowerModuleType.MEASUREMENT
                )

                print("    Measurement module powered OFF.")

            except Exception as exc:

                print(f"Warning while powering off: {exc}")

        # -------------------------------------------------
        # 14. Close serial connection
        # -------------------------------------------------

        if connection is not None:

            try:

                connection.close()

                print("Serial connection closed.")

            except Exception as exc:

                print(f"Warning while closing connection: {exc}")

        print("I24 cleanup completed.")


# =========================================================
# Entry Point
# =========================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            "Usage: python examples/example_i24_emg_acquisition.py COM5"
        )

        sys.exit(1)

    asyncio.run(
        main(sys.argv[1])
    )
