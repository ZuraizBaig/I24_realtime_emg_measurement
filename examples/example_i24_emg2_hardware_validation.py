"""Validate the I24 EMG2-only configuration against the fixed packet layout.

Run:
    python examples/example_i24_emg2_hardware_validation.py COM5 --frames 1000

Fixed packet layout:
    samples[0] = BI
    samples[1] = EMG1
    samples[2] = EMG2
    samples[3] = BREATHING
    samples[4] = UNUSED / reserved

ScienceMode4 sample.signal_type is not used for channel identification.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
from collections import Counter
from typing import Any

from science_mode_4 import DeviceI24, SerialPortConnection
from science_mode_4.dyscom.ads129x.ads129x_config_register_1 import (
    Ads129xOutputDataRate,
    Ads129xPowerMode,
)
from science_mode_4.dyscom.dyscom_types import DyscomPowerModuleType

from i24_realtime_emg_measurement.acquisition import (
    DyscomBackend,
    I24Acquisition,
    I24AcquisitionConfig,
    I24Channel,
)


EXPECTED_SAMPLING_RATE_HZ = 4000


def describe_sample(index: int, sample: Any) -> str:
    return (
        f"samples[{index}]: "
        f"value={float(sample.value): .7f}, "
        f"status={getattr(sample, 'status', None)!r}"
    )


async def run_test(com_port: str, frame_count: int) -> int:
    connection = None
    backend = None
    acquisition = None
    measurement_powered_on = False

    print("=" * 72)
    print("I24 HARDWARE VALIDATION — EMG2 ONLY")
    print("=" * 72)
    print(f"COM port: {com_port}")
    print("Requested hardware signals: BI + EMG2 + BREATHING")
    print(
        "Fixed packet layout: "
        "BI[0], EMG1[1], EMG2[2], BREATHING[3], UNUSED[4]"
    )
    print("sample.signal_type will NOT be used for channel identification.")

    try:
        print("\n[1/6] Opening serial connection...")
        connection = SerialPortConnection(com_port)
        connection.open()

        print("[2/6] Initializing I24 device...")
        device = DeviceI24(connection)
        await device.initialize()

        print("[3/6] Powering measurement module...")
        backend = DyscomBackend(device.get_layer_dyscom())
        await backend.power_on(DyscomPowerModuleType.MEASUREMENT)
        measurement_powered_on = True

        print("[4/6] Configuring EMG2 only...")

        config = I24AcquisitionConfig(
            buffer_size=max(frame_count + 10, 1000),
            enabled_channels=(I24Channel.EMG2,),
            include_bi=True,
            include_breathing=True,
        )

        init_params = config.init_params

        init_params.register_map_ads129x.config_register_1.output_data_rate = (
            Ads129xOutputDataRate.HR_MODE_4_KSPS__LP_MODE_2_KSPS
        )

        init_params.register_map_ads129x.config_register_1.power_mode = (
            Ads129xPowerMode.HIGH_RESOLUTION
        )

        requested = [
            getattr(item, "name", str(item))
            for item in config.configured_signal_types
        ]

        sent = [
            getattr(item, "name", str(item))
            for item in init_params.signal_type
        ]

        print(f"  Config-selected signals: {requested}")
        print(f"  InitParams.signal_type:   {sent}")

        if sent != ["BI", "EMG_2", "BREATHING"]:
            raise RuntimeError(
                f"Unexpected hardware init signal list: {sent!r}"
            )

        acquisition = I24Acquisition(
            backend=backend,
            config=config,
        )

        print("[5/6] Initializing and starting acquisition...")

        await acquisition.initialize()

        sampling_rate = acquisition.sampling_info.sampling_rate_hz

        print(f"  Sampling rate: {sampling_rate:g} Hz")

        if sampling_rate != EXPECTED_SAMPLING_RATE_HZ:
            raise RuntimeError(
                f"Expected 4000 Hz, received {sampling_rate:g} Hz"
            )

        await acquisition.start()

        raw_packet = await backend.get_live_packet(timeout=2.0)
        raw_samples = list(raw_packet.samples)

        print(f"  Raw packet channel count: {raw_packet.number_of_channels}")
        print(f"  Raw packet sample slots: {len(raw_samples)}")

        for index, sample in enumerate(raw_samples):
            print("  " + describe_sample(index, sample))

        if len(raw_samples) < 4:
            raise RuntimeError(
                f"Expected at least four fixed I24 packet positions, "
                f"got {len(raw_samples)}"
            )

        print(
            f"  Fixed EMG2 slot [2] value: "
            f"{float(raw_samples[2].value):.7f}"
        )

        print(
            f"  EMG1 slot [1] is not decoded in this configuration; "
            f"raw value={float(raw_samples[1].value):.7f}"
        )

        print(f"[6/6] Reading {frame_count} decoded frames...")

        values: list[float] = []
        index_counts: Counter[int] = Counter()

        for frame_number in range(frame_count):
            frame = await acquisition.read_frame(timeout=2.0)

            if len(frame.samples) != 1:
                raise RuntimeError(
                    f"Frame {frame_number + 1}: expected one decoded "
                    f"channel, received "
                    f"{[item.channel.value for item in frame.samples]}"
                )

            emg2 = frame.get_channel(I24Channel.EMG2)

            if emg2 is None:
                raise RuntimeError(
                    f"Frame {frame_number + 1}: EMG2 missing"
                )

            if emg2.packet_index != 2:
                raise RuntimeError(
                    f"Frame {frame_number + 1}: EMG2 mapped to packet "
                    f"index {emg2.packet_index}, expected fixed slot 2"
                )

            if emg2.signal_type != "EMG_2":
                raise RuntimeError(
                    f"Unexpected logical signal label: {emg2.signal_type!r}"
                )

            values.append(emg2.value)
            index_counts[emg2.packet_index] += 1

            if frame_number < 5:
                print(
                    f"  Frame {frame_number + 1}: "
                    f"EMG2={emg2.value:.7f}, "
                    f"packet_index={emg2.packet_index}"
                )

        print("\n" + "-" * 72)
        print("RESULT: PASS")
        print(f"  Hardware initialization requested: {sent}")
        print("  Decoder returned EMG2 only.")
        print("  EMG2 consistently came from fixed packet slot [2].")
        print("  EMG1 slot [1] was not exposed by the EMG2-only decoder.")
        print(
            f"  Frames: {len(values)} | "
            f"packet index counts: {dict(index_counts)}"
        )
        print(f"  Min: {min(values):.7f}")
        print(f"  Max: {max(values):.7f}")
        print(f"  Mean: {statistics.fmean(values):.7f}")
        print(f"  Std: {statistics.pstdev(values):.7f}")

        print(
            "\nNote: this verifies the requested init configuration "
            "and software decoding."
        )
        print(
            "It does not claim the fixed raw packet slot [1] "
            "disappears from the device packet."
        )

        return 0

    except Exception as exc:
        print("\nRESULT: FAIL")
        print(f"{type(exc).__name__}: {exc}")
        raise

    finally:
        print("\nCleaning up hardware...")

        if acquisition is not None and acquisition.is_running:
            try:
                await acquisition.stop()
                print("  Acquisition stopped.")
            except Exception as exc:
                print(f"  WARNING: acquisition stop failed: {exc}")

        if backend is not None and measurement_powered_on:
            try:
                await backend.power_off(
                    DyscomPowerModuleType.MEASUREMENT
                )
                print("  Measurement module powered OFF.")
            except Exception as exc:
                print(f"  WARNING: power-off failed: {exc}")

        if connection is not None:
            try:
                connection.close()
                print("  Serial connection closed.")
            except Exception as exc:
                print(f"  WARNING: serial close failed: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "com_port",
        help="I24 serial port, e.g. COM5",
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=1000,
        help="Number of EMG frames to validate",
    )

    args = parser.parse_args()

    if args.frames <= 0:
        parser.error("--frames must be a positive integer")

    return asyncio.run(
        run_test(args.com_port, args.frames)
    )


if __name__ == "__main__":
    raise SystemExit(main())