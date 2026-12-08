
"""
I24 RAW PACKET DIAGNOSTIC

Reads live packets directly from ScienceMode4/Dyscom.

No channel mapping, filtering, RMS or visualization.

Usage:
    python examples/example_i24_raw_packet_diagnostic.py COM5

    python examples/example_i24_raw_packet_diagnostic.py COM5 --duration 10

    python examples/example_i24_raw_packet_diagnostic.py COM5 --print-every 100
"""

import argparse
import asyncio
import math
import time

from science_mode_4 import DeviceI24, SerialPortConnection

from science_mode_4.dyscom.ads129x.ads129x_config_register_1 import (
    Ads129xOutputDataRate,
    Ads129xPowerMode,
)

from science_mode_4.dyscom.dyscom_types import DyscomPowerModuleType

from i24_realtime_emg_measurement.acquisition import (
    DyscomBackend,
    I24AcquisitionConfig,
    I24Channel,
)


async def main(com_port, duration, print_every):

    connection = None
    backend = None

    powered_on = False
    started = False

    packet_count = 0
    statistics = {}

    try:

        # 1. Connect to I24

        print(f"Connecting to {com_port}...")

        connection = SerialPortConnection(com_port)
        connection.open()

        device = DeviceI24(connection)
        await device.initialize()

        dyscom = device.get_layer_dyscom()
        backend = DyscomBackend(dyscom)

        # 2. Power measurement module

        await backend.power_on(
            DyscomPowerModuleType.MEASUREMENT
        )

        powered_on = True

        # 3. Configure hardware

        config = I24AcquisitionConfig(
            buffer_size=1000,
            enabled_channels=(
                I24Channel.EMG1,
                I24Channel.EMG2,
            ),
        )

        init_params = config.init_params

        ads = (
            init_params.register_map_ads129x
            .config_register_1
        )

        ads.output_data_rate = (
            Ads129xOutputDataRate.HR_MODE_4_KSPS__LP_MODE_2_KSPS
        )

        ads.power_mode = Ads129xPowerMode.HIGH_RESOLUTION

        await backend.initialize(init_params)

        print(
            f"Sampling rate: {backend.sampling_rate_hz} Hz"
        )

        # 4. Start hardware acquisition

        await backend.start()
        started = True

        print("\nRAW PACKET MONITOR STARTED")
        print("-" * 70)

        start_time = time.monotonic()
        deadline = start_time + duration

        # 5. Read raw packets directly

        while time.monotonic() < deadline:

            try:

                packet = await backend.get_live_packet(
                    timeout=0.5
                )

            except TimeoutError:

                print("WARNING: No live packet received.")
                continue

            packet_count += 1

            raw_samples = getattr(
                packet,
                "samples",
                None,
            )

            if raw_samples is None:
                continue

            # Update statistics for every packet position.

            for index, sample in enumerate(raw_samples):

                value = getattr(sample, "value", None)

                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue

                if not math.isfinite(value):
                    continue

                stat = statistics.setdefault(
                    index,
                    {
                        "count": 0,
                        "min": value,
                        "max": value,
                        "sum": 0.0,
                    },
                )

                stat["count"] += 1
                stat["min"] = min(stat["min"], value)
                stat["max"] = max(stat["max"], value)
                stat["sum"] += value

            # Print first packet and then every Nth packet.

            if packet_count == 1 or packet_count % print_every == 0:

                elapsed = time.monotonic() - start_time

                print(
                    f"\nPacket #{packet_count} "
                    f"| Time: {elapsed:.3f}s "
                    f"| Offset: {getattr(packet, 'time_offset', None)}"
                )

                for index, sample in enumerate(raw_samples):

                    print(
                        f"  samples[{index}] = "
                        f"{getattr(sample, 'value', None)!r} "
                        f"| Status: "
                        f"{getattr(sample, 'status', None)!r}"
                    )

        # 6. Summary

        elapsed = time.monotonic() - start_time

        print("\n" + "=" * 70)
        print("RAW PACKET STATISTICS")
        print("=" * 70)

        print(f"Total packets: {packet_count}")
        print(f"Duration: {elapsed:.2f} seconds")

        if elapsed > 0:
            print(
                f"Packet rate: {packet_count / elapsed:.2f} packets/s"
            )

        print("\nStatistics by raw packet position:")

        for index, stat in sorted(statistics.items()):

            mean = stat["sum"] / stat["count"]

            print(
                f"Index {index}: "
                f"Count={stat['count']}, "
                f"Min={stat['min']:.6g}, "
                f"Max={stat['max']:.6g}, "
                f"Mean={mean:.6g}"
            )

    finally:

        # 7. Hardware cleanup

        if backend is not None and started:

            try:
                await backend.stop()
                print("\nAcquisition stopped.")

            except Exception as exc:
                print(f"Stop warning: {exc}")

        if backend is not None and powered_on:

            try:
                await backend.power_off(
                    DyscomPowerModuleType.MEASUREMENT
                )

                print("Measurement module powered OFF.")

            except Exception as exc:
                print(f"Power-off warning: {exc}")

        if connection is not None:

            try:
                connection.close()
                print("Serial connection closed.")

            except Exception as exc:
                print(f"Connection warning: {exc}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("com_port")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--print-every", type=int, default=1000)

    args = parser.parse_args()

    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive")

    if args.print_every <= 0:
        parser.error("--print-every must be positive")

    try:
        asyncio.run(
            main(
                args.com_port,
                args.duration,
                args.print_every,
            )
        )

    except KeyboardInterrupt:
        print("\nDiagnostic interrupted.")
