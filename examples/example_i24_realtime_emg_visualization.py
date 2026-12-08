
"""
Example: I24 Real-Time EMG Visualization

Hardware:
    HASOMED I24
    EMG1 + EMG2
    Sampling rate: 4000 Hz

Architecture:
    I24 Hardware
        -> I24EMGSession
        -> RealtimeEMGStreamer
        -> EMG Processing Pipeline
        -> Bounded Display Queue
        -> LiveEMGPlot

Usage:
    python examples/example_i24_realtime_emg_visualization.py COM5

Optional arguments:
    --display-seconds 5
    --gui-update-ms 50
"""

from __future__ import annotations

import argparse
import sys

from i24_realtime_emg_measurement.visualization import (
    I24EMGVisualizer,
)


def positive_float(value: str) -> float:
    """Validate positive floating-point arguments."""

    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Value must be a number."
        ) from exc

    if result <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero."
        )

    return result


def positive_int(value: str) -> int:
    """Validate positive integer arguments."""

    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Value must be an integer."
        ) from exc

    if result <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero."
        )

    return result


def parse_arguments() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Real-time EMG acquisition and visualization "
            "using the HASOMED I24."
        )
    )

    parser.add_argument(
        "com_port",
        nargs="?",
        default="COM5",
        help="I24 serial port (default: COM5).",
    )

    parser.add_argument(
        "--display-seconds",
        type=positive_float,
        default=5.0,
        help="Signal history displayed in seconds (default: 5).",
    )

    parser.add_argument(
        "--gui-update-ms",
        type=positive_int,
        default=50,
        help="GUI data polling interval in milliseconds (default: 50).",
    )

    return parser.parse_args()


def main() -> int:

    args = parse_arguments()

    print("=" * 60)
    print("       I24 REAL-TIME EMG MEASUREMENT")
    print("=" * 60)

    print(f"COM Port:          {args.com_port}")
    print("EMG Channels:      EMG1, EMG2")
    print("Sampling Rate:     4000 Hz (configured target)")
    print(f"Display Duration:  {args.display_seconds} seconds")
    print(f"GUI Update:        {args.gui_update_ms} ms")
    print("=" * 60)

    visualizer = I24EMGVisualizer(
        com_port=args.com_port,
        channels=("EMG1", "EMG2"),
        display_seconds=args.display_seconds,
        gui_update_interval_ms=args.gui_update_ms,
    )

    print("\nStarting I24 EMG visualization...")
    print("Close the visualization window to stop acquisition.")
    print("Hardware cleanup will run after the close request.\n")

    try:

        visualizer.run()

    except KeyboardInterrupt:

        print("\nKeyboard interrupt received.")

        visualizer.stop()

        return 130

    except Exception as exc:

        print(
            f"\nI24 EMG visualization failed: "
            f"{type(exc).__name__}: {exc}"
        )

        return 1

    print("\nI24 EMG visualization terminated.")
    print("Application shutdown completed.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
