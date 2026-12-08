"""
Minimal user example: acquire, process, and display I24 EMG in real time.

Run from the repository root:

    python examples/example_realtime_emg_minimalist_code_for_users.py COM5

Use one channel:

    python examples/example_realtime_emg_minimalist_code_for_users.py --channels EMG1

Use both channels (default):

    python examples/example_realtime_emg_minimalist_code_for_users.py --channels EMG1,EMG2

What this example does:
    1. Connects to the I24 measurement device.
    2. Acquires the selected EMG channel(s).
    3. Applies bandpass and 50 Hz notch filtering.
    4. Calculates the RMS envelope.
    5. Displays filtered EMG and RMS in a live window.

Close the window to stop acquisition and release the device.
"""

from __future__ import annotations

import argparse

from i24_realtime_emg_measurement.processing import EMGProcessingConfig
from i24_realtime_emg_measurement.visualization.realtime_visualizer import (
    I24EMGVisualizer,
)


def parse_arguments() -> argparse.Namespace:
    """Read the serial port and selected EMG channels from the command line."""

    parser = argparse.ArgumentParser(
        description="Display live EMG from a HASOMED I24 measurement device."
    )

    # Windows example: COM5. Use the serial port assigned to your I24 device.
    parser.add_argument(
        "com_port",
        help="I24 serial port, for example COM5.",
    )

    # Supported values: EMG1, EMG2, or EMG1,EMG2.
    parser.add_argument(
        "--channels",
        default="EMG1,EMG2",
        help="Channels to acquire: EMG1, EMG2, or EMG1,EMG2 (default).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    # ---------------------------------------------------------
    # 1. Configure signal processing
    # ---------------------------------------------------------
    # These are example settings. Adjust them to your application
    # and signal characteristics when needed.
    processing = EMGProcessingConfig(
        bandpass_low_hz=20.0,          # Lower bandpass cutoff
        bandpass_high_hz=450.0,        # Upper bandpass cutoff
        bandpass_order=4,              # Butterworth filter order
        notch_enabled=True,            # Enable mains interference rejection
        notch_frequency_hz=50.0,       # 50 Hz mains frequency (Germany)
        notch_quality_factor=30.0,     # Notch filter Q factor
        rectification_enabled=True,    # Full-wave rectification
        rms_enabled=True,              # Calculate the RMS envelope
        rms_window_ms=50.0,            # RMS window length
    )

    # ---------------------------------------------------------
    # 2. Create the real-time visualizer
    # ---------------------------------------------------------
    visualizer = I24EMGVisualizer(
        com_port=args.com_port,
        channels=args.channels,
        processing_config=processing,
        display_seconds=5.0,            # Show the latest 5 seconds
        chunk_duration_ms=20.0,         # Acquisition chunk duration
    )

    print("Starting I24 real-time EMG measurement...")
    print(f"Serial port: {args.com_port}")
    print(f"Selected channels: {args.channels}")
    print("Close the plot window to stop the measurement.")

    # ---------------------------------------------------------
    # 3. Start acquisition, processing, and live visualization
    # ---------------------------------------------------------
    # run() blocks while the GUI is open. The visualizer manages
    # its acquisition worker and performs hardware cleanup on close.
    try:
        visualizer.run()
    except KeyboardInterrupt:
        # Also request a clean stop if Ctrl+C is used in the terminal.
        visualizer.stop()
        print("\nStop requested.")


if __name__ == "__main__":
    main()
