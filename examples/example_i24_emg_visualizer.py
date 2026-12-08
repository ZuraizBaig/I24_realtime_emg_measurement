from i24_realtime_emg_measurement.visualization import I24EMGVisualizer


def main():
    visualizer = I24EMGVisualizer(
        com_port="COM5",
        channels=("EMG1", "EMG2"),
        display_seconds=5.0,
    )

    print("Starting I24 Real-Time EMG Visualizer...")
    print("Close the visualization window to stop the measurement.")

    visualizer.run()


if __name__ == "__main__":
    main()