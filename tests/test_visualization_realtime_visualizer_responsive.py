from i24_realtime_emg_measurement.visualization.realtime_visualizer import I24EMGVisualizer


def test_default_gui_batch_is_bounded_for_responsiveness():
    visualizer = I24EMGVisualizer(com_port="COM5")
    assert visualizer.max_gui_chunks_per_update == 10
