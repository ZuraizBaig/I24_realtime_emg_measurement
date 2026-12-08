# I24 Real-Time EMG Measurement

A Python library for real-time electromyography (EMG) acquisition, signal processing, streaming, session management, and visualization using the **HASOMED I24 measurement device**.

## Overview

The library provides a modular workflow for acquiring and processing EMG signals in real time.

**Main capabilities**

- Real-time EMG acquisition from the HASOMED I24
- Selective acquisition of EMG1 and EMG2
- Configurable signal-processing pipeline
- Bandpass and notch filtering
- Full-wave rectification and RMS envelope calculation
- Asynchronous streaming with synchronized EMG chunks
- Bounded producer-consumer queue
- Stream statistics and dropped-chunk monitoring
- Real-time signal visualization
- Session management and controlled shutdown

## Architecture

The library is organized into five main modules:

| Module | Responsibility |
|---|---|
| `acquisition` | I24 hardware communication, channel selection, and EMG frame acquisition |
| `processing` | Filtering, rectification, RMS envelope, and processing pipeline |
| `streaming` | Asynchronous acquisition, chunk generation, and stream statistics |
| `session` | Management of an I24 EMG measurement session |
| `visualization` | Live EMG signal and envelope visualization |

## Requirements

- Python 3.10 or newer
- HASOMED I24 measurement device for hardware acquisition
- Appropriate serial-port access and device connection
- Optional visualization dependencies for graphical applications

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd I24_realtime_emg_measurement
```

Create and activate a virtual environment:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the library and its dependencies.

For hardware acquisition and visualization:

```bash
pip install -e ".[hardware,visualization]"
```

For development and testing as well:

```bash
pip install -e ".[hardware,visualization,dev]"
```

For processing-only applications:

```bash
pip install -e .
```

## Quick Start: Real-Time EMG Measurement

The simplest way to use the library with the I24 is through the minimalist example.

Connect the I24 device and identify its serial port. On Windows, this may be `COM5`.

Run:

```bash
python examples/example_realtime_emg_minimalist_code_for_users.py COM5
```

By default, the example acquires both EMG channels.

To acquire only EMG1:

```bash
python examples/example_realtime_emg_minimalist_code_for_users.py COM5 --channels EMG1
```

To acquire only EMG2:

```bash
python examples/example_realtime_emg_minimalist_code_for_users.py COM5 --channels EMG2
```

The example performs the following operations:

1. Configures the EMG processing parameters.
2. Connects to the I24 measurement device.
3. Acquires the selected EMG channel or channels.
4. Applies bandpass and 50 Hz notch filtering.
5. Performs rectification and calculates the RMS envelope.
6. Displays the signals in a real-time visualization window.

Close the visualization window to stop the measurement and release the device.

## Using the Library in Python

The library supports both top-level and modular imports.

### Top-level imports

```python
from i24_realtime_emg_measurement import (
    EMGProcessingConfig,
    RealtimeEMGProcessingPipeline,
    I24Acquisition,
    I24AcquisitionConfig,
    I24Channel,
    RealtimeEMGStreamer,
    I24EMGSession,
    I24EMGVisualizer,
)
```

### Modular imports

```python
from i24_realtime_emg_measurement.acquisition import (
    I24Acquisition,
    I24AcquisitionConfig,
    I24Channel,
)

from i24_realtime_emg_measurement.processing import (
    EMGProcessingConfig,
    RealtimeEMGProcessingPipeline,
)

from i24_realtime_emg_measurement.streaming import (
    RealtimeEMGStreamer,
)

from i24_realtime_emg_measurement.session import (
    I24EMGSession,
)

from i24_realtime_emg_measurement.visualization import (
    I24EMGVisualizer,
)
```

## Signal Processing Configuration

The processing pipeline can be configured using `EMGProcessingConfig`.

```python
from i24_realtime_emg_measurement.processing import (
    EMGProcessingConfig,
)

processing_config = EMGProcessingConfig(
    bandpass_low_hz=20.0,
    bandpass_high_hz=450.0,
    bandpass_order=4,

    notch_enabled=True,
    notch_frequency_hz=50.0,
    notch_quality_factor=30.0,

    rectification_enabled=True,
    rms_enabled=True,
    rms_window_ms=50.0,
)
```

The configuration provides control over:

- Bandpass filter cutoff frequencies and order
- Notch filter enablement, frequency, and quality factor
- Full-wave rectification
- RMS envelope calculation and window duration

The configured values are examples and should be selected according to the measurement application and signal characteristics.

## Examples

The `examples/` directory contains scripts demonstrating hardware acquisition, signal processing, streaming, and visualization.

| Example | Purpose |
|---|---|
| `example_realtime_emg_minimalist_code_for_users.py` | Minimal user-facing I24 acquisition, processing, and visualization |
| `example_i24_emg_acquisition.py` | I24 EMG acquisition |
| `example_i24_realtime_emg_stream.py` | Raw asynchronous EMG streaming and stream monitoring |
| `example_i24_realtime_emg_visualization.py` | Real-time I24 EMG visualization |
| `example_emg_full_pipeline_visualization_without_i24.py` | Processing and visualization using synthetic EMG data |
| `example_i24_dual_emg_hardware_validation.py` | Dual-channel hardware validation |
| `example_i24_dual_emg_processing_validation.py` | Dual-channel processing validation |
| `example_i24_emg1_hardware_validation.py` | EMG1 hardware validation |
| `example_i24_emg2_hardware_validation.py` | EMG2 hardware validation |
| `example_i24_raw_packet_diagnostic.py` | Raw packet diagnostics |
| `example_i24_visualizer_diagnostics.py` | Visualization diagnostics |
| `example_synthetic_gui_stress_test.py` | GUI stress testing with synthetic data |
| `example_i24_emg_minimal.py` | Minimal example launcher |
| `example_i24_emg_visualizer.py` | Visualizer example launcher |

For hardware examples, replace the serial port with the port assigned to your I24 device. Some examples are intended for diagnostics and validation rather than as starting points for application development.

## Running the Tests

Install the development dependencies:

```bash
pip install -e ".[hardware,visualization,dev]"
```

Run the complete test suite from the repository root:

```bash
python -m pytest
```

The tests cover acquisition, channel mapping, processing, streaming, session management, and visualization.

## Project Structure

```text
I24_realtime_emg_measurement/
│
├── examples/
│
├── src/
│   └── i24_realtime_emg_measurement/
│       ├── acquisition/
│       ├── processing/
│       ├── streaming/
│       ├── session/
│       ├── visualization/
│       └── __init__.py
│
├── tests/
│
├── .gitignore
└── pyproject.toml
```

## Notes

- Hardware acquisition requires a compatible HASOMED I24 device and the ScienceMode4 dependency.
- The visualization components require PySide6 and pyqtgraph.
- The library is designed for EMG acquisition and signal processing. It is not, by itself, a validated medical diagnostic system.
- Hardware examples should be run only when the device is connected and available.

## License

License information will be added once the project's publication and licensing permissions have been confirmed.
