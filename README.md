# UAV Ground Station V2 - Experimental 🛰️

> [!WARNING]
> **EXPERIMENTAL PROJECT**: This repository contains a ground station UI for real-time UAV telemetry and control. This project is provided "as-is" for research and education. Ensure all hardware is tethered or in a safe environment when performing auto-tuning.

## Technical Highlights
A modern, asynchronous ground station built with **Python** and **CustomTkinter**, designed for low-latency UDP telemetry and real-time control optimization.

*   **Auto-Tune (Twiddle Algorithm)**: Real-time PID optimization using a gradient-descent-style heuristic (Twiddle) to minimize gyro variance and tracking error.
*   **Vibration Analysis (FFT)**: Real-time spectral analysis of gyro data to identify mechanical resonance and motor imbalance, enabling precise DLPF tuning.
*   **Virtual Joysticks**: Custom-built UI handles for touch or mouse-based control.
*   **Asynchronous Architecture**: Separates high-frequency UDP telemetry reading from 60FPS UI rendering via `asyncio` and `threading`.
*   **Live Graphing**: High-speed telemetry visualization using Matplotlib integration.

## Features
- **Discovery**: Automatic UDP broadcast discovery of available UAVs.
- **Tuning**: Remote PID and DLPF (Filter Alpha) parameter adjustment.
- **Testing**: Individual motor testing and layout configuration.
- **FFT**: Spectral analysis focused on the 0-200Hz band for vibration troubleshooting.

## Requirements
- Python 3.10+
- `pip install customtkinter matplotlib numpy`

## License
MIT License. See [LICENSE](LICENSE) for details.
