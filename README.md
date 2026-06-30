# TwinTac: Digital Twin for Tactile Sensor Simulation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Smoke Test](https://img.shields.io/badge/test-8%2F8%20passed-brightgreen)](smoke_test.py)

**TwinTac** is a digital twin framework for tactile sensors. It leverages **NVIDIA Isaac Gym**'s Flex physics engine for high-fidelity soft-body contact simulation, and employs **Sim-to-Real transfer learning** (MLP + temporal classification) to bridge the gap between simulation and real-world tactile perception.

> :cn: **中文文档：[README_CN.md](README_CN.md)**

## System Architecture

```mermaid
flowchart LR
    subgraph Simulation["🔬 Simulation (Isaac Gym Flex)"]
        URDF["URDF Models"] --> FEM["FEM Soft-body Sim"]
        SAMPLE["Sample Points"] --> FEM
        FEM --> SIM_DATA["Simulated Pressure"]
    end

    subgraph Training["🧠 Sim-to-Real Transfer"]
        SIM_DATA --> MLP["MLP Mapping Network"]
        REAL_DATA["Real Sensor Data"] --> MLP
        MLP --> CLASS["Temporal Classifier"]
    end

    subgraph Reality["🤖 Real-World Collection (xArm)"]
        ARM["Robot Control"] --> TAC["Tactile Sensor"]
        TAC --> FT["FT Force Sensor"]
        FT --> REAL_DATA
    end

    style Simulation fill:#e3f2fd
    style Training fill:#fff3e0
    style Reality fill:#e8f5e9
```

## Project Structure

```
TwinTac/
├── README.md                     # English documentation
├── README_CN.md                  # 中文文档
├── LICENSE                       # MIT License
├── smoke_test.py                 # Code integrity validation
├── .gitignore
│
├── simulation/                   # Simulation & data generation
│   ├── sample.py                 # Single-run simulation (main entry)
│   ├── sample_getMoreInfo.py     # Enhanced simulation
│   ├── multi_sample.py           # Batch simulation
│   ├── video_sample.py           # Simulation visualization
│   ├── tetProcess.py             # Tetrahedral mesh preprocessing
│   └── dynamic_data.py           # Dynamic data processing
│
├── training/                     # Neural network training
│   ├── MLP_train.py              # MLP Sim-to-Real training
│   ├── classification_net.py     # Tactile classification network
│   ├── data_process.py           # Data preprocessing & visualization
│   ├── drawNET.py                # Network architecture visualization
│   └── old_data_process.py       # Legacy data processing
│
├── reality/                      # Real-world data collection
│   └── real_data_sample.py       # xArm + tactile sensor acquisition
│
├── tools/                        # Utility scripts
│   ├── genSamplePoint.py         # Sample point generation
│   ├── stl2msh.py                # STL → MSH format conversion
│   ├── msh2tet.py                # MSH → TET format conversion
│   └── draw_data_split.py        # Dataset split visualization
│
├── assets/                       # 3D model resources
│   ├── sensor/                   # Sensor URDF + meshes
│   │   ├── sensor.urdf
│   │   ├── sensor_shell.STL
│   │   ├── sensor_volume.STL
│   │   ├── output_tet.tet
│   │   └── new_tet_info.pkl
│   └── indenters/                # Indenter URDFs + meshes
│       ├── cube.urdf / cube.STL
│       ├── triangle.urdf / triangle.STL
│       └── ... (10 indenter types)
│
└── example/                      # Example data
    └── sample_list/              # Sample point list
```

## Prerequisites

- **Python 3.8+**
- **NVIDIA Isaac Gym** (Preview Release 4+)
- **PyTorch** (with CUDA)
- **CUDA-compatible NVIDIA GPU**

```bash
# Install Isaac Gym
# Download from: https://developer.nvidia.com/isaac-gym
cd isaacgym/python
pip install -e .

# Install other dependencies
pip install numpy scipy open3d matplotlib scikit-learn
```

## Quick Start

### 0. Smoke Test

```bash
# Verify code integrity (no Isaac Gym required)
python smoke_test.py --quick

# Full test (requires rlgpu conda env with PyTorch)
conda activate rlgpu
python smoke_test.py
```

### 1. Run a Single Simulation

```bash
python simulation/sample.py \
    --indenter_name cube \
    --pose "[-3.5, -11.5, -35]" \
    --time 3 \
    --scale 2 \
    --frequency 1
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--indenter_name` | str | `cube` | Indenter name (matches URDF in `assets/indenters/`) |
| `--pose` | list | `[-3.5, -11.5, -35]` | Contact pose `[x, z, rotation]` |
| `--sample_id` | str | `1.1` | Sample identifier |
| `--time` | float | `5` | Sample duration (seconds) |
| `--scale` | float | `3` | Motion amplitude |
| `--frequency` | float | `2` | Motion frequency (Hz) |
| `--sample_method` | str | `Sinmove` | Motion pattern |

### 2. Batch Simulation

```bash
# Generate sample point list
python tools/genSamplePoint.py

# Run batch simulation
python simulation/multi_sample.py
```

### 3. Model Training

```bash
# MLP Sim-to-Real training
# Place your data in data/train_data/ first
python training/MLP_train.py

# Tactile classification training
python training/classification_net.py
```

## Data Format

Simulation output is stored as `.pkl` files:

```python
{
    'data': np.ndarray,        # Time-series pressure [time_steps, num_sensors]
    'simulation': np.ndarray,  # Simulated pressure features
    'real': np.ndarray,        # Real pressure features (for Sim-to-Real)
    'meta': dict               # Metadata (indenter type, pose, etc.)
}
```

Full datasets are available at: *[download link to be added]*

## Available Indenters

| Parameter | Shape |
|-----------|-------|
| `cube` | Cube |
| `triangle` | Triangle |
| `cube_cylinder` | Cube + Cylinder |
| `1_Cylinder` | Small Cylinder |
| `2_Middle_cylinder` | Medium Cylinder |
| `3_Big_cylinder` | Large Cylinder |
| `4_Big_triangle` | Large Triangle |
| `5_Big_cube` | Large Cube |
| `6_Big_X` | Large X-shape |
| `7_Big_L` | Large L-shape |

## Citation

If you find this work useful, please cite:

```bibtex
@software{TwinTac,
  title = {TwinTac: Digital Twin for Tactile Sensor Simulation},
  author = {TwinTac Contributors},
  year = {2025},
  url = {https://github.com/your-org/TwinTac}
}
```

## License

Code is released under the [MIT License](LICENSE). 3D model assets in `assets/` are provided for academic research use only.

---

## Contributing

Issues and pull requests are welcome. Run `python smoke_test.py` to verify your changes pass all tests.
