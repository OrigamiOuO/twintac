# TwinTac: Digital Twin for Tactile Sensor Simulation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Smoke Test](https://img.shields.io/badge/test-8%2F8%20passed-brightgreen)](smoke_test.py)

**TwinTac** 是一个面向触觉传感器（tactile sensor）的数字孪生系统。本项目基于 **NVIDIA Isaac Gym** 的 Flex 物理引擎，实现软体传感器与刚性压头的高保真接触仿真，并通过 **Sim-to-Real 迁移学习**（MLP + 时序分类网络）将仿真知识迁移到真实传感器数据上。

> English: A digital twin framework for tactile sensors, featuring Isaac Gym-based soft-body simulation and Sim-to-Real transfer learning.

## 系统架构

```mermaid
flowchart LR
    subgraph Simulation["🔬 仿真 (Isaac Gym Flex)"]
        URDF["URDF 模型"] --> FEM["FEM 软体仿真"]
        SAMPLE["采样点生成"] --> FEM
        FEM --> SIM_DATA["仿真压力数据"]
    end

    subgraph Training["🧠 Sim-to-Real 迁移"]
        SIM_DATA --> MLP["MLP 映射网络"]
        REAL_DATA["真实传感器数据"] --> MLP
        MLP --> CLASS["时序分类网络"]
    end

    subgraph Reality["🤖 真实采集 (xArm)"]
        ARM["机械臂控制"] --> TAC["触觉传感器"]
        TAC --> FT["FT 力传感器"]
        FT --> REAL_DATA
    end

    style Simulation fill:#e3f2fd
    style Training fill:#fff3e0
    style Reality fill:#e8f5e9
```

## 项目结构

```
TwinTac/
├── README.md
├── LICENSE
├── smoke_test.py                 # 冒烟测试（验证代码完整性）
├── .gitignore
├── simulation/                    # 仿真采样代码
│   ├── sample.py                  # 单次仿真采样（主入口）
│   ├── sample_getMoreInfo.py      # 增强版仿真采样
│   ├── multi_sample.py            # 批量仿真采样
│   ├── video_sample.py            # 仿真可视化
│   ├── tetProcess.py              # 四面体网格预处理
│   └── dynamic_data.py            # 动态数据处理
│
├── training/                      # 模型训练代码
│   ├── MLP_train.py               # MLP Sim-to-Real 训练
│   ├── classification_net.py      # 触觉分类网络
│   ├── data_process.py            # 数据预处理 & 可视化
│   ├── drawNET.py                 # 网络结构可视化
│   └── old_data_process.py        # 旧版数据处理
│
├── reality/                       # 真实数据采集
│   └── real_data_sample.py        # xArm + 触觉传感器采集
│
├── tools/                         # 工具脚本
│   ├── genSamplePoint.py          # 采样点生成
│   ├── stl2msh.py                 # STL → MSH 格式转换
│   ├── msh2tet.py                 # MSH → TET 格式转换
│   └── draw_data_split.py         # 数据划分可视化
│
├── assets/                        # 3D 模型资源
│   ├── sensor/                    # 传感器 URDF + 网格
│   │   ├── sensor.urdf
│   │   ├── sensor_shell.STL
│   │   ├── sensor_volume.STL
│   │   ├── output_tet.tet
│   │   └── new_tet_info.pkl
│   └── indenters/                 # 压头 URDF + 网格
│       ├── cube.urdf / cube.STL
│       ├── triangle.urdf / triangle.STL
│       ├── 1_Cylinder.urdf / 1_Cylinder.STL
│       └── ... (共 11 种压头)
│
└── example/                       # 样例数据
    └── sample_list/               # 采样点列表示例
```

## 环境依赖

- **Python 3.8+**
- **NVIDIA Isaac Gym** (Preview Release 4+)
- **PyTorch** (CUDA 版本)
- **CUDA** 兼容的 NVIDIA GPU

```bash
# 安装 Isaac Gym
# 请从 NVIDIA 官方下载: https://developer.nvidia.com/isaac-gym
cd isaacgym/python
pip install -e .

# 安装其他依赖
pip install numpy scipy open3d matplotlib scikit-learn
```

## 快速开始

### 0. 冒烟测试

```bash
# 验证代码完整性（无需 Isaac Gym，快速模式）
python smoke_test.py --quick

# 完整测试（需要 rlgpu conda 环境，含训练验证）
conda activate rlgpu
python smoke_test.py
```

### 1. 运行单次仿真

```bash
python simulation/sample.py \
    --indenter_name cube \
    --pose "[-3.5, -11.5, -35]" \
    --time 3 \
    --scale 2 \
    --frequency 1
```

**参数说明：**

| 参数 | 类型 | 默认值 | 含义 |
|------|------|--------|------|
| `--indenter_name` | str | `cube` | 压头名称（对应 `assets/indenters/` 下的 URDF） |
| `--pose` | list | `[-3.5, -11.5, -35]` | 接触位姿 `[x, z, rotation]` |
| `--sample_id` | str | `1.1` | 采样编号 |
| `--time` | float | `5` | 采样时长（秒） |
| `--scale` | float | `3` | 运动幅度 |
| `--frequency` | float | `2` | 运动频率（Hz） |
| `--sample_method` | str | `Sinmove` | 运动模式 |

### 2. 批量仿真

```bash
# 先准备采样点列表（使用 genSamplePoint.py 生成）
python tools/genSamplePoint.py

# 运行批量采样
python simulation/multi_sample.py
```

### 3. 模型训练

```bash
# MLP Sim-to-Real 训练
# 请先将数据放入 data/train_data/ 目录
python training/MLP_train.py

# 触觉分类网络训练
python training/classification_net.py
```

## 数据格式

仿真输出为 `.pkl` 文件，包含以下字段：

```python
{
    'data': np.ndarray,        # 时序压力数据 [time_steps, num_sensors]
    'simulation': np.ndarray,  # 仿真压力特征
    'real': np.ndarray,        # 真实压力特征（Sim-to-Real 训练用）
    'meta': dict               # 元信息（压头类型、位姿等）
}
```

完整数据集可通过以下方式获取：[数据下载链接待补充]

## 可用的压头类型

| 参数值 | 形状 |
|--------|------|
| `cube` | 方块 |
| `triangle` | 三角 |
| `cube_cylinder` | 方块+圆柱 |
| `1_Cylinder` | 小圆柱 |
| `2_Middle_cylinder` | 中圆柱 |
| `3_Big_cylinder` | 大圆柱 |
| `4_Big_triangle` | 大三角 |
| `5_Big_cube` | 大方块 |
| `6_Big_X` | 大X形 |
| `7_Big_L` | 大L形 |

## 引用

如果本项目对你的研究有帮助，请引用：

```bibtex
@software{TwinTac,
  title = {TwinTac: Digital Twin for Tactile Sensor Simulation},
  author = {TwinTac Contributors},
  year = {2025},
  url = {https://github.com/your-org/TwinTac}
}
```

## 许可证

本项目代码基于 [MIT License](LICENSE) 开源。`assets/` 目录下的 3D 模型资源保留版权，仅限学术研究使用。

---

## 贡献

欢迎提交 Issue 和 Pull Request。运行 `python smoke_test.py` 确保代码通过测试。
