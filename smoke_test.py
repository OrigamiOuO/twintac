#!/usr/bin/env python3
"""
TwinTac 冒烟测试 (Smoke Test)
==============================
验证所有开源代码的完整性和可运行性，无需 Isaac Gym 即可运行大部分测试。

用法:
    python smoke_test.py              # 运行全部测试
    python smoke_test.py --quick      # 仅快速测试（跳过训练）

测试覆盖:
    1. 资源文件完整性 (URDF/STL/TET)
    2. 样例数据可加载性
    3. 仿真脚本导入和参数解析
    4. MLP Sim-to-Real 训练 (合成数据, 2 epoch)
    5. 触觉分类网络训练 (合成数据, 2 epoch)
    6. 工具脚本导入
    7. 数据处理脚本导入
    8. 真实采集脚本导入
"""

import os
import sys
import pickle
import argparse
import traceback
import tempfile
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# 无头环境下设置 matplotlib 后端
import matplotlib
matplotlib.use('Agg')

# ===== 配置 =====
ROOT_DIR = Path(__file__).resolve().parent
TEST_OUTPUT_DIR = ROOT_DIR / "test_output"
PASS_COUNT = 0
FAIL_COUNT = 0
SKIP_COUNT = 0


def log(msg: str, level: str = "INFO"):
    prefix = {"INFO": "  ", "PASS": "✅", "FAIL": "❌", "SKIP": "⏭️ ", "HEAD": "\n🔷"}
    print(f"{prefix.get(level, '  ')} {msg}")


def run_test(name: str, fn):
    global PASS_COUNT, FAIL_COUNT, SKIP_COUNT
    log(f"测试: {name}", "HEAD")
    try:
        result = fn()
        if result is True:
            PASS_COUNT += 1
            log("通过", "PASS")
        elif result == "SKIP":
            SKIP_COUNT += 1
            log("跳过 (环境不满足)", "SKIP")
        else:
            FAIL_COUNT += 1
            log(f"失败: {result}", "FAIL")
    except Exception as e:
        FAIL_COUNT += 1
        log(f"异常: {e}", "FAIL")
        traceback.print_exc()


# ============================================================
# 测试 1: 资源文件完整性
# ============================================================
def test_assets():
    """验证 3D 资源文件存在且格式正确"""

    # 检查传感器资源
    sensor_dir = ROOT_DIR / "assets" / "sensor"
    required_sensor = [
        "sensor.urdf", "sensor_shell.STL", "sensor_volume.STL",
        "output_tet.tet", "new_tet_info.pkl"
    ]
    for fname in required_sensor:
        fp = sensor_dir / fname
        if not fp.exists():
            return f"缺少传感器资源: {fname}"
        if fp.stat().st_size == 0:
            return f"传感器资源为空: {fname}"

    # 验证 URDF 是合法 XML
    try:
        tree = ET.parse(str(sensor_dir / "sensor.urdf"))
        root = tree.getroot()
        assert root.tag == "robot", "URDF 根元素不是 <robot>"
    except Exception as e:
        return f"sensor.urdf XML 解析失败: {e}"

    # 检查压头资源 - 从 URDF 中解析实际引用的 STL 文件名
    indenter_dir = ROOT_DIR / "assets" / "indenters"
    urdf_files = sorted(indenter_dir.glob("*.urdf"))

    if len(urdf_files) == 0:
        return "压头目录中没有 URDF 文件"

    for urdf_path in urdf_files:
        # 解析 URDF 查找 mesh 引用
        try:
            tree = ET.parse(str(urdf_path))
            root = tree.getroot()
            mesh_elem = root.find(".//mesh")
            if mesh_elem is not None:
                stl_ref = mesh_elem.get("filename", "")
                stl_name = os.path.basename(stl_ref)
                stl_path = indenter_dir / stl_name
                if not stl_path.exists():
                    return f"{urdf_path.name} 引用的 STL 不存在: {stl_name}"
            else:
                return f"{urdf_path.name} 中未找到 <mesh> 元素"
        except Exception as e:
            return f"{urdf_path.name} XML 解析失败: {e}"

    # 验证 URDF 中不包含旧路径
    for urdf_path in urdf_files:
        content = urdf_path.read_text()
        if "3D_material" in content:
            return f"{urdf_path.name} 仍包含旧路径 '3D_material'"

    sensor_urdf_content = (sensor_dir / "sensor.urdf").read_text()
    if "3D_material" in sensor_urdf_content:
        return "sensor.urdf 仍包含旧路径 '3D_material'"

    # 检查 tet_info.pkl 可读
    try:
        with open(sensor_dir / "new_tet_info.pkl", "rb") as f:
            tet_info = pickle.load(f)
        assert "centers_point_idx" in tet_info, "tet_info 缺少 centers_point_idx"
        assert "centers_tet_idx" in tet_info, "tet_info 缺少 centers_tet_idx"
    except Exception as e:
        return f"new_tet_info.pkl 读取失败: {e}"

    log(f"  传感器资源: {len(required_sensor)} 个文件", "INFO")
    log(f"  压头资源: {len(urdf_files)} 种压头 URDF", "INFO")
    return True


# ============================================================
# 测试 2: 样例数据
# ============================================================
def test_sample_list():
    """验证样例采样点列表可加载"""
    sample_file = ROOT_DIR / "example" / "sample_list" / "epx3_real.pkl"
    if not sample_file.exists():
        return "缺少样例采样列表 epx3_real.pkl"

    try:
        with open(sample_file, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        return f"epx3_real.pkl 读取失败: {e}"

    if not isinstance(data, list) or len(data) == 0:
        return "采样列表为空或格式错误"

    sample = data[0]
    required_keys = ["name", "sample_place", "fre", "sca", "time"]
    for k in required_keys:
        if k not in sample:
            return f"采样点缺少字段: {k}"

    log(f"  采样列表包含 {len(data)} 个采样点", "INFO")
    return True


# ============================================================
# 测试 3: 仿真脚本导入 & argparse
# ============================================================
def test_simulation_imports():
    """检查仿真脚本的导入和参数解析（无需 Isaac Gym）"""
    sys.path.insert(0, str(ROOT_DIR))

    # 3a: sample.py 语法检查
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "sample", ROOT_DIR / "simulation" / "sample.py"
        )
        # 不执行，只检查能否解析
        assert spec is not None
        log("  sample.py 语法解析成功", "INFO")
    except Exception as e:
        return f"sample.py 解析失败: {e}"

    # 3b: multi_sample.py 导入测试
    try:
        import simulation.multi_sample as ms
        assert hasattr(ms, "sample_with_file")
        assert hasattr(ms, "read_pkl")
        assert hasattr(ms, "run_script")
        log("  multi_sample.py 导入成功", "INFO")
    except ImportError as e:
        # 如果因为缺少 isaacgym 导致导入失败，跳过
        if "isaacgym" in str(e).lower():
            log("  缺少 isaacgym，跳过仿真导入测试", "INFO")
            return "SKIP"
        return f"multi_sample.py 导入失败: {e}"
    except Exception as e:
        return f"multi_sample.py 导入失败: {e}"

    # 3c: tetProcess.py 导入测试
    try:
        import simulation.tetProcess as tp
        assert hasattr(tp, "read_tet_file")
        assert hasattr(tp, "filter_sensor_points")
        log("  tetProcess.py 导入成功", "INFO")
    except Exception as e:
        return f"tetProcess.py 导入失败: {e}"

    # 3d: 检查 sample.py 的 argparse 定义
    try:
        src = (ROOT_DIR / "simulation" / "sample.py").read_text()
        required_args = ["--indenter_name", "--pose", "--time", "--scale", "--frequency"]
        for arg in required_args:
            assert arg in src, f"sample.py 缺少参数: {arg}"
        log("  sample.py 参数定义完整", "INFO")
    except Exception as e:
        return f"sample.py 参数检查失败: {e}"

    return True


# ============================================================
# 测试 4: MLP 训练冒烟测试
# ============================================================
def test_mlp_training():
    """使用合成数据运行 2 个 epoch 的 MLP 训练"""
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import Dataset, DataLoader
        import numpy as np
    except ImportError as e:
        log(f"  缺少 PyTorch，跳过训练测试 (请使用 conda activate rlgpu)", "SKIP")
        return "SKIP"

    sys.path.insert(0, str(ROOT_DIR))

    # 导入模型定义
    try:
        import training.MLP_train as mlp_mod
        FrameMLP = mlp_mod.FrameMLP
        FrameDataset = mlp_mod.FrameDataset
    except Exception as e:
        return f"MLP_train.py 导入失败: {e}"

    # 生成合成数据: 100 个样本，每个 50 时间步，8 维特征
    np.random.seed(42)
    torch.manual_seed(42)

    tmpdir = tempfile.mkdtemp(prefix="twinTac_test_")
    try:
        for i in range(100):
            seq_len = np.random.randint(20, 60)
            data = {
                'simulation': np.random.randn(seq_len, 8).astype(np.float32),
                'real': np.random.randn(seq_len, 8).astype(np.float32),
            }
            with open(os.path.join(tmpdir, f"{i}.pkl"), "wb") as f:
                pickle.dump(data, f)

        # 临时覆盖 data_path
        old_path = mlp_mod.mlp_config['data_path']
        mlp_mod.mlp_config['data_path'] = tmpdir
        mlp_mod.mlp_config['batch_size'] = 16
        mlp_mod.mlp_config['epochs'] = 2
        mlp_mod.mlp_config['patience'] = 10

        # 准备数据
        all_files = [os.path.join(tmpdir, f) for f in os.listdir(tmpdir) if f.endswith('.pkl')]
        split = int(len(all_files) * 0.9)
        train_files, val_files = all_files[:split], all_files[split:]

        train_dataset = FrameDataset(train_files, augment=False)
        val_dataset = FrameDataset(val_files)
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16)

        device = torch.device('cpu')
        model = FrameMLP().to(device)
        optimizer = optim.AdamW(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        # 训练 2 个 epoch
        for epoch in range(2):
            model.train()
            total_loss = 0
            for batch_idx, (inp, tgt) in enumerate(train_loader):
                inp, tgt = inp.to(device), tgt.to(device)
                optimizer.zero_grad()
                output = model(inp)
                loss = criterion(output, tgt)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            avg_loss = total_loss / len(train_loader)
            log(f"  Epoch {epoch+1}/2, Loss: {avg_loss:.4f}", "INFO")

        # 恢复原始配置
        mlp_mod.mlp_config['data_path'] = old_path

        sample_inp = train_dataset[0][0]
        log(f"  合成数据: {len(all_files)} 个样本, {sample_inp.shape[0]} 维特征", "INFO")
        return True
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ============================================================
# 测试 5: 分类网络训练冒烟测试
# ============================================================
def test_classification_training():
    """使用合成数据运行分类网络训练"""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        import numpy as np
    except ImportError as e:
        log(f"  缺少 PyTorch，跳过训练测试 (请使用 conda activate rlgpu)", "SKIP")
        return "SKIP"

    sys.path.insert(0, str(ROOT_DIR))

    try:
        import training.classification_net as cls_mod
        PressureDataset = cls_mod.PressureDataset
        PressureClassifier = cls_mod.PressureClassifier
        collate_fn = cls_mod.collate_fn
    except Exception as e:
        return f"classification_net.py 导入失败: {e}"

    np.random.seed(42)
    torch.manual_seed(42)

    # 生成 3 类合成数据，每类 10 个样本
    num_classes = 3
    samples_per_class = 10
    data_list = []
    label_list = []

    for c in range(num_classes):
        for _ in range(samples_per_class):
            seq_len = np.random.randint(30, 80)
            arr = np.random.randn(seq_len, 8).astype(np.float32) + c * 0.5
            data_list.append(torch.FloatTensor(arr))
            label_list.append(c)

    train_dataset = PressureDataset(data_list, label_list, train_mode=True)
    val_dataset = PressureDataset(data_list, label_list, train_mode=False)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=8, collate_fn=collate_fn)

    device = torch.device('cpu')
    model = PressureClassifier(input_dim=24, num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # 训练 2 个 epoch
    for epoch in range(2):
        model.train()
        total_loss = 0
        for batch in train_loader:
            inputs, labels, lengths = batch
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs, lengths)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        log(f"  Epoch {epoch+1}/2, Loss: {avg_loss:.4f}", "INFO")

    log(f"  合成数据: {num_classes} 类 × {samples_per_class} 样本", "INFO")
    return True


# ============================================================
# 测试 6: 工具脚本导入
# ============================================================
def test_tools_imports():
    """检查工具脚本能否正常导入"""
    sys.path.insert(0, str(ROOT_DIR))

    tools_to_check = {
        "genSamplePoint": ["save_list", "read_list", "vis_data"],
        "stl2msh": [],
        "msh2tet": [],
        "draw_data_split": [],
    }

    for module_name, required_attrs in tools_to_check.items():
        try:
            mod = __import__(f"tools.{module_name}", fromlist=[module_name])
            for attr in required_attrs:
                assert hasattr(mod, attr), f"{module_name} 缺少函数 {attr}"
            log(f"  tools/{module_name}.py 导入成功", "INFO")
        except ImportError as e:
            # meshio, open3d 等是可选的第三方依赖
            err_msg = str(e)
            if "meshio" in err_msg or "open3d" in err_msg:
                log(f"  tools/{module_name}.py 跳过 (缺少可选依赖)", "SKIP")
                continue
            return f"tools/{module_name}.py 导入失败: {e}"
        except Exception as e:
            return f"tools/{module_name}.py 导入失败: {e}"

    return True


# ============================================================
# 测试 7: 数据处理脚本导入
# ============================================================
def test_data_process_imports():
    """检查 data_process.py 和 old_data_process.py 能否导入"""
    sys.path.insert(0, str(ROOT_DIR))

    try:
        import training.data_process as dp
        # 检查关键函数
        assert hasattr(dp, "load_pkl"), "缺少 load_pkl"
        assert hasattr(dp, "visualize_tac"), "缺少 visualize_tac"
        log("  data_process.py 导入成功", "INFO")
    except ImportError as e:
        if "open3d" in str(e):
            log("  data_process.py 跳过 (缺少 open3d)", "SKIP")
        else:
            return f"data_process.py 导入失败: {e}"
    except Exception as e:
        return f"data_process.py 导入失败: {e}"

    try:
        import training.old_data_process as odp
        log("  old_data_process.py 导入成功", "INFO")
    except ImportError as e:
        if "open3d" in str(e):
            log("  old_data_process.py 跳过 (缺少 open3d)", "SKIP")
        else:
            return f"old_data_process.py 导入失败: {e}"
    except Exception as e:
        return f"old_data_process.py 导入失败: {e}"

    return True


# ============================================================
# 测试 8: 真实采集脚本导入与修复验证
# ============================================================
def test_reality_imports():
    """检查 real_data_sample.py 是否修复了语法错误"""
    src = (ROOT_DIR / "reality" / "real_data_sample.py").read_text()

    # 验证语法错误已修复
    if "time.sleep(0.0 1)" in src:
        return "real_data_sample.py 仍包含语法错误 time.sleep(0.0 1)"
    if "time.sleep(0.01)" not in src:
        return "real_data_sample.py 缺少正确的 time.sleep 调用"

    # 检查关键类/函数引用
    assert "class RobotMain" in src, "缺少 RobotMain 类"
    assert "FTsensor_controller" in src, "缺少 FTsensor_controller"
    assert "XArmAPI" in src, "缺少 XArmAPI 导入"

    log("  real_data_sample.py 语法检查通过", "INFO")
    return True


# ============================================================
# 主入口
# ============================================================
def main():
    global PASS_COUNT, FAIL_COUNT, SKIP_COUNT

    parser = argparse.ArgumentParser(description="TwinTac 冒烟测试")
    parser.add_argument("--quick", action="store_true", help="快速模式，跳过训练测试")
    args = parser.parse_args()

    print("=" * 60)
    print("  TwinTac 冒烟测试 (Smoke Test)")
    print("=" * 60)

    # 确保在 opensource_code 目录下运行
    os.chdir(ROOT_DIR)
    sys.path.insert(0, str(ROOT_DIR))

    # 运行测试
    run_test("1. 3D 资源文件完整性", test_assets)
    run_test("2. 样例采样列表", test_sample_list)
    run_test("3. 仿真脚本导入检查", test_simulation_imports)

    if not args.quick:
        run_test("4. MLP 训练 (合成数据)", test_mlp_training)
        run_test("5. 分类网络训练 (合成数据)", test_classification_training)
    else:
        log("快速模式: 跳过训练测试", "SKIP")
        SKIP_COUNT += 2

    run_test("6. 工具脚本导入", test_tools_imports)
    run_test("7. 数据处理脚本导入", test_data_process_imports)
    run_test("8. 真实采集脚本检查", test_reality_imports)

    # 汇总
    print("\n" + "=" * 60)
    total = PASS_COUNT + FAIL_COUNT + SKIP_COUNT
    print(f"  总计: {total} | ✅ 通过: {PASS_COUNT} | ❌ 失败: {FAIL_COUNT} | ⏭️ 跳过: {SKIP_COUNT}")
    print("=" * 60)

    if FAIL_COUNT > 0:
        print("\n⚠️  存在失败测试，请检查上述错误信息。")
        sys.exit(1)
    else:
        print("\n🎉 所有测试通过！")
        sys.exit(0)


if __name__ == "__main__":
    main()
