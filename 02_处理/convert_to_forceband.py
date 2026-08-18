#!/usr/bin/env python3
"""
数据处理脚本：唯理原始数据 → ForceBand 标准 HDF5

将 collect_sync.py 产出的两份文件合并为标准格式：
  - session_01_raw.hdf5（唯理原始数据：EMG μV + IMU raw acc/gyro）
  - session_01_force.csv（Arduino FSR 力传感器 ADC 原始值）

处理步骤：
  1. 读取 raw HDF5 + force CSV
  2. FSR ADC 原始值 → 牛顿（使用 fsr_calibration.txt 中的标定参数）
  3. IMU acc+gyro → 四元数（Madgwick AHRS）
  4. 三个数据流时间戳对齐（线性插值到共同时间轴）
  5. 重采样到 1000 Hz
  6. 写出 ForceBand 标准 HDF5

输出（保存在 ./data/demos_weili/ 下）：
  weili_demo_01.hdf5  → forceband/timeseries/{timestamps, emg, imu, force}

用法：
  # 先校准：运行一次，生成 fsr_calibration.txt 模板
  python convert_to_forceband.py --init-calibration
  # 编辑 fsr_calibration.txt 填入你的标定参数
  # 然后批量转换
  python convert_to_forceband.py --all

依赖：
  pip install numpy scipy h5py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import interp1d

# ═══════════════════════════════════════════════════════════════════
# Madgwick AHRS（加速度 + 陀螺仪 → 四元数）
# ═══════════════════════════════════════════════════════════════════

def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def madgwick_ahrs(acc: np.ndarray, gyro: np.ndarray, dt: float, beta: float = 0.1) -> np.ndarray:
    """
    Madgwick AHRS 滤波：原始加速度(m/s²) + 角速度(rad/s) → 四元数序列

    Parameters
    ----------
    acc  : (N, 3)  加速度 [ax, ay, az] in m/s²
    gyro : (N, 3)  角速度 [gx, gy, gz] in rad/s
    dt   : float   采样间隔（秒）
    beta : float   增益（越大越信加速度，默认 0.1）

    Returns
    -------
    quats : (N, 4)  四元数 [w, x, y, z]
    """
    n = len(acc)
    quats = np.zeros((n, 4), dtype=np.float64)
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for i in range(n):
        gx, gy, gz = gyro[i]
        ax, ay, az = acc[i]

        # 归一化加速度
        norm = np.sqrt(ax * ax + ay * ay + az * az) + 1e-10
        ax_n, ay_n, az_n = ax / norm, ay / norm, az / norm

        # 从当前四元数估计重力方向
        qw, qx, qy, qz = q
        vx = 2.0 * (qx * qz - qw * qy)
        vy = 2.0 * (qw * qx + qy * qz)
        vz = qw * qw - qx * qx - qy * qy + qz * qz

        # Jacobian 梯度
        f = np.array([vx - ax_n, vy - ay_n, vz - az_n])
        J = np.array([
            [-2.0 * qy,  2.0 * qz, -2.0 * qw,  2.0 * qx],
            [ 2.0 * qx,  2.0 * qw,  2.0 * qz,  2.0 * qy],
            [ 2.0 * qw, -2.0 * qx, -2.0 * qy,  2.0 * qz],
        ])
        grad = J.T @ f
        grad = grad / (np.linalg.norm(grad) + 1e-10)

        # 陀螺仪项
        q_dot_gyro = 0.5 * quat_multiply(q, np.array([0.0, gx, gy, gz]))
        q_new = q + (q_dot_gyro - beta * grad) * dt
        q = q_new / np.linalg.norm(q_new)
        quats[i] = q

    return quats.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════
# FSR 标定
# ═══════════════════════════════════════════════════════════════════

CALIB_FILE = "fsr_calibration.txt"

DEFAULT_CALIB = """# FSR 力传感器标定参数
# 格式：通道名, a, b  （牛顿 = a * ADC_raw + b）
# ADC 原始值范围 0-1023（Arduino 10-bit）
# 请在标定后修改以下数值！
thumb,0.005,0.0
index,0.005,0.0
middle,0.005,0.0
ring,0.005,0.0
pinky,0.005,0.0
"""


def load_calibration(calib_path: Path) -> dict[str, tuple[float, float]]:
    """读取 FSR 标定文件"""
    calib = {}
    with open(calib_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) == 3:
                calib[parts[0].strip()] = (float(parts[1]), float(parts[2]))
    return calib


def apply_calibration(adc_raw: np.ndarray, calib: dict) -> np.ndarray:
    """
    将 5 通道 ADC 原始值转换为牛顿

    adc_raw: (N, 5)  列顺序: thumb, index, middle, ring, pinky
    calib:   {name: (a, b)}  Force(N) = a * ADC + b
    返回:    (N, 5)  力值（牛顿），负值钳为 0
    """
    keys = ["thumb", "index", "middle", "ring", "pinky"]
    force = np.zeros_like(adc_raw, dtype=np.float32)
    for i, key in enumerate(keys):
        if key in calib:
            a, b = calib[key]
            force[:, i] = np.maximum(0.0, a * adc_raw[:, i] + b)
    return force


# ═══════════════════════════════════════════════════════════════════
# 数据对齐与重采样
# ═══════════════════════════════════════════════════════════════════

def align_and_resample(
    ts_emg: np.ndarray,
    emg: np.ndarray,
    imu_10d: np.ndarray,
    ts_force: np.ndarray,
    force: np.ndarray,
    target_hz: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    对齐三个不同频率的数据流，统一重采样到 target_hz。

    策略：取时间戳交集，线性插值到均匀网格。
    """
    t_start = max(ts_emg[0], ts_force[0])
    t_end = min(ts_emg[-1], ts_force[-1])

    duration = t_end - t_start
    if duration <= 0:
        raise ValueError(f"时间戳无交集！EMG=[{ts_emg[0]:.2f}, {ts_emg[-1]:.2f}], "
                         f"Force=[{ts_force[0]:.2f}, {ts_force[-1]:.2f}]")

    n_samples = int(duration * target_hz)
    t_new = np.linspace(t_start, t_end, n_samples)

    # 线性插值
    emg_new = interp1d(ts_emg, emg, axis=0, kind="linear",
                       bounds_error=False, fill_value="extrapolate")(t_new)
    imu_new = interp1d(ts_emg, imu_10d, axis=0, kind="linear",
                       bounds_error=False, fill_value="extrapolate")(t_new)
    force_new = interp1d(ts_force, force, axis=0, kind="linear",
                         bounds_error=False, fill_value="extrapolate")(t_new)

    ts_out = t_new - t_start  # 从 0 开始

    return (ts_out.astype(np.float64), emg_new.astype(np.float32),
            imu_new.astype(np.float32), force_new.astype(np.float32))


# ═══════════════════════════════════════════════════════════════════
# 单段转换
# ═══════════════════════════════════════════════════════════════════

def convert_one(raw_hdf5: Path, force_csv: Path, output_path: Path, calib: dict):
    print(f"  读取: {raw_hdf5.name} + {force_csv.name}")

    # 1. 读取唯理原始数据
    with h5py.File(raw_hdf5, "r") as h5:
        ts_emg = h5["weili/timeseries/timestamps"][:]      # (N,)
        emg = h5["weili/timeseries/emg"][:]                # (N, 8)  μV
        imu_raw = h5["weili/timeseries/imu_raw"][:]        # (N, 6)  acc_x,acc_y,acc_z, gx,gy,gz

    # 1.5 减直流（逐段独立）：唯理固件未隔直，输出带 DC 偏置，
    #     会在 STFT 的 DC bin 堆出尖峰，导致静止时伪力响应。
    #     每通道减自己的均值，零中心化，对齐 ForceBand 硬件前端的天生隔直。
    emg_dc = emg.mean(axis=0)
    print(f"  DC 偏置(每通道 μV): {np.round(emg_dc, 1)}")
    emg = emg - emg_dc

    # 2. 读取力传感器 CSV
    force_data = []
    with open(force_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            force_data.append([
                float(row["timestamp"]),
                float(row["thumb_raw"]),
                float(row["index_raw"]),
                float(row["middle_raw"]),
                float(row["ring_raw"]),
                float(row["pinky_raw"]),
            ])

    if not force_data:
        print(f"  ⚠️  {force_csv.name} 为空，跳过")
        return

    force_data = np.array(force_data)
    ts_force = force_data[:, 0]
    adc_raw = force_data[:, 1:]

    # ADC → 牛顿
    force_n = apply_calibration(adc_raw, calib)

    # 3. IMU → 四元数（Madgwick）
    acc = imu_raw[:, :3]    # (N, 3)
    gyro = imu_raw[:, 3:]   # (N, 3)
    dt = float(np.median(np.diff(ts_emg))) if len(ts_emg) > 1 else 0.004
    quats = madgwick_ahrs(acc, gyro, dt)

    # 拼成标准 IMU 10 维：[qw, qx, qy, qz, gx, gy, gz, ax, ay, az]
    imu_full = np.concatenate([quats, gyro.astype(np.float32), acc.astype(np.float32)], axis=1)

    # 4. 对齐 + 重采样
    ts, emg_a, imu_a, force_a = align_and_resample(
        ts_emg, emg, imu_full, ts_force, force_n, target_hz=1000
    )

    # 5. 写出标准 ForceBand HDF5
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as h5:
        g = h5.create_group("forceband/timeseries")
        g.create_dataset("timestamps", data=ts)
        g.create_dataset("emg", data=emg_a)
        g.create_dataset("imu", data=imu_a)
        g.create_dataset("force", data=force_a)
        h5.attrs["source"] = "唯理EMG腕带 + Arduino FSR"
        h5.attrs["sample_rate_hz"] = 1000

    print(f"  → {output_path.name}: {len(ts)} frames @1000Hz ({ts[-1]:.1f}s)  "
          f"EMG范围=[{emg_a.min():.0f}, {emg_a.max():.0f}] μV  "
          f"Force范围=[{force_a.min():.2f}, {force_a.max():.2f}] N")


# ═══════════════════════════════════════════════════════════════════
# 批量转换
# ═══════════════════════════════════════════════════════════════════

def convert_all(raw_dir: Path, out_dir: Path, calib: dict):
    """批量转换 raw_dir 中所有配对文件"""
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"标定参数: {calib}")
    print(f"原始数据目录: {raw_dir}")
    print(f"输出目录: {out_dir}\n")

    converted = 0
    for i in range(1, 100):
        raw_hdf5 = raw_dir / f"session_{i:02d}_raw.hdf5"
        force_csv = raw_dir / f"session_{i:02d}_force.csv"
        if raw_hdf5.exists() and force_csv.exists():
            out_path = out_dir / f"weili_demo_{i:02d}.hdf5"
            try:
                convert_one(raw_hdf5, force_csv, out_path, calib)
                converted += 1
            except Exception as e:
                print(f"  ❌ 转换失败: {e}")
        elif raw_hdf5.exists() != force_csv.exists():
            print(f"  ⚠️  session_{i:02d} 文件不配对（只有其中一个），跳过")

    print(f"\n✅ 共转换 {converted} 段数据")
    if converted == 0:
        print("   请确认 raw_dir 下有 session_01_raw.hdf5 + session_01_force.csv")
        print("   文件名必须严格遵循 session_XX_raw.hdf5 / session_XX_force.csv 格式")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="唯理原始数据 → ForceBand 标准 HDF5（含 Madgwick AHRS + FSR 标定 + 重采样）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用流程：
  1. python convert_to_forceband.py --init-calibration    # 生成标定模板
  2. 编辑 fsr_calibration.txt，填入你标定的 a, b 参数
  3. python convert_to_forceband.py --all                  # 批量转换

标定方法：
  每个 FSR 用不同砝码压，记录 ADC 原始值，拟合 Force(N) = a * ADC + b
  例如：100g 砝码（≈0.98N）压在拇指 FSR 上，Arduino 显示 ADC=196
       → thumb 的 a = 0.98 / 196 ≈ 0.005
       → 填入: thumb,0.005,0.0
        """,
    )
    parser.add_argument("--init-calibration", action="store_true",
                        help="生成 fsr_calibration.txt 标定模板文件")
    parser.add_argument("--all", action="store_true", help="批量转换所有配对文件")
    parser.add_argument("--raw-dir", type=str, default=None,
                        help="原始数据目录（默认 ./data/calibration/）")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="输出目录（默认 ./data/demos_weili/）")
    parser.add_argument("--calib", type=str, default=CALIB_FILE,
                        help="FSR 标定文件路径（默认 fsr_calibration.txt）")
    args = parser.parse_args()

    # 脚本所在目录
    script_dir = Path(__file__).resolve().parent

    if args.init_calibration:
        calib_path = script_dir / CALIB_FILE
        if calib_path.exists():
            print(f"⚠️  {calib_path} 已存在，不覆盖。")
            print(f"   如需重新生成，请先删除该文件。")
        else:
            calib_path.write_text(DEFAULT_CALIB, encoding="utf-8")
            print(f"✅ 已生成标定模板: {calib_path}")
            print(f"   请编辑该文件，填入你的 FSR 标定参数。")
            print(f"   格式：通道名, a, b  （牛顿 = a × ADC_raw + b）")
        return

    if args.all:
        raw_dir = Path(args.raw_dir) if args.raw_dir else script_dir / "data" / "calibration"
        out_dir = Path(args.out_dir) if args.out_dir else script_dir / "data" / "demos_weili"
        calib_path = script_dir / args.calib

        if not calib_path.exists():
            print(f"❌ 标定文件不存在: {calib_path}")
            print(f"   请先运行: python convert_to_forceband.py --init-calibration")
            sys.exit(1)

        calib = load_calibration(calib_path)
        convert_all(raw_dir, out_dir, calib)
        return

    # 无参数时显示帮助
    parser.print_help()


if __name__ == "__main__":
    main()
