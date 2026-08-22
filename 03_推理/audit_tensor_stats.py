#!/usr/bin/env python3
"""Pipeline 审计 · 任务#89：模型输入 tensor 统计对照。

把「官方 demo_36」与「唯理 pilot_001（转换前 raw + 转换后 1000Hz）」三类输入
的逐分量统计并排打印，用于判断：
  - 唯理 EMG 量纲/尺度是否与官方对齐
  - 唯理 IMU（quat4 + gyro3 + acc3）单位/尺度是否与官方对齐（重点：acc 是否含重力、
    gyro 是 rad/s 还是 deg/s、quat 是否归一化在 ±1）

不做任何模型推理，纯 h5py/numpy，可在任意环境跑。
"""
from __future__ import annotations

import h5py
import numpy as np

FORCEBAND = r"C:/Users/26052/Desktop/SeeMe/ForceBand"
WF = r"C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流"

OFFICIAL_DEMO = f"{FORCEBAND}/data/demos/demo_36.hdf5"
WEILI_RAW = f"{WF}/01_采集/data/calibration/pilot_001_raw.hdf5"
WEILI_CONV = f"{WF}/02_处理/data/demos_weili/pilot_001.hdf5"

EMG_NAMES = [f"EMG{i+1}" for i in range(8)]
QUAT_NAMES = ["qw", "qx", "qy", "qz"]
GYRO_NAMES = ["gx", "gy", "gz"]
ACC_NAMES = ["ax", "ay", "az"]


def fmt_row(name, arr):
    m = arr.mean()
    s = arr.std()
    r = arr.max() - arr.min()
    return f"{name:<6s} mean={m:>12.5f}  std={s:>12.5f}  min={arr.min():>12.5f}  max={arr.max():>12.5f}  range={r:>12.5f}"


def show_block(title, arr, names):
    print(f"\n── {title}  (shape={arr.shape}) ──")
    if arr.ndim == 1:
        arr = arr[:, None]
        names = names[:1]
    for c in range(arr.shape[1]):
        nm = names[c] if c < len(names) else f"ch{c}"
        print("  " + fmt_row(nm, arr[:, c].astype(np.float64)))


def main():
    print("=" * 90)
    print("模型输入 tensor 统计对照（官方 vs 唯理）")
    print("官方 demo_36：EMG 24 列 → 取 [:,1:9]；IMU 已是 [quat4,gyro3,acc3]")
    print("唯理 raw：    EMG 8 列；IMU 6 列 [ax,ay,az,gx,gy,gz]（Madgwick 前）")
    print("唯理 conv：   EMG 8 列（减直流）；IMU 10 列 [quat4,gyro3,acc3]（Madgwick 后）")
    print("=" * 90)

    # ── 官方 demo_36 ──
    with h5py.File(OFFICIAL_DEMO, "r") as f:
        ts = f["forceband/timeseries"]
        emg24 = ts["emg"][:]
        imu = ts["imu"][:]
        force = ts["force"][:]
        tstamp = ts["timestamps"][:]
    emg = emg24[:, 1:9]
    print(f"\n【官方 demo_36】 N={len(emg)}  frames, 时长={tstamp[-1]:.1f}s")
    print(f"  emg 原始列数={emg24.shape[1]}（已取 [:,1:9]）")
    print(f"  emg[:,0]（时间字节）统计: min={emg24[:,0].min():.0f} max={emg24[:,0].max():.0f} "
          f"→ 确认是 0-255 循环时间字节，非生理信号")
    show_block("官方 EMG 8ch（传感器单位 μV?）", emg, EMG_NAMES)
    show_block("官方 IMU quat4", imu[:, 0:4], QUAT_NAMES)
    show_block("官方 IMU gyro3", imu[:, 4:7], GYRO_NAMES)
    show_block("官方 IMU acc3（含重力?）", imu[:, 7:10], ACC_NAMES)
    show_block("官方 force 5ch（sensor units, ÷18≈N）", force, ["thumb", "index", "mid", "ring", "pinky"])

    # ── 唯理 raw ──
    with h5py.File(WEILI_RAW, "r") as f:
        if "weili/emg" in f:
            w_emg = f["weili/emg/data"][:]
            w_imu_raw = f["weili/imu/data"][:]
        else:
            w_emg = f["weili/timeseries/emg"][:]
            w_imu_raw = f["weili/timeseries/imu_raw"][:]
    print(f"\n【唯理 raw】 N_emg={len(w_emg)}, N_imu={len(w_imu_raw)}")
    show_block("唯理 raw EMG 8ch（μV，未减直流）", w_emg, EMG_NAMES)
    print(f"  EMG DC 偏置(每通道 mean): {np.round(w_emg.mean(axis=0), 2)}")
    show_block("唯理 raw IMU acc3 [ax,ay,az]", w_imu_raw[:, 0:3], ACC_NAMES)
    show_block("唯理 raw IMU gyro3 [gx,gy,gz]", w_imu_raw[:, 3:6], GYRO_NAMES)
    # acc 模长（判断是否含重力 g≈9.8）
    acc_norm = np.linalg.norm(w_imu_raw[:, 0:3], axis=1)
    print(f"  唯理 raw acc 模长 ||a||: mean={acc_norm.mean():.4f} std={acc_norm.std():.4f} "
          f"（≈9.8 含重力 / ≈1 或 ≈0 不含）")

    # ── 唯理 conv ──
    with h5py.File(WEILI_CONV, "r") as f:
        ts2 = f["forceband/timeseries"]
        c_emg = ts2["emg"][:]
        c_imu = ts2["imu"][:]
        c_force = ts2["force"][:]
        c_tstamp = ts2["timestamps"][:]
    print(f"\n【唯理 conv（转换后 1000Hz）】 N={len(c_emg)}, 时长={c_tstamp[-1]:.1f}s")
    show_block("唯理 conv EMG 8ch（减直流后）", c_emg, EMG_NAMES)
    show_block("唯理 conv IMU quat4", c_imu[:, 0:4], QUAT_NAMES)
    show_block("唯理 conv IMU gyro3", c_imu[:, 4:7], GYRO_NAMES)
    show_block("唯理 conv IMU acc3（含重力?）", c_imu[:, 7:10], ACC_NAMES)
    show_block("唯理 conv force 5ch（FSR ADC - baseline）", c_force, ["thumb", "index", "mid", "ring", "pinky"])

    print("\n" + "=" * 90)
    print("关键判定提示：")
    print("  - 官方 acc3 range ≈ ±9.8（m/s² 含重力）；若唯理 acc3 量纲不同（g 或 m/s² 不含重力），")
    print("    则 conv_blocks 的 raw 18 通道流尺度不一致 → 直接导致模型行为漂移（属 A 或 B）。")
    print("  - 官方 gyro3 range ≈ ±0.7（rad/s）；若唯理 gyro 是 deg/s（±几十），差 ~57 倍，必崩。")
    print("  - 官方 quat4 ∈ [-1,1]；Madgwick 输出天然归一化，应一致。")
    print("=" * 90)


if __name__ == "__main__":
    main()
