#!/usr/bin/env python3
"""唯理腕带 验证数据分析：静止测试物理规律 + 动作测试 EMG/IMU 对应 + 采样率/同步。

用途：为《唯理腕带 IMU 数据解析修正与重新采集验证报告》提供全部量化指标与配图。
读 01_采集/data/calibration/ 下的 {static_test_060s, action_test_150s}_raw.hdf5。

用法：
  python analyze_verification.py
"""
from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 中文字体（Windows 优先微软雅黑/黑体，避免图中文字显示为方块）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RAW_DIR = Path(__file__).resolve().parent.parent / "01_采集" / "data" / "calibration"
OUT_DIR = RAW_DIR  # 图输出到采集目录（报告引用）

ACC_NORM = 9.81  # m/s² 重力标准值


def load(name: str):
    p = RAW_DIR / f"{name}_raw.hdf5"
    with h5py.File(p, "r") as h5:
        emg_ts = h5["weili/emg/ts"][:]
        emg = h5["weili/emg/data"][:]
        imu_ts = h5["weili/imu/ts"][:]
        imu = h5["weili/imu/data"][:]  # (N,6) [ax,ay,az,gx,gy,gz]
    return emg_ts, emg, imu_ts, imu


def dt_stats(ts: np.ndarray, name: str):
    d = np.diff(ts)
    mean = float(np.mean(d))
    print(f"  [{name}] dt mean={mean*1e3:.3f}ms  std={np.std(d)*1e3:.3f}ms  "
          f"min={d.min()*1e3:.3f}ms  max={d.max()*1e3:.3f}ms  "
          f"actual_freq={1/mean:.2f}Hz  (n={len(ts)})")
    return 1 / mean


def envelope(x: np.ndarray, win: int) -> np.ndarray:
    """滑动 RMS 包络"""
    k = np.ones(win) / win
    return np.sqrt(np.convolve(x.astype(np.float64) ** 2, k, mode="same"))


def main():
    print("=" * 70)
    print("【A】静止测试 static_test_060s —— 物理黄金标准校验")
    print("=" * 70)
    emg_ts, emg, imu_ts, imu = load("static_test_060s")
    acc = imu[:, :3]
    gyro = imu[:, 3:]
    acc_norm = np.sqrt((acc ** 2).sum(axis=1))
    print(f"  acc 三轴合成: mean={acc_norm.mean():.4f}  std={acc_norm.std():.4f}  "
          f"min={acc_norm.min():.4f}  max={acc_norm.max():.4f}  (标准≈{ACC_NORM})")
    print(f"  偏离>±0.2 m/s² 的帧数: {int((np.abs(acc_norm - ACC_NORM) > 0.2).sum())} / {len(acc_norm)}")
    print(f"  gyro 三轴均值: gx={gyro[:,0].mean():+.4f}  gy={gyro[:,1].mean():+.4f}  gz={gyro[:,2].mean():+.4f} rad/s (应≈0)")
    print(f"  gyro 三轴 std : gx={gyro[:,0].std():.5f}  gy={gyro[:,1].std():.5f}  gz={gyro[:,2].std():.5f} rad/s")
    print(f"  EMG 帧数={len(emg)}  IMU 帧数={len(imu)}")
    print(f"  IMU ts 跨度={imu_ts[-1]-imu_ts[0]:.3f}s")
    print()
    print("  采样率实测：")
    dt_stats(emg_ts, "EMG")
    dt_stats(imu_ts, "IMU")

    # 图 1：静止测试
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    t = imu_ts - imu_ts[0]
    ax[0].plot(t, acc[:, 0], lw=0.6, label="ax")
    ax[0].plot(t, acc[:, 1], lw=0.6, label="ay")
    ax[0].plot(t, acc[:, 2], lw=0.6, label="az")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("acc [m/s²]")
    ax[0].legend(ncol=3, fontsize=8)
    ax[0].set_title("静止测试：加速度三轴（应稳定，az≈9.81 或分量组合合成≈9.81）")
    ax[1].plot(t, acc_norm, lw=0.6, color="tab:red")
    ax[1].axhline(ACC_NORM, color="k", ls="--", lw=0.8, label="9.81")
    ax[1].set_ylabel("|acc| [m/s²]")
    ax[1].legend(fontsize=8)
    ax[1].set_title("加速度矢量和（黄金标准 ≈ 9.81）")
    ax[2].plot(t, gyro[:, 0], lw=0.6, label="gx")
    ax[2].plot(t, gyro[:, 1], lw=0.6, label="gy")
    ax[2].plot(t, gyro[:, 2], lw=0.6, label="gz")
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_ylabel("gyro [rad/s]")
    ax[2].set_xlabel("time [s]")
    ax[2].legend(ncol=3, fontsize=8)
    ax[2].set_title("陀螺仪三轴（静止应≈0）")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "report_static_verify.png", dpi=110)
    plt.close(fig)
    print(f"  → 图已保存 report_static_verify.png")

    print()
    print("=" * 70)
    print("【B】动作测试 action_test_150s —— EMG 动作对应 + IMU 旋转响应")
    print("=" * 70)
    emg_ts, emg, imu_ts, imu = load("action_test_150s")
    acc = imu[:, :3]
    gyro = imu[:, 3:]
    acc_norm = np.sqrt((acc ** 2).sum(axis=1))
    gyro_energy = np.sqrt((gyro ** 2).sum(axis=1))  # 角速度幅值
    # EMG 包络（滑动 RMS，窗口 250ms ≈ 62 帧@250Hz）
    env = envelope(emg.mean(axis=1), win=62)
    print(f"  EMG 帧数={len(emg)}  IMU 帧数={len(imu)}")
    print(f"  EMG 整体范围: [{emg.min():.0f}, {emg.max():.0f}] μV")
    print(f"  EMG 包络(8ch均值滑动RMS): min={env.min():.2f}  max={env.max():.2f}  "
          f"静止基线≈{np.percentile(env, 10):.2f} 动作峰值≈{np.percentile(env, 99):.2f} μV")
    print(f"  gyro 能量: min={gyro_energy.min():.3f}  max={gyro_energy.max():.3f}  "
          f"静止基线≈{np.percentile(gyro_energy, 10):.3f} 旋转峰值≈{np.percentile(gyro_energy, 99):.3f} rad/s")
    print(f"  acc 合成: min={acc_norm.min():.3f}  max={acc_norm.max():.3f} m/s²")
    print(f"  EMG ts 跨度={emg_ts[-1]-emg_ts[0]:.3f}s  IMU ts 跨度={imu_ts[-1]-imu_ts[0]:.3f}s")
    print()
    print("  采样率实测：")
    dt_stats(emg_ts, "EMG")
    dt_stats(imu_ts, "IMU")

    # 图 2：动作测试（EMG 包络 + IMU gyro 能量同轴，验证对应关系）
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    t_emg = emg_ts - emg_ts[0]
    t_imu = imu_ts - imu_ts[0]
    ax[0].plot(t_emg, env, lw=0.6, color="tab:blue")
    ax[0].set_ylabel("EMG RMS [μV]")
    ax[0].set_title("动作测试：EMG 包络（握拳应出现明显波峰）")
    ax[1].plot(t_imu, gyro[:, 0], lw=0.5, label="gx")
    ax[1].plot(t_imu, gyro[:, 1], lw=0.5, label="gy")
    ax[1].plot(t_imu, gyro[:, 2], lw=0.5, label="gz")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylabel("gyro [rad/s]")
    ax[1].legend(ncol=3, fontsize=8)
    ax[1].set_title("陀螺仪三轴（手腕旋转应出现明显波动）")
    ax[2].plot(t_imu, acc_norm, lw=0.6, color="tab:red")
    ax[2].axhline(ACC_NORM, color="k", ls="--", lw=0.8)
    ax[2].set_ylabel("|acc| [m/s²]")
    ax[2].set_xlabel("time [s]")
    ax[2].set_title("加速度矢量和（旋转/动作时围绕 9.81 波动）")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "report_action_verify.png", dpi=110)
    plt.close(fig)
    print(f"  → 图已保存 report_action_verify.png")

    print()
    print("=" * 70)
    print("【C】EMG-IMU 同步关系")
    print("=" * 70)
    # 采样率比
    emg_f = 1 / np.mean(np.diff(emg_ts))
    imu_f = 1 / np.mean(np.diff(imu_ts))
    print(f"  EMG={emg_f:.1f}Hz  IMU={imu_f:.1f}Hz  频率比 EMG:IMU ≈ {emg_f/imu_f:.2f}:1")
    # 时间轴对齐：两者 ts 均为同一 perf_counter 相对时钟
    print(f"  两流起点差: |emg_ts0 - imu_ts0| = {abs(emg_ts[0]-imu_ts[0])*1e3:.2f}ms（同一 host 时钟）")
    print(f"  两流终点差: |emg_end - imu_end| = {abs(emg_ts[-1]-imu_ts[-1])*1e3:.2f}ms")
    # 250Hz 到 1000Hz 的插值倍数
    print(f"  ForceBand 适配：EMG {emg_f:.0f}Hz → 1000Hz 需 {1000/emg_f:.1f}× 上采样；"
          f"IMU {imu_f:.0f}Hz → 1000Hz 需 {1000/imu_f:.1f}× 时间插值")


if __name__ == "__main__":
    main()
