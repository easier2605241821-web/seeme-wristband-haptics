# -*- coding: utf-8 -*-
"""
Phase -1：IMU 静息标定 / 健康检查（静止 30s 判定脚本）

用途
----
读取 collect_sync.py 产出的 {name}_raw.hdf5（腕带完全静置时采集 30s），
判定 IMU 是否健康，并估计 gyro 零偏（bias）供下游 Madgwick 减除。

判定标准（对齐 Phase -1 PASS 标准）
-----------------------------------
  ① acc magnitude ≈ 9.8 m/s²（容差 [9.5, 10.1]，约 ±3%）→ 验证 ACC_SCALE / ±2g 量程正确
  ② gyro 减 bias 后残差 std 小（< GYRO_NOISE_MAX）          → 传感器噪声健康、无剧烈漂移
  ③ gyro bias 稳定（前/后半段 mean 差 < GYRO_BIAS_DRIFT_MAX）→ 零偏为常值，可标定补偿

输出
----
  同目录 imu_bias.json：{ acc_ref, gyro_bias(3), gyro_noise_std(3), ts, source }

用法
----
  cd 02_处理
  python imu_static_check.py --input ../01_采集/data/calibration/imu_calib_001_raw.hdf5
  python imu_static_check.py --name imu_calib_001   # 自动去 ../01_采集/data/calibration/ 找

说明：本脚本只读不写数据（仅输出 imu_bias.json 标定参数），不改动原始 HDF5。
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

# ── 阈值（单位均来自换算后物理量）───────────────────────────────
GRAVITY = 9.8
ACC_MAG_LO = 9.5          # acc magnitude 下限（m/s²）
ACC_MAG_HI = 10.1         # acc magnitude 上限（m/s²）
GYRO_NOISE_MAX = 0.05     # 减 bias 后 gyro 残差 std 上限（rad/s），≈2.9°/s
GYRO_BIAS_DRIFT_MAX = 0.05  # 前/后半段 bias 均值差上限（rad/s），判稳定性
SKIP_SEC = 3.0            # 跳过开头 N 秒（手刚放稳的过渡段）

# 换算系数（与 collect_sync.py 第 73-74 行一致，来自原厂 AI交接文档.md）
GYRO_SCALE = 0.0012
ACC_SCALE = 0.0005978


def load_imu(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读 weili/imu 的 ts 与 data（[ax,ay,az,gx,gy,gz]），返回 (ts, data)。"""
    with h5py.File(path, "r") as h5:
        if "weili/imu" not in h5:
            raise KeyError(f"{path.name} 缺少 weili/imu（旧 schema？），请用 collect_sync.py 重新采集")
        ts = h5["weili/imu/ts"][:]
        data = h5["weili/imu/data"][:]
    if len(data) < 5:
        raise ValueError(f"{path.name} IMU 帧数仅 {len(data)}，样本不足，无法标定")
    return ts, data


def main():
    ap = argparse.ArgumentParser(description="Phase -1 IMU 静息标定 / 健康检查")
    ap.add_argument("--input", type=str, default=None, help="HDF5 路径（优先）")
    ap.add_argument("--name", type=str, default=None, help="文件名前缀，自动去 01_采集/data/calibration/ 找")
    args = ap.parse_args()

    if args.input:
        path = Path(args.input)
    elif args.name:
        path = Path(__file__).resolve().parents[1] / "01_采集" / "data" / "calibration" / f"{args.name}_raw.hdf5"
    else:
        print("❌ 需指定 --input 或 --name")
        sys.exit(1)

    if not path.exists():
        print(f"❌ 找不到文件：{path}")
        sys.exit(1)

    ts, data = load_imu(path)
    acc = data[:, :3]     # [ax,ay,az] m/s²
    gyro = data[:, 3:]    # [gx,gy,gz] rad/s

    # 采样率（实测，不写死）
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else float("nan")
    rate = 1.0 / dt if dt > 0 else float("nan")

    # 稳定段（跳过开头 SKIP_SEC）
    t0 = ts[0]
    stable_mask = ts >= (t0 + SKIP_SEC)
    n_stable = int(stable_mask.sum())

    acc_mag = np.sqrt((acc ** 2).sum(axis=1))
    acc_mag_stable = acc_mag[stable_mask] if n_stable > 0 else acc_mag
    acc_mean = float(acc_mag_stable.mean())
    acc_median = float(np.median(acc_mag_stable))

    # gyro bias = 稳定段三轴均值；残差 std = 噪声
    gyro_stable = gyro[stable_mask] if n_stable > 0 else gyro
    gyro_bias = gyro_stable.mean(axis=0)
    gyro_resid = gyro_stable - gyro_bias
    gyro_std = gyro_resid.std(axis=0)
    gyro_mag_mean = float(np.sqrt((gyro_stable ** 2).sum(axis=1)).mean())

    # bias 稳定性：前半 vs 后半
    half = len(gyro_stable) // 2
    bias_drift = float(np.abs(gyro_stable[:half].mean(axis=0) - gyro_stable[half:].mean(axis=0)).max()) if half >= 5 else 0.0

    # ── 判定 ──
    acc_ok = ACC_MAG_LO <= acc_mean <= ACC_MAG_HI
    noise_ok = bool(np.all(gyro_std < GYRO_NOISE_MAX))
    drift_ok = bias_drift < GYRO_BIAS_DRIFT_MAX
    passed = bool(acc_ok and noise_ok and drift_ok)

    print("=" * 60)
    print(f"  Phase -1 IMU 静息标定检查：{path.name}")
    print("=" * 60)
    print(f"  帧数={len(data)}  实测采样率≈{rate:.1f} Hz  稳定段(>{SKIP_SEC:.0f}s)样本={n_stable}")
    print()
    print(f"  ① 加速度模长（应≈{GRAVITY} m/s²）：")
    print(f"     全段 mean={acc_mag.mean():.3f}  median={np.median(acc_mag):.3f}")
    print(f"     稳定段 mean={acc_mean:.3f}  median={acc_median:.3f}   →  {'✅ PASS' if acc_ok else '❌ FAIL'}（容差 [{ACC_MAG_LO},{ACC_MAG_HI}]）")
    print()
    print(f"  ② 陀螺仪零偏 bias（稳定段三轴均值，rad/s）：")
    print(f"     bias = [{gyro_bias[0]:+.4f}, {gyro_bias[1]:+.4f}, {gyro_bias[2]:+.4f}]")
    print(f"     → 换算角速度：{[f'{v*180/np.pi:+.1f}°/s' for v in gyro_bias]}")
    print(f"     减 bias 后残差 std = [{gyro_std[0]:.4f}, {gyro_std[1]:.4f}, {gyro_std[2]:.4f}] rad/s → {'✅ PASS' if noise_ok else '❌ FAIL'}（上限 {GYRO_NOISE_MAX}）")
    print(f"     静息 gyro 模长 mean={gyro_mag_mean:.4f} rad/s")
    print()
    print(f"  ③ gyro bias 稳定性：前/后半段均值最大差={bias_drift:.4f} rad/s → {'✅ PASS' if drift_ok else '❌ FAIL'}（上限 {GYRO_BIAS_DRIFT_MAX}）")
    print()
    print(f"  总结：{'✅ 全部 PASS — IMU 健康，gyro bias 已估计，可进入 Phase 0' if passed else '❌ 存在 FAIL — 见上，需排查后再测'}")
    print("=" * 60)

    # 写标定参数
    out_json = path.with_name("imu_bias.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "source": str(path),
            "ts": f"{ts[0]:.3f}",
            "n_frames": int(len(data)),
            "rate_hz": round(rate, 2),
            "n_stable": int(n_stable),
            "acc_ref": {"mean": acc_mean, "median": acc_median, "target": GRAVITY},
            "gyro_bias_rad_s": [float(v) for v in gyro_bias],
            "gyro_bias_deg_s": [float(v * 180 / np.pi) for v in gyro_bias],
            "gyro_noise_std_rad_s": [float(v) for v in gyro_std],
            "gyro_bias_drift_rad_s": bias_drift,
            "gyro_scale": GYRO_SCALE,
            "acc_scale": ACC_SCALE,
            "passed": bool(passed),
        }, f, ensure_ascii=False, indent=2)
    print(f"  标定参数已写入 → {out_json}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
