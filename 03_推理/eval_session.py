#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B 阶段单 session 完整评估包生成器（一站式）。

对【已转换的 1000Hz HDF5】一次性产出：
  1. 三模态 overlay（EMG RMS 8ch / IMU acc 模长 / FSR 5 指，同一时间轴，标注 B 阶段段落）
  2. FSR 真实响应曲线（5 指 rel ADC）
  3. zero-shot 预测力曲线 + 预测 vs FSR 逐指对比（标定后 overlay）
  4. 指标：Pearson r、MAE、RMSE、R²（另附尺度无关 zRMSE）

【指标口径（与 A 阶段 linear calibration 一致）】
  - Pearson r  : 尺度无关，FSR 真值 vs 预测力（权威指标）
  - zRMSE      : 两侧各自 z-score 后 RMSE，尺度无关，完全不相关基线 = √2 ≈ 1.414
  - MAE_cal    : 预测力经最小二乘线性标定（FSR ≈ W·pred + b）后与 FSR 的 MAE，单位 ADC
  - RMSE_cal   : 标定后 RMSE，单位 ADC
  - R²_cal     : 标定后决定系数（线性标定能解释多少方差）
  注：预测力（模型输出单位）与 FSR（rel ADC）尺度不同，MAE/RMSE/R² 必须在
      标定后尺度上比较才有意义；Pearson r 与 zRMSE 本身尺度无关。

用法（务必用 GPU 环境）：
  C:/.../ForceBand/.venv-gpu/Scripts/python.exe eval_session.py --hdf5 02_处理/data/demos_weili/b_stage_s01.hdf5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import h5py
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

import torch

_SCRIPT_DIR = Path(__file__).resolve().parent          # 03_推理/
_FINETUNE_DIR = _SCRIPT_DIR.parent / "04_微调"
for _p in (_SCRIPT_DIR, _FINETUNE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from zero_shot_infer import (  # noqa: E402
    load_converted, load_checkpoint_module, run_rollout, emg_rms_envelope,
    FINGER_NAMES, DEFAULT_CHECKPOINT, WINDOW_LENGTH,
)

FINGER_CN = ["拇指", "食指", "中指", "无名指", "小指"]

# B 阶段段落（与 collect_sync.py 的 BSTAGE_* 常量一致）
#   新协议：S0 静息15s → S1 五指独立自然力度(5指×3次×8s=120s) → S2 全手握力(4次×6s=24s) → S3 静息15s
BSTAGE_SEGMENTS = [
    ("S0 静息",      0.0, 15.0),
    ("S1 五指独立",  15.0, 135.0),
    ("S2 全手握力",  135.0, 159.0),
    ("S3 静息",      159.0, 174.0),
    ("余量",         174.0, 180.0),
]
SEG_COLORS = ["#e8f4f8", "#fdf2e9", "#eafaf1", "#fdedec", "#f4f6f7"]


def _accel_magnitude(imu: np.ndarray) -> np.ndarray:
    """转换后 IMU 10 维 [quat4, gyro3, acc3] → 加速度模长（去重力=减中位数）。"""
    acc = imu[:, 7:10]
    mag = np.sqrt((acc ** 2).sum(axis=1))
    return mag - np.median(mag)


def _draw_segments(ax, t_max: float) -> None:
    """在子图上标注 B 阶段段落背景 + 文字。"""
    for (label, s, e), color in zip(BSTAGE_SEGMENTS, SEG_COLORS):
        e = min(e, t_max)
        if e <= s:
            continue
        ax.axvspan(s, e, color=color, alpha=0.5, zorder=0)
        ax.text((s + e) / 2, 0.98, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color="#555", zorder=3)


def _metrics(force: np.ndarray, pred: np.ndarray) -> dict:
    """每指计算 Pearson r / zRMSE / 标定后 MAE·RMSE·R²。"""
    n = min(len(force), len(pred))
    f = force[:n]
    p = pred[:n]
    out = {}
    for c in range(5):
        y, x = f[:, c], p[:, c]
        row = {}
        # Pearson r（无方差则跳过）
        if x.std() > 1e-6 and y.std() > 1e-6:
            row["pearson_r"] = float(stats.pearsonr(y, x)[0])
        else:
            row["pearson_r"] = None
        # zRMSE（尺度无关）
        zy = (y - y.mean()) / (y.std() + 1e-12)
        zx = (x - x.mean()) / (x.std() + 1e-12)
        row["zrmse"] = float(np.sqrt(np.mean((zy - zx) ** 2)))
        # 线性标定 FSR ≈ W·pred + b（在整段拟合；正式微调后对比也用同一口径）
        if x.std() > 1e-9:
            W, b = np.polyfit(x, y, 1)
            cal = W * x + b
        else:
            W, b, cal = 0.0, float(y.mean()), np.full_like(x, float(y.mean()))
        row["W"] = float(W)
        row["b"] = float(b)
        row["mae_cal"] = float(np.mean(np.abs(y - cal)))
        row["rmse_cal"] = float(np.sqrt(np.mean((y - cal) ** 2)))
        ss_res = float(np.sum((y - cal) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        row["r2_cal"] = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None
        out[FINGER_CN[c]] = row
    return out


def print_metrics(m: dict) -> None:
    print("\n" + "=" * 78)
    print("  B 阶段单 session 指标（zero-shot baseline）")
    print("=" * 78)
    print(f"  {'手指':<8}{'Pearson r':>10}{'zRMSE':>9}{'MAE_cal':>10}{'RMSE_cal':>11}{'R²_cal':>10}   (MAE/RMSE 单位=ADC rel)")
    print("-" * 78)
    for name in FINGER_CN:
        d = m[name]
        r = f"{d['pearson_r']:+.3f}" if d["pearson_r"] is not None else "  n/a"
        r2 = f"{d['r2_cal']:+.3f}" if d["r2_cal"] is not None else "  n/a"
        print(f"  {name:<8}{r:>10}{d['zrmse']:>9.3f}{d['mae_cal']:>10.1f}{d['rmse_cal']:>11.1f}{r2:>10}")
    print("-" * 78)
    # 均值（仅统计有 r 的手指）
    rs = [m[n]["pearson_r"] for n in FINGER_CN if m[n]["pearson_r"] is not None]
    zs = [m[n]["zrmse"] for n in FINGER_CN]
    if rs:
        print(f"  {'均值':<8}{np.mean(rs):>+10.3f}{np.mean(zs):>9.3f}")
    print("  参考：zRMSE ≈ 1.414 表示完全不相关；r≈0 表示 zero-shot 未迁移。")


def evaluate(hdf5_path: Path, checkpoint_path: Path, output_dir: Path, device: torch.device) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    print("📂 读取已转换 HDF5（零预处理）:", hdf5_path.name)
    data = load_converted(hdf5_path)
    emg, imu, timestamps, force = data["emg"], data["imu"], data["timestamps"], data["force"]
    n = min(len(emg), len(imu), len(force))
    emg, imu, timestamps, force = emg[:n], imu[:n], timestamps[:n], force[:n]
    t = timestamps
    t_max = float(t[-1]) if len(t) else 0.0
    print(f"   emg={emg.shape} imu={imu.shape} force={force.shape} 时长={t_max:.1f}s")

    if n < WINDOW_LENGTH:
        print(f"❌ 数据不足一个窗口 ({n} < {WINDOW_LENGTH})，请采集至少 10 秒")
        sys.exit(1)

    print("🧠 加载官方预训练 checkpoint（zero-shot，不微调）")
    model = load_checkpoint_module(checkpoint_path, device)

    print("🚀 rollout 推理中…")
    pred = run_rollout(model, emg, imu, device)
    print(f"   预测完成: {pred.shape}")

    # ── 保存预测 ──
    np.save(output_dir / "force_prediction.npy", pred)
    csv_data = np.column_stack([t[: len(pred)], pred])
    np.savetxt(output_dir / "force_prediction.csv", csv_data, delimiter=",",
               header="timestamp," + ",".join(FINGER_CN), comments="",
               fmt=["%.4f"] + ["%.4f"] * 5)

    # ── 图 1：三模态 overlay（FSR / IMU acc / EMG RMS）──
    rms = emg_rms_envelope(emg)
    acc = _accel_magnitude(imu)
    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)
    fig.suptitle(f"{hdf5_path.stem} — 三模态 overlay（同一 1000Hz 时间轴）", fontsize=12)
    ax = axes[0]
    for c in range(5):
        ax.plot(t, force[:, c], lw=0.9, label=f"{FINGER_CN[c]}")
    ax.set_ylabel("FSR rel ADC")
    ax.set_title("FSR 5 指（baseline 后）")
    ax.legend(ncol=5, fontsize=8)
    ax.grid(alpha=0.3)
    _draw_segments(ax, t_max)

    ax = axes[1]
    ax.plot(t, acc, color="tab:green", lw=0.8, label="IMU acc 模长（去重力）")
    ax.set_ylabel("m/s²")
    ax.set_title("IMU 加速度模长（动态分量）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _draw_segments(ax, t_max)

    ax = axes[2]
    for c in range(8):
        ax.plot(t, rms[: len(t), c], lw=0.5, alpha=0.8, label=f"EMG{c+1}")
    ax.set_ylabel("EMG RMS (μV)")
    ax.set_title("EMG 8ch RMS 包络（200ms 窗）")
    ax.legend(ncol=8, fontsize=7, loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_xlabel("时间 (s)")
    _draw_segments(ax, t_max)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(output_dir / "triple_overlay.png", dpi=130)
    plt.close(fig)

    # ── 图 2：FSR 真实响应曲线（5 指独立）──
    fig, axes = plt.subplots(5, 1, figsize=(16, 12), sharex=True)
    fig.suptitle(f"{hdf5_path.stem} — FSR 真实响应曲线（5 指 rel ADC）", fontsize=12)
    for c in range(5):
        ax = axes[c]
        ax.plot(t, force[:, c], lw=0.7, color=f"C{c}")
        ax.set_ylabel(FINGER_CN[c])
        ax.grid(alpha=0.3)
        _draw_segments(ax, t_max)
    axes[-1].set_xlabel("时间 (s)")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(output_dir / "fsr_response.png", dpi=130)
    plt.close(fig)

    # ── 图 3：预测 vs FSR 逐指对比（标定后 overlay）──
    fig, axes = plt.subplots(5, 1, figsize=(16, 12), sharex=True)
    fig.suptitle(f"{hdf5_path.stem} — zero-shot 预测 vs FSR 真值（标定后叠加）", fontsize=12)
    for c in range(5):
        ax = axes[c]
        y, x = force[:, c], pred[:, c]
        ax.plot(t, y, lw=0.7, color="#c0392b", label="FSR 真值")
        if x.std() > 1e-9:
            W, b = np.polyfit(x, y, 1)
            cal = W * x + b
        else:
            cal = x
        ax.plot(t, cal, lw=0.7, color="#2471a3", alpha=0.9, label="预测(标定后)")
        r = stats.pearsonr(y, x)[0] if (x.std() > 1e-6 and y.std() > 1e-6) else float("nan")
        ax.set_ylabel(FINGER_CN[c])
        ax.set_title(f"{FINGER_CN[c]}  r={r:+.3f}", fontsize=9, loc="left")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
        _draw_segments(ax, t_max)
    axes[-1].set_xlabel("时间 (s)")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(output_dir / "pred_vs_fsr.png", dpi=130)
    plt.close(fig)

    # ── 指标 ──
    m = _metrics(force, pred)
    print_metrics(m)

    result = {
        "input": str(hdf5_path),
        "checkpoint": str(checkpoint_path),
        "n_frames": int(len(pred)),
        "duration_s": float(t_max),
        "note": "MAE_cal/RMSE_cal/R²_cal 为预测力经线性标定(FSR≈W·pred+b)后的口径，单位 ADC rel；zRMSE 尺度无关(不相关≈1.414)",
        "fingers": m,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 评估包已生成 → {output_dir}")
    print(f"   triple_overlay.png / fsr_response.png / pred_vs_fsr.png / force_prediction.png / metrics.json")


def main():
    parser = argparse.ArgumentParser(description="B 阶段单 session 完整评估包（三模态 overlay + FSR + zero-shot + 四指标）")
    parser.add_argument("--hdf5", type=str, required=True, help="已转换的 1000Hz HDF5 路径")
    parser.add_argument("--checkpoint", type=str, default=None, help="checkpoint 路径（默认官方预训练）")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录（默认 results/<stem>/）")
    parser.add_argument("--cpu", action="store_true", help="强制 CPU")
    args = parser.parse_args()

    hdf5_path = Path(args.hdf5)
    if not hdf5_path.exists():
        print(f"❌ HDF5 不存在: {hdf5_path}")
        sys.exit(1)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else DEFAULT_CHECKPOINT
    output_dir = Path(args.output_dir) if args.output_dir else _SCRIPT_DIR / "results" / hdf5_path.stem

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print("🖥️  设备:", device)
    evaluate(hdf5_path, checkpoint_path, output_dir, device)


if __name__ == "__main__":
    main()
