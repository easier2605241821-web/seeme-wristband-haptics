#!/usr/bin/env python3
"""Pipeline 审计 · 任务#88 + #91：官方样本验证 + 五指顺序确认。

任务#88：官方 demo_36（demo_val 集）走 zero_shot_infer.py（rollout）后，预测力 vs 官方 GT force，
        计算逐指 Pearson r，验证是否能恢复到官方水平（官方 demo_val zero-shot r≈0.59，手指均值）。

任务#91：做 5×5 交叉相关矩阵（预测通道 × GT 通道），对角线是否占优 → 确认 index 0-4 =
         thumb/index/middle/ring/pinky。demo_36 的 ring/pinky 真值若全零，则该两列无方差，
         用 thumb/index/middle 三列对角验证即可。

输入：
  - results/official_demo36/force_prediction.npy   （rollout 预测 (N,5)）
  - ForceBand/data/demos/demo_36.hdf5               （emg 24列→[1:9]，imu(10)，force(5) GT）
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
FINGER_CN = ["拇指", "食指", "中指", "无名", "小指"]

WF = Path(r"C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流")
FORCEBAND = Path(r"C:/Users/26052/Desktop/SeeMe/ForceBand")
PRED_NPY = WF / "03_推理" / "results" / "official_demo36" / "force_prediction.npy"
DEMO = FORCEBAND / "data" / "demos" / "demo_36.hdf5"
OUT = WF / "03_推理" / "results" / "official_demo36"


def main():
    pred = np.load(PRED_NPY)  # (N,5)
    with h5py.File(DEMO, "r") as f:
        ts = f["forceband/timeseries"]
        emg24 = ts["emg"][:]
        imu = ts["imu"][:]
        gt = ts["force"][:]           # (N,5) GT sensor units
        timestamps = ts["timestamps"][:]
    emg = emg24[:, 1:9]
    print(f"官方 demo_36：emg24={emg24.shape}→emg={emg.shape}, imu={imu.shape}, gt={gt.shape}, "
          f"时长={timestamps[-1]:.1f}s")
    print(f"预测 shape={pred.shape}")

    n = min(len(pred), len(gt))
    pred, gt = pred[:n], gt[:n]

    # ── GT 各通道方差（判断哪些手指真被驱动）──
    gt_std = gt.std(axis=0)
    print("\nGT force 各通道 std：", {FINGER_NAMES[c]: round(float(gt_std[c]), 2) for c in range(5)})

    # ── 任务#88：逐指 Pearson r ──
    print("\n" + "=" * 70)
    print("任务#88：官方 demo_36 rollout zero-shot（pred vs GT）")
    print("=" * 70)
    print(f"{'手指':<8}{'GT std':>10}{'Pearson r':>12}{'p值':>12}")
    rs = []
    for c in range(5):
        if gt_std[c] > 1e-6 and pred[:, c].std() > 1e-6:
            r, p = stats.pearsonr(gt[:, c], pred[:, c])
            rs.append(r)
            print(f"{FINGER_CN[c]:<8}{gt_std[c]:>10.2f}{r:>+12.3f}{p:>12.2e}")
        else:
            rs.append(float("nan"))
            print(f"{FINGER_CN[c]:<8}{gt_std[c]:>10.2f}{'NaN':>12}{'(无方差)':>12}")
    # 手指均值（与官方 0.59 同口径：nanmean 排除无方差通道）
    mean_r = float(np.nanmean(rs))
    driven_r = float(np.nanmean([rs[0], rs[1], rs[2]]))
    print("-" * 70)
    print(f"手指均值 r（nanmean）= {mean_r:+.3f}   （官方 demo_val 整体≈0.59）")
    print(f"driven(拇/食/中) 均值 r = {driven_r:+.3f}")

    # ── 任务#91：5×5 交叉相关矩阵 ──
    print("\n" + "=" * 70)
    print("任务#91：预测通道 × GT 通道 交叉相关矩阵（对角应占优）")
    print("=" * 70)
    corr_mat = np.zeros((5, 5))
    for i in range(5):  # pred channel
        for j in range(5):  # gt channel
            if gt[:, j].std() > 1e-6 and pred[:, i].std() > 1e-6:
                corr_mat[i, j] = stats.pearsonr(gt[:, j], pred[:, i])[0]
            else:
                corr_mat[i, j] = np.nan
    hdr = "预测\\GT  " + "".join(f"{FINGER_NAMES[j]:>9}" for j in range(5))
    print(hdr)
    for i in range(5):
        row = f"{FINGER_NAMES[i]:<8}" + "".join(
            (f"{corr_mat[i, j]:>+9.3f}" if not np.isnan(corr_mat[i, j]) else f"{'NaN':>9}")
            for j in range(5))
        print(row)
    # 每行 argmax（预测通道 i 最相关于哪个 GT 通道）
    print("\n每行最大相关（预测通道 → 应命中自身对角线）：")
    diag_ok = True
    for i in range(5):
        if np.isnan(corr_mat[i]).all():
            print(f"  pred[{i}] {FINGER_CN[i]:<4} → 该行全 NaN（无有效 GT）")
            continue
        jmax = int(np.nanargmax(corr_mat[i]))
        ok = "✓" if jmax == i else f"✗(实际→{FINGER_CN[jmax]})"
        if jmax != i:
            diag_ok = False
        print(f"  pred[{i}] {FINGER_CN[i]:<4} → GT[{jmax}] {FINGER_CN[jmax]:<4} {ok}")

    # ── overlay 图 ──
    fig, axes = plt.subplots(5, 1, figsize=(22, 13), sharex=True)
    fig.suptitle("官方 demo_36：GT force vs ForceBand rollout 预测（验证输入 pipeline）", fontsize=12)
    t = timestamps[:n]
    for c in range(5):
        axes[c].plot(t, gt[:, c], label="GT", linewidth=0.8, color="C0")
        axes[c].plot(t, pred[:, c], label="Pred", linewidth=0.8, color="C1", alpha=0.85)
        axes[c].set_ylabel(FINGER_NAMES[c]); axes[c].grid(True, linestyle="--", alpha=0.3)
        axes[c].legend(loc="upper right", ncol=2, fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "official_demo36_gt_vs_pred.png", dpi=130)
    plt.close(fig)

    summary = {
        "demo": "demo_36",
        "n_frames": int(n),
        "duration_s": float(timestamps[-1]),
        "gt_std": {FINGER_NAMES[c]: float(gt_std[c]) for c in range(5)},
        "pearson_r": {FINGER_NAMES[c]: (float(rs[c]) if not np.isnan(rs[c]) else None) for c in range(5)},
        "pearson_r_mean": mean_r,
        "pearson_r_driven_mean": driven_r,
        "cross_corr_matrix": corr_mat.tolist(),
        "diagonal_dominant": bool(diag_ok),
    }
    with open(OUT / "official_validate_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n已写出 official_demo36_gt_vs_pred.png / official_validate_summary.json")


if __name__ == "__main__":
    main()
