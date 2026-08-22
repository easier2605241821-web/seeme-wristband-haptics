#!/usr/bin/env python3
"""Pipeline 审计 · 任务#91 补充：用 demo_00（唯一五指全激活样本）实证五指顺序。

demo_00 的 GT force 五指 std 都 > 0，可对全部 5 通道做交叉相关，验证
index 0-4 = thumb/index/middle/ring/pinky 是否成立（对角占优）。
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
PRED_NPY = WF / "03_推理" / "results" / "official_demo00" / "force_prediction.npy"
DEMO = FORCEBAND / "data" / "demos" / "demo_00.hdf5"
OUT = WF / "03_推理" / "results" / "official_demo00"


def main():
    pred = np.load(PRED_NPY)
    with h5py.File(DEMO, "r") as f:
        ts = f["forceband/timeseries"]
        gt = ts["force"][:]
        timestamps = ts["timestamps"][:]
    n = min(len(pred), len(gt))
    pred, gt = pred[:n], gt[:n]
    gt_std = gt.std(axis=0)
    print(f"demo_00：N={n}, 时长={timestamps[-1]:.1f}s")
    print("GT std:", {FINGER_NAMES[c]: round(float(gt_std[c]), 2) for c in range(5)})

    # 逐指 Pearson r
    print("\n逐指 Pearson r（pred vs GT）：")
    for c in range(5):
        r, p = stats.pearsonr(gt[:, c], pred[:, c])
        print(f"  {FINGER_CN[c]:<4} r={r:+.3f}")

    # 5×5 交叉相关矩阵
    corr = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            corr[i, j] = stats.pearsonr(gt[:, j], pred[:, i])[0]
    print("\n交叉相关矩阵（pred 行 × GT 列）：")
    print("pred\\GT  " + "".join(f"{FINGER_NAMES[j]:>9}" for j in range(5)))
    for i in range(5):
        print(f"{FINGER_NAMES[i]:<8}" + "".join(f"{corr[i, j]:>+9.3f}" for j in range(5)))

    print("\n每行 argmax 及对角值：")
    diag_ok = True
    for i in range(5):
        jmax = int(np.argmax(corr[i]))
        diag = corr[i, i]
        ok = "✓" if jmax == i else f"✗(→{FINGER_CN[jmax]})"
        if jmax != i:
            diag_ok = False
        print(f"  pred[{i}] {FINGER_CN[i]:<4} 对角={diag:+.3f}  行最大→GT[{jmax}] {FINGER_CN[jmax]:<4} {ok}")
    print(f"\n结论：五指顺序对角{'占优 ✓' if diag_ok else '不占优 ✗'}")

    # 图
    fig, axes = plt.subplots(5, 1, figsize=(22, 13), sharex=True)
    fig.suptitle("官方 demo_00（五指全激活）：GT force vs 预测（验证五指顺序）", fontsize=12)
    t = timestamps[:n]
    for c in range(5):
        axes[c].plot(t, gt[:, c], label="GT", linewidth=0.7, color="C0")
        axes[c].plot(t, pred[:, c], label="Pred", linewidth=0.7, color="C1", alpha=0.85)
        axes[c].set_ylabel(FINGER_NAMES[c]); axes[c].grid(True, linestyle="--", alpha=0.3)
        axes[c].legend(loc="upper right", ncol=2, fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "demo00_gt_vs_pred.png", dpi=120)
    plt.close(fig)

    summary = {
        "demo": "demo_00", "n_frames": int(n),
        "gt_std": {FINGER_NAMES[c]: float(gt_std[c]) for c in range(5)},
        "pearson_r": {FINGER_NAMES[c]: float(stats.pearsonr(gt[:, c], pred[:, c])[0]) for c in range(5)},
        "cross_corr_matrix": corr.tolist(),
        "diagonal_dominant": bool(diag_ok),
    }
    with open(OUT / "finger_order_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n已写出 demo00_gt_vs_pred.png / finger_order_summary.json")


if __name__ == "__main__":
    main()
