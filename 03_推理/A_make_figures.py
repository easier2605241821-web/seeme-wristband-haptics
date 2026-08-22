#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A 阶段标定证伪 —— 配图重生成（修复中文字体 + 补充散点图）"""
import csv
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results", "pilot_001")
OUT = os.path.join(BASE, "results", "A_linear_calibration")
os.makedirs(OUT, exist_ok=True)

FINGER_NAMES = ["拇指", "食指", "中指", "无名指", "小指"]
FSR_CH = [4, 3, 2, 1, 0]  # a4,a3,a2,a1,a0 -> thumb..pinky
DRIVEN = [0, 1, 2]

def load(p):
    with open(p) as f:
        r = csv.reader(f)
        h = next(r)
        rows = [[float(x) for x in row] for row in r]
    return np.asarray(rows)

P = load(os.path.join(RES, "prediction_force.csv"))
F = load(os.path.join(RES, "FSR_ADC.csv"))
t = P[:, 0]
pred = P[:, 1:6]
fsr = F[:, 1 + np.array(FSR_CH)]
n = len(P)
cut = int(n * 0.80)
tr = slice(0, cut); te = slice(cut, n)

# ---- 图1：时间序列叠加（test 段前 8s）----
fig, axes = plt.subplots(3, 1, figsize=(13, 8.5), sharex=True)
s0, s1 = cut, cut + 8000
for k, i in enumerate(DRIVEN):
    ax = axes[k]
    W, b = np.polyfit(pred[tr, i], fsr[tr, i], 1)
    cal = W * pred[:, i] + b
    r_v = stats.pearsonr(fsr[te, i], cal[te])[0]
    ax.plot(t[s0:s1], fsr[s0:s1, i], color="#c0392b", lw=1.1, alpha=0.95, label="FSR 真值 (ADC)")
    ax.plot(t[s0:s1], cal[s0:s1], color="#2471a3", lw=1.1, alpha=0.95, label="标定后 W·pred+b")
    ax.set_ylabel(f"{FINGER_NAMES[i]}\n(ADC)", fontsize=11)
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    ax.grid(alpha=0.3)
    ax.set_title(f"{FINGER_NAMES[i]}  ——  test 段，标定后 Pearson r = {r_v:+.3f}", fontsize=10.5, loc="left")
axes[-1].set_xlabel("时间 (s)", fontsize=11)
fig.suptitle("A 阶段标定证伪：线性标定只对齐尺度，不改变波形相关性（test 段放大 8s）", fontsize=12.5)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(OUT, "A_calibration_before_after_overlay.png"), dpi=110)
plt.close(fig)

# ---- 图2：散点 + 拟合线（5 指，全序列）----
fig, axes = plt.subplots(1, 5, figsize=(19, 3.8))
for i, ax in enumerate(axes):
    x = pred[:, i]
    y = fsr[:, i]
    W, b = np.polyfit(x, y, 1)
    r_v = stats.pearsonr(x, y)[0]
    r2_v = r_v ** 2
    # 抽样画点（避免百万点卡顿）
    idx = np.random.default_rng(0).choice(n, size=min(30000, n), replace=False)
    ax.scatter(x[idx], y[idx], s=3, alpha=0.12, color="#5d6d7e", edgecolors="none")
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, W * xs + b, color="#e74c3c", lw=2, label=f"拟合 FSR={W:.2f}·pred+{b:.0f}")
    ax.set_title(f"{FINGER_NAMES[i]}\nr={r_v:+.3f}  R²={r2_v:.3f}", fontsize=10)
    ax.set_xlabel("预测力 pred", fontsize=9)
    if i == 0:
        ax.set_ylabel("FSR ADC", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.25)
fig.suptitle("A 阶段标定证伪：逐指 pred vs FSR 散点 + 最优线性拟合线（点云无线性结构 → r≈0）", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(OUT, "A_calibration_scatter.png"), dpi=110)
plt.close(fig)

print("配图已生成：")
print("  ", os.path.join(OUT, "A_calibration_before_after_overlay.png"))
print("  ", os.path.join(OUT, "A_calibration_scatter.png"))
