#!/usr/bin/env python3
"""Pipeline 审计 · 任务#86：对比「prev_force 开 vs 关」对 pilot_001 zero-shot 结果的影响。

输入：
  - results/pilot_001/force_prediction.npy          （baseline，use_prev_force=True）
  - results/pilot_001_noprev/force_prediction.npy   （use_prev_force=False）
  - 02_处理/data/demos_weili/pilot_001.hdf5 的 force（FSR baseline 减除，thumb..pinky）

输出：
  - 并排打印两套 Pearson r / RMSE_z / lag / 峰值统计
  - overlay 对比图：上=FSR，中=baseline 预测，下=noprev 预测
  - compare_summary.json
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

FINGER_NAMES = ["拇指 Thumb", "食指 Index", "中指 Middle", "无名 Ring", "小指 Pinky"]
DRIVEN = [0, 1, 2]

WORKFLOW = Path(__file__).resolve().parent.parent
BASE_NPY = WORKFLOW / "03_推理" / "results" / "pilot_001" / "force_prediction.npy"
NOPREV_NPY = WORKFLOW / "03_推理" / "results" / "pilot_001_noprev" / "force_prediction.npy"
HDF5 = WORKFLOW / "02_处理" / "data" / "demos_weili" / "pilot_001.hdf5"
OUT = WORKFLOW / "03_推理" / "results" / "pilot_001_noprev"

REST_END, SINGLE_END, GRIP_END = 30.0, 80.0, 110.0


def load_fsr():
    with h5py.File(HDF5, "r") as f:
        ts = f["forceband/timeseries/timestamps"][:]
        fsr = f["forceband/timeseries/force"][:]  # (N,5) baseline减除
    return ts, fsr


def pearson(pred, fsr):
    out = {}
    for c in range(5):
        if pred[:, c].std() > 1e-6 and fsr[:, c].std() > 1e-6:
            r, p = stats.pearsonr(fsr[:, c], pred[:, c])
            out[c] = (float(r), float(p))
        else:
            out[c] = (float("nan"), float("nan"))
    driven = float(np.nanmean([out[c][0] for c in DRIVEN]))
    return out, driven


def zscore_rmse(pred, fsr):
    out = {}
    for c in range(5):
        zp = (pred[:, c] - pred[:, c].mean()) / (pred[:, c].std() + 1e-9)
        zf = (fsr[:, c] - fsr[:, c].mean()) / (fsr[:, c].std() + 1e-9)
        out[c] = float(np.sqrt(np.mean((zp - zf) ** 2)))
    driven = float(np.mean([out[c] for c in DRIVEN]))
    return out, driven


def cross_corr_lag(fsr, pred, max_lag_s=2.0, hz=1000.0):
    max_lag = int(max_lag_s * hz)
    out = {}
    for c in range(5):
        x = fsr[:, c].astype(np.float64); y = pred[:, c].astype(np.float64)
        x -= x.mean(); y -= y.mean()
        best_lag, best_abs = 0, -1.0
        for lag in range(-max_lag, max_lag + 1):
            r = (np.corrcoef(x[: len(x) - lag], y[lag:])[0, 1] if lag >= 0
                 else np.corrcoef(x[-lag:], y[: len(y) + lag])[0, 1])
            if abs(r) > best_abs:
                best_abs, best_lag = abs(r), lag
        out[c] = (best_lag / hz, float(best_abs))
    return out


def make_overlay(ts, fsr, base, noprev, out_png):
    t = ts
    fig, axes = plt.subplots(3, 1, figsize=(22, 15), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1]})
    stages = [(0, REST_END, "静息", "#eef2f7"),
              (REST_END, SINGLE_END, "单指按压", "#fff4e6"),
              (SINGLE_END, GRIP_END, "握力", "#e8f6ef")]
    for ax in axes:
        for lo, hi, label, color in stages:
            ax.axvspan(lo, hi, color=color, alpha=0.55, zorder=0)
            ax.text((lo + hi) / 2, 0.02, label, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=12, color="#444",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.9))
    for c in range(5):
        axes[0].plot(t, fsr[:, c], linewidth=0.7, color=f"C{c}", label=FINGER_NAMES[c])
    axes[0].set_ylabel("FSR (baseline减除)", fontsize=12)
    axes[0].set_title("上：FSR 真实压力  |  中：prev_force 开（baseline）  |  下：prev_force 关", fontsize=13)
    axes[0].legend(loc="upper right", ncol=5, fontsize=8); axes[0].grid(True, linestyle="--", alpha=0.3)

    for c in range(5):
        axes[1].plot(t, base[:, c], linewidth=0.7, color=f"C{c}")
    axes[1].set_ylabel("Pred（prev_force ON）", fontsize=12)
    axes[1].legend(loc="upper right", ncol=5, fontsize=8); axes[1].grid(True, linestyle="--", alpha=0.3)

    for c in range(5):
        axes[2].plot(t, noprev[:, c], linewidth=0.7, color=f"C{c}")
    axes[2].set_ylabel("Pred（prev_force OFF）", fontsize=12)
    axes[2].set_xlabel("Time (s)", fontsize=12)
    axes[2].legend(loc="upper right", ncol=5, fontsize=8); axes[2].grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    ts, fsr = load_fsr()
    base = np.load(BASE_NPY)
    noprev = np.load(NOPREV_NPY)
    n = min(len(ts), len(fsr), len(base), len(noprev))
    ts, fsr, base, noprev = ts[:n], fsr[:n], base[:n], noprev[:n]
    print(f"加载：N={n} 帧, 时长={ts[-1]:.1f}s")

    res = {}
    for tag, pred in [("prev_force_ON", base), ("prev_force_OFF", noprev)]:
        corr, driven_r = pearson(pred, fsr)
        rmse, driven_rmse = zscore_rmse(pred, fsr)
        lag = cross_corr_lag(fsr, pred)
        res[tag] = dict(pearson=corr, driven_r=driven_r, rmse_z=rmse,
                        driven_rmse=driven_rmse, lag=lag)

    print("\n" + "=" * 100)
    print(f"{'手指':<10} | {'r(ON)':>8} {'r(OFF)':>8} {'Δr':>8} | "
          f"{'RMSE_z(ON)':>11} {'RMSE_z(OFF)':>11} {'ΔRMSE':>8} | {'lag_ON':>7} {'lag_OFF':>7}")
    print("=" * 100)
    for c in range(5):
        r_on, r_off = res["prev_force_ON"]["pearson"][c][0], res["prev_force_OFF"]["pearson"][c][0]
        m_on, m_off = res["prev_force_ON"]["rmse_z"][c], res["prev_force_OFF"]["rmse_z"][c]
        l_on, l_off = res["prev_force_ON"]["lag"][c][0], res["prev_force_OFF"]["lag"][c][0]
        print(f"{FINGER_NAMES[c]:<10} | {r_on:>+8.3f} {r_off:>+8.3f} {r_off-r_on:>+8.3f} | "
              f"{m_on:>11.3f} {m_off:>11.3f} {m_off-m_on:>+8.3f} | {l_on:>+7.2f} {l_off:>+7.2f}")
    print("-" * 100)
    dr_on, dr_off = res["prev_force_ON"]["driven_r"], res["prev_force_OFF"]["driven_r"]
    dm_on, dm_off = res["prev_force_ON"]["driven_rmse"], res["prev_force_OFF"]["driven_rmse"]
    print(f"{'driven均值':<10} | {dr_on:>+8.3f} {dr_off:>+8.3f} {dr_off-dr_on:>+8.3f} | "
          f"{dm_on:>11.3f} {dm_off:>11.3f} {dm_off-dm_on:>+8.3f}")
    print("=" * 100)

    make_overlay(ts, fsr, base, noprev, OUT / "compare_prev_force_overlay.png")

    # summary（可 JSON 序列化）
    def ser(d):
        return {FINGER_NAMES[c]: dict(r=d["pearson"][c][0], rmse_z=d["rmse_z"][c],
                                      lag=d["lag"][c][0]) for c in range(5)}
    summary = {
        "n_frames": int(n), "duration_s": float(ts[-1]),
        "prev_force_ON": dict(fingers=ser(res["prev_force_ON"]),
                              driven_r=res["prev_force_ON"]["driven_r"],
                              driven_rmse=res["prev_force_ON"]["driven_rmse"]),
        "prev_force_OFF": dict(fingers=ser(res["prev_force_OFF"]),
                               driven_r=res["prev_force_OFF"]["driven_r"],
                               driven_rmse=res["prev_force_OFF"]["driven_rmse"]),
    }
    with open(OUT / "compare_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n已写出 compare_prev_force_overlay.png / compare_summary.json")


if __name__ == "__main__":
    main()
