#!/usr/bin/env python3
"""pilot_001 zero-shot 迁移可行性分析（不微调）

输入：
  - 03_推理/results/pilot_001/force_prediction.npy   （预测力 (N,5) thumb..pinky，1000Hz）
  - 02_处理/data/demos_weili/pilot_001.hdf5          （timestamps + force(baseline减除) 1000Hz）
  - 01_采集/data/calibration/pilot_001_force.csv      （原始 ADC a0..a7 + host_s）

输出（同 1000Hz 时间轴，timestamps 从 0 开始）：
  - prediction_force.csv : timestamp, thumb,index,middle,ring,pinky（预测力）
  - FSR_ADC.csv          : timestamp, a0..a7（原始 ADC，重采样到同一网格）

分析：
  - Pearson r（每指 + driven-finger 均值 thumb/index/middle）
  - RMSE（z-score 归一化，无量纲，衡量形状匹配）
  - lag（互相关，预测力相对 FSR 的延迟，±2s 内搜最大 |r|）
  - 峰值检测（单指段 30–80s：按压开始/峰值/释放 对比）
  - overlay 图（上：FSR ADC；下：预测力；标注 静息/单指/握力）

手指顺序：thumb=0, index=1, middle=2, ring=3, pinky=4（与模型输出一致）
FSR 通道重排（convert_to_forceband.py 已做）：A0=小指..A4=拇指 → thumb..pinky
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy import stats
from scipy.interpolate import interp1d
from scipy.signal import find_peaks

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

FINGER_NAMES = ["拇指 Thumb", "食指 Index", "中指 Middle", "无名 Ring", "小指 Pinky"]
FINGER_CN = ["拇指", "食指", "中指", "无名指", "小指"]
DRIVEN = [0, 1, 2]  # thumb/index/middle（官方报告口径）

WORKFLOW = Path(__file__).resolve().parent.parent
PRED_NPY = WORKFLOW / "03_推理" / "results" / "pilot_001" / "force_prediction.npy"
HDF5 = WORKFLOW / "02_处理" / "data" / "demos_weili" / "pilot_001.hdf5"
FORCE_CSV = WORKFLOW / "01_采集" / "data" / "calibration" / "pilot_001_force.csv"
OUT = WORKFLOW / "03_推理" / "results" / "pilot_001"

# pilot 协议阶段（秒）
REST_END = 30.0
SINGLE_END = 80.0
GRIP_END = 110.0


def load_all():
    pred = np.load(PRED_NPY)  # (N,5)
    with h5py.File(HDF5, "r") as f:
        ts = f["forceband/timeseries/timestamps"][:]      # (N,)
        fsr_rel = f["forceband/timeseries/force"][:]      # (N,5) baseline减除，thumb..pinky
    # 原始 ADC a0..a7 重采样到同一 1000Hz 网格
    host_s, adc8 = [], []
    with open(FORCE_CSV) as fp:
        r = csv.DictReader(fp)
        for row in r:
            host_s.append(float(row["host_s"]))
            adc8.append([float(row[f"a{i}"]) for i in range(8)])
    host_s = np.array(host_s)
    adc8 = np.array(adc8)  # (M,8)
    # t_start = max(三流起始)；这里 force.csv 起点与 hdf5 timestamps 起点差 = host_s[0] 对应 ts=0 的偏移
    # 由 convert 的 align_to_grid: ts_out = host_time - t_start，故 t_start = max(emg0,imu0,fsr0)
    # 直接用 host_s 重采样到 ts 网格：ts = host_s - offset, offset 使 ts 从 0 对齐
    # 更稳：host_s 与 ts 首尾对齐，offset = host_s[0] - ts[0] （ts[0]=0）
    offset = host_s[0] - ts[0]
    adc8_grid = interp1d(host_s - offset, adc8, axis=0, kind="linear",
                         bounds_error=False, fill_value="extrapolate")(ts)
    return ts, pred, fsr_rel, adc8_grid


def pearson(pred, fsr):
    out = {}
    for c in range(5):
        r, p = stats.pearsonr(fsr[:, c], pred[:, c])
        out[c] = (r, p)
    driven_r = float(np.mean([out[c][0] for c in DRIVEN]))
    return out, driven_r


def zscore_rmse(pred, fsr):
    """z-score 归一化后 RMSE（无量纲）。完全线性相关→0；不相关→~sqrt(2)=1.414"""
    out = {}
    for c in range(5):
        zp = (pred[:, c] - pred[:, c].mean()) / (pred[:, c].std() + 1e-9)
        zf = (fsr[:, c] - fsr[:, c].mean()) / (fsr[:, c].std() + 1e-9)
        out[c] = float(np.sqrt(np.mean((zp - zf) ** 2)))
    driven = float(np.mean([out[c] for c in DRIVEN]))
    return out, driven


def cross_corr_lag(fsr, pred, max_lag_s=2.0, hz=1000.0):
    """互相关找最佳 lag（秒）。正 lag = 预测力滞后于 FSR。返回每指最佳 lag 及该处 r。"""
    max_lag = int(max_lag_s * hz)
    out = {}
    for c in range(5):
        x = fsr[:, c].astype(np.float64)
        y = pred[:, c].astype(np.float64)
        x = x - x.mean()
        y = y - y.mean()
        best_lag, best_r, best_abs = 0, 0.0, -1.0
        for lag in range(-max_lag, max_lag + 1):
            if lag >= 0:
                r = np.corrcoef(x[: len(x) - lag], y[lag:])[0, 1]
            else:
                r = np.corrcoef(x[-lag:], y[: len(y) + lag])[0, 1]
            if abs(r) > best_abs:
                best_abs, best_r, best_lag = abs(r), r, lag
        out[c] = (best_lag / hz, float(best_r))
    return out


def detect_presses(sig, ts, lo, hi, distance_s=2.0, hz=1000.0, height=None):
    """在 [lo,hi] 段用 find_peaks 检测按压峰，返回 (peak_idx, onset_idx, offset_idx) 列表。
    onset=峰前首个回落到基线(峰高10%)的点；offset=峰后首个回落到基线10%的点。"""
    m = (ts >= lo) & (ts < hi)
    seg = sig[m]
    seg_ts = ts[m]
    if height is None:
        noise = np.std(sig[ts < REST_END])
        height = max(3.0 * noise, 0.05 * (seg.max() - seg.min()))
    dist = int(distance_s * hz)
    pk, _ = find_peaks(seg, height=height, distance=dist)
    presses = []
    for p in pk:
        peak_h = seg[p]
        thresh = peak_h * 0.10
        # onset：向左找第一个 <= thresh（或到段起点）
        on = p
        while on > 0 and seg[on] > thresh:
            on -= 1
        # offset：向右找第一个 <= thresh（或到段终点）
        off = p
        while off < len(seg) - 1 and seg[off] > thresh:
            off += 1
        presses.append((int(on), int(p), int(off)))
    return presses, seg_ts


def peak_analysis(ts, pred, fsr_rel):
    """单指段 30–80s：对每个手指，检测 FSR 峰，再在预测力同一通道找对应峰，
    对比按压开始/峰值/释放时间。"""
    rows = []
    for c in range(5):
        fsr_presses, seg_ts = detect_presses(fsr_rel[:, c], ts, SINGLE_END - 50, SINGLE_END)
        pred_presses, _ = detect_presses(pred[:, c], ts, SINGLE_END - 50, SINGLE_END)
        for i, (on, p, off) in enumerate(fsr_presses):
            t_on, t_pk, t_off = seg_ts[on], seg_ts[p], seg_ts[off]
            # 预测力对应峰：找同一时间窗内最近峰
            pred_t_pk = None
            if pred_presses:
                best = min(pred_presses, key=lambda x: abs(seg_ts[x[1]] - t_pk))
                pred_t_pk = seg_ts[best[1]]
            rows.append({
                "finger": FINGER_NAMES[c], "finger_cn": FINGER_CN[c],
                "press_idx": i + 1,
                "fsr_onset_s": round(float(t_on), 2),
                "fsr_peak_s": round(float(t_pk), 2),
                "fsr_offset_s": round(float(t_off), 2),
                "pred_peak_s": round(float(pred_t_pk), 2) if pred_t_pk is not None else None,
                "peak_shift_s": round(float(pred_t_pk - t_pk), 2) if pred_t_pk is not None else None,
            })
    return rows


def make_overlay(ts, adc8_grid, pred, fsr_rel, out_png):
    t = ts
    fig, axes = plt.subplots(2, 1, figsize=(22, 11), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1]})
    # 阶段背景
    stages = [(0, REST_END, "静息", "#eef2f7"),
              (REST_END, SINGLE_END, "单指按压", "#fff4e6"),
              (SINGLE_END, GRIP_END, "握力", "#e8f6ef")]
    for ax in axes:
        for lo, hi, label, color in stages:
            ax.axvspan(lo, hi, color=color, alpha=0.55, zorder=0)
            ax.text((lo + hi) / 2, 0.02, label, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=12, color="#444",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.9))

    # 上：FSR 原始 ADC（thumb..pinky 顺序 = A4,A3,A2,A1,A0）
    ax = axes[0]
    ch_map = {0: "A4", 1: "A3", 2: "A2", 3: "A1", 4: "A0"}
    for c in range(5):
        ax.plot(t, adc8_grid[:, [4, 3, 2, 1, 0][c]], linewidth=0.7,
                color=f"C{c}", label=f"{FINGER_NAMES[c]} (ADC {ch_map[c]})", alpha=0.9)
    ax.set_ylabel("FSR 原始 ADC", fontsize=12)
    ax.set_title("上：FSR 真实压力（原始 ADC）  |  下：ForceBand 预测力（zero-shot，未微调）", fontsize=13)
    ax.legend(loc="upper right", ncol=5, fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.3)

    # 下：预测力
    ax = axes[1]
    for c in range(5):
        ax.plot(t, pred[:, c], linewidth=0.7, color=f"C{c}", label=FINGER_NAMES[c])
    ax.set_ylabel("Predicted force（sensor units）", fontsize=12)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.legend(loc="upper right", ncol=5, fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    ts, pred, fsr_rel, adc8_grid = load_all()
    N = len(ts)
    print(f"加载：N={N} 帧, 时长={ts[-1]:.1f}s")
    print(f"预测力范围=[{pred.min():.2f}, {pred.max():.2f}]")
    print(f"FSR(rel)范围=[{fsr_rel.min():.2f}, {fsr_rel.max():.2f}]")
    print(f"原始ADC范围=[{adc8_grid[:, :5].min():.1f}, {adc8_grid[:, :5].max():.1f}]")

    # ── 输出 CSV（同时间轴）──
    # prediction_force.csv
    hdr_p = "timestamp," + ",".join(FINGER_NAMES)
    np.savetxt(OUT / "prediction_force.csv",
               np.column_stack([ts, pred]), delimiter=",", header=hdr_p,
               comments="", fmt=["%.4f"] + ["%.4f"] * 5)
    # FSR_ADC.csv（原始 8 通道 ADC）
    hdr_f = "timestamp," + ",".join(f"a{i}" for i in range(8))
    np.savetxt(OUT / "FSR_ADC.csv",
               np.column_stack([ts, adc8_grid]), delimiter=",", header=hdr_f,
               comments="", fmt=["%.4f"] + ["%.1f"] * 8)
    print("已写出 prediction_force.csv / FSR_ADC.csv")

    # ── Pearson r ──
    corr, driven_r = pearson(pred, fsr_rel)
    print("\n=== Pearson r（预测力 vs FSR 相对响应）===")
    for c in range(5):
        r, p = corr[c]
        print(f"  {FINGER_NAMES[c]:<10} r={r:+.3f}  (p={p:.2e})")
    print(f"  driven-finger(拇/食/中) 均值 r = {driven_r:+.3f}")

    # ── RMSE（z-score）──
    rmse, driven_rmse = zscore_rmse(pred, fsr_rel)
    print("\n=== RMSE（z-score 归一化，无量纲；不相关≈1.414）===")
    for c in range(5):
        print(f"  {FINGER_NAMES[c]:<10} RMSE_z={rmse[c]:.3f}")
    print(f"  driven-finger 均值 RMSE_z = {driven_rmse:.3f}")

    # ── lag ──
    lag = cross_corr_lag(fsr_rel, pred)
    print("\n=== 互相关 lag（正=预测滞后 FSR）===")
    for c in range(5):
        l, r = lag[c]
        print(f"  {FINGER_NAMES[c]:<10} lag={l:+.2f}s  (该处 r={r:+.3f})")

    # ── 峰值检测（单指段）──
    presses = peak_analysis(ts, pred, fsr_rel)
    print("\n=== 单指段按压检测（FSR 峰 vs 预测峰）===")
    print(f"{'手指':<6}{'#':>2}  {'FSR onset':>10} {'FSR peak':>9} {'FSR off':>9} {'pred peak':>10} {'shift':>7}")
    for r_ in presses:
        pp = r_["pred_peak_s"] if r_["pred_peak_s"] is not None else float("nan")
        sh = r_["peak_shift_s"] if r_["peak_shift_s"] is not None else float("nan")
        print(f"{r_['finger_cn']:<6}{r_['press_idx']:>2}  {r_['fsr_onset_s']:>10.2f} "
              f"{r_['fsr_peak_s']:>9.2f} {r_['fsr_offset_s']:>9.2f} {pp:>10.2f} {sh:>7.2f}")

    # ── overlay 图 ──
    make_overlay(ts, adc8_grid, pred, fsr_rel, OUT / "overlay_fsr_vs_pred.png")
    print("\n已生成 overlay_fsr_vs_pred.png")

    # ── summary.json ──
    summary = {
        "n_frames": int(N),
        "duration_s": float(ts[-1]),
        "finger_names": FINGER_NAMES,
        "pearson_r": {FINGER_NAMES[c]: dict(r=float(corr[c][0]), p=float(corr[c][1])) for c in range(5)},
        "pearson_r_driven_mean": driven_r,
        "rmse_zscore": {FINGER_NAMES[c]: rmse[c] for c in range(5)},
        "rmse_zscore_driven_mean": driven_rmse,
        "lag_s": {FINGER_NAMES[c]: dict(lag=lag[c][0], r=lag[c][1]) for c in range(5)},
        "presses": presses,
    }
    with open(OUT / "transfer_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("已写出 transfer_summary.json")


if __name__ == "__main__":
    main()
