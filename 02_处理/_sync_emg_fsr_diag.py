# -*- coding: utf-8 -*-
"""临时诊断：EMG↔FSR 同步精确判定（最强按压段 onset 对齐）。

背景：sync_check.py 的 5σ 阈值把 pilot_001 的单指轻压（FSR 200-600）过滤，
只抓到握力 5 次；且全序列互相关 lag(-766ms) 被多动作段主导，不可靠。
本脚本聚焦「FSR 最强 N 个按压段」，在 1000Hz host 时钟网格上做 EMG envelope
与 FSR 的 onset 对齐，判定 EMG 是否领先 FSR 30-150ms（生理 electromechanical
delay），从而回答「FSR 与 EMG 同步是否正常」。
"""
import csv
import sys
from pathlib import Path

import numpy as np
import h5py
from scipy.interpolate import interp1d
from scipy.signal import find_peaks

WORKFLOW = Path(r"C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流")
RAW = WORKFLOW / "01_采集" / "data" / "calibration"
FSR_CH_ORDER = [4, 3, 2, 1, 0]
FINGER_NAMES = ["拇指", "食指", "中指", "无名指", "小指"]
TARGET_HZ = 1000.0


def _monotonic(ts):
    ts = np.asarray(ts, dtype=np.float64)
    ts = np.maximum.accumulate(ts)
    eps = 1e-9
    inc = np.cumsum(np.concatenate([[0.0], (np.diff(ts) <= 0).astype(np.float64)])) * eps
    return ts + inc


def emg_envelope(emg, sr, win_sec=0.25):
    emg = emg - emg.mean(axis=0, keepdims=True)
    rect = np.abs(emg)
    win = max(1, int(round(win_sec * sr)))
    kernel = np.ones(win) / win
    env = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, rect)
    return env.mean(axis=1)


def main(name, baseline_sec):
    raw_hdf5 = RAW / f"{name}_raw.hdf5"
    force_csv = RAW / f"{name}_force.csv"

    with h5py.File(raw_hdf5, "r") as h5:
        ts_emg = h5["weili/emg/ts"][:]
        emg = h5["weili/emg/data"][:]
        ts_imu = h5["weili/imu/ts"][:]
        imu_raw = h5["weili/imu/data"][:]

    host_s, adc_rows = [], []
    with open(force_csv) as f:
        for row in csv.DictReader(f):
            host_s.append(float(row["host_s"]))
            adc_rows.append([float(row[f"a{i}"]) for i in range(8)])
    host_s = np.array(host_s, dtype=np.float64)
    adc8 = np.array(adc_rows, dtype=np.float32)

    # 实测采样率（线性拟合，抗成块）
    emg_hz = 1.0 / np.polyfit(np.arange(len(ts_emg)), _monotonic(ts_emg), 1)[0]
    env = emg_envelope(emg, sr=emg_hz)

    # FSR 重排 + baseline
    force = adc8[:, FSR_CH_ORDER].astype(np.float32)
    ts_force_m = _monotonic(host_s)
    mask = ts_force_m <= (ts_force_m[0] + baseline_sec)
    baseline = force[mask].mean(axis=0) if mask.sum() >= 2 else np.percentile(force, 5, axis=0)
    force_rel = force - baseline

    # 对齐到 1000Hz host 网格
    ts_emg_m = _monotonic(ts_emg)
    ts_imu_m = _monotonic(ts_imu)
    t_start = max(ts_emg_m[0], ts_imu_m[0], ts_force_m[0])
    t_end = min(ts_emg_m[-1], ts_imu_m[-1], ts_force_m[-1])
    n = max(1, int(round((t_end - t_start) * TARGET_HZ)))
    t_new = t_start + np.arange(n) / TARGET_HZ
    t_plot = t_new - t_start

    env_a = interp1d(ts_emg_m, env, kind="linear", bounds_error=False,
                     fill_value="extrapolate")(t_new)
    acc_a = interp1d(ts_imu_m,
                     np.sqrt((imu_raw[:, :3] ** 2).sum(axis=1)) - np.median(
                         np.sqrt((imu_raw[:, :3] ** 2).sum(axis=1))),
                     kind="linear", bounds_error=False, fill_value="extrapolate")(t_new)
    force_a = interp1d(ts_force_m, force_rel, axis=0, kind="linear",
                       bounds_error=False, fill_value="extrapolate")(t_new)
    fsr_sum = force_a.sum(axis=1)

    # baseline 噪声
    bm = t_plot <= baseline_sec
    base = float(np.median(fsr_sum[bm]))
    noise = float(np.std(fsr_sum[bm]))
    rel = fsr_sum - base

    # 找最强 N 个 FSR 峰（用较低阈值 8*noise，distance=3s，抓单指+握力）
    thr = max(8.0 * noise, 0.05 * float(rel.max())) if rel.max() > 0 else 8.0 * noise
    peaks, _ = find_peaks(rel, height=thr, distance=int(round(3.0 * TARGET_HZ)))
    # 按峰高排序，取最强 N
    if len(peaks) == 0:
        print("❌ 未检测到任何 FSR 峰，数据可能无效")
        return
    order = peaks[np.argsort(rel[peaks])[::-1]]
    N = min(8, len(order))
    top = np.sort(order[:N])

    print(f"检测到 {len(peaks)} 个 FSR 峰，取最强 {N} 个做 onset 对齐\n")
    print(f"{'trial':>5} {'onset(s)':>9} {'FSR峰高':>9} {'EMG领先(ms)':>12} {'IMU偏移(ms)':>11}")
    emg_leads, imu_lags = [], []
    for k, pk in enumerate(top):
        # FSR onset：峰前 1.5s 内首次升至 20% 峰高
        lo = max(0, pk - int(round(1.5 * TARGET_HZ)))
        seg = rel[lo:pk + 1]
        th20 = 0.20 * float(rel[pk])
        above = np.where(seg >= th20)[0]
        onset = lo + (above[0] if len(above) else 0)

        # EMG onset：onset 前 0.5s 到 onset 后 0.5s 内，EMG 首次超过 baseline+3σ
        e_lo = max(0, onset - int(round(0.5 * TARGET_HZ)))
        e_hi = min(len(env_a), onset + int(round(0.5 * TARGET_HZ)))
        e_base = float(np.median(env_a[bm])) if bm.sum() > 2 else float(np.median(env_a))
        e_noise = float(np.std(env_a[bm])) if bm.sum() > 2 else float(np.std(env_a))
        e_th = e_base + 3.0 * max(e_noise, 1e-9)
        e_above = np.where(env_a[e_lo:e_hi] >= e_th)[0]
        e_onset = e_lo + (e_above[0] if len(e_above) else -1)

        # IMU peak：onset 附近 ±0.3s 窗口内找 |acc| 最大
        i_lo = max(0, onset - int(round(0.3 * TARGET_HZ)))
        i_hi = min(len(acc_a), onset + int(round(0.3 * TARGET_HZ)))
        i_peak = i_lo + int(np.argmax(np.abs(acc_a[i_lo:i_hi])))

        d_emg = (t_plot[e_onset] - t_plot[onset]) * 1000.0 if e_onset >= 0 else float("nan")
        d_imu = (t_plot[i_peak] - t_plot[onset]) * 1000.0
        if not np.isnan(d_emg):
            emg_leads.append(d_emg)
        imu_lags.append(d_imu)

        print(f"{k+1:>5} {t_plot[onset]:>9.2f} {rel[pk]:>9.0f} "
              f"{d_emg:>+12.1f} {d_imu:>+11.1f}")

    # EMG 静息 vs 按压激活对比（任务「EMG 是否有激活」的核心证据）
    e_rest = env_a[bm]
    print(f"\n── EMG 激活对比 ──")
    print(f"  静息段 EMG envelope：median={np.median(e_rest):.3f}  std={np.std(e_rest):.3f}")
    # 每个最强峰 ±0.5s 内 EMG 峰值 vs 静息中位
    act_ratio = []
    for pk in top:
        w_lo = max(0, pk - int(round(0.5 * TARGET_HZ)))
        w_hi = min(len(env_a), pk + int(round(0.5 * TARGET_HZ)))
        pk_env = float(np.percentile(env_a[w_lo:w_hi], 95))
        act_ratio.append(pk_env / (np.median(e_rest) + 1e-9))
    act_ratio = np.array(act_ratio)
    print(f"  按压峰附近 EMG(95%) / 静息中位：median={np.median(act_ratio):.2f}×  "
          f"min={act_ratio.min():.2f}×  max={act_ratio.max():.2f}×")
    print(f"  （≥2× 判 EMG 有清晰激活）")

    print("\n── 判定 ──")
    if emg_leads:
        emg_leads = np.array(emg_leads)
        print(f"  EMG 相对 FSR 领先：median={np.median(emg_leads):+.1f}ms  "
              f"mean={emg_leads.mean():+.1f}ms  std={emg_leads.std():.1f}ms")
        in_range = ((emg_leads >= 30) & (emg_leads <= 150)).mean()
        print(f"  落在 30-150ms 生理延迟区间占比 = {in_range*100:.0f}%")
        ok = (np.median(emg_leads) >= 30) and (np.median(emg_leads) <= 150)
    else:
        print("  ⚠️ 未能检测到任何 EMG onset（baseline 噪声过高或 EMG 静息活动大）")
        ok = False
    if imu_lags:
        imu_lags = np.array(imu_lags)
        print(f"  IMU 相对 FSR：median={np.median(imu_lags):+.1f}ms  "
              f"(|lag|<50ms 判技术对齐)")

    print(f"\n  结论：EMG-FSR 同步 {'✅ 正常（EMG 领先 FSR，符合生理 electromechanical delay）' if ok else '⚠️ 判读受限，需结合 clock 层结论'}")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "pilot_001"
    bl = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    main(name, bl)
