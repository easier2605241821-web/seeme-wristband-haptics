#!/usr/bin/env python3
"""同步验证：分两层（文档 P0/P3）

读取 collect_sync.py 产出的 {name}_raw.hdf5 + {name}_force.csv，分两层验证：

  第①层  timestamp/clock 质量（硬指标）：
         - 依据 host 时间戳**自动实测**三流采样率（不假设固定 Hz）：
           measured EMG Hz / IMU Hz / FSR Hz
         - 采样间隔 / jitter / gap / 相邻重复时间戳
         - FSR device→host 时钟映射：斜率 ppm（晶振差）/ startup offset / 残差 std

  第②层  signal sync check（辅助判断，不作时钟校正）：
         - 同时绘制 FSR、IMU acceleration magnitude、EMG envelope 三张同轴图
         - 逐 trial 检测「FSR onset / IMU accel peak / EMG envelope onset」，
           逐次算延迟，取中位数验收（不再用整段互相关判同步）
         - IMU-FSR：机械-机械，来自同一突然握拳事件，应≈0ms（验收 |lag|<50ms）
         - EMG-FSR：含 electromechanical delay（生理肌电领先力 30-150ms），
           验收 EMG 领先 30-150ms；**不作为 clock error，不平移标签**

测试动作协议（v4，10 次循环，每次≈13s，采 ~135s）：
  静止5s → 突然最大握拳/按压FSR 1s → 保持最大力2s → 完全释放5s
  每次只产生一个明显 FSR onset；连续揉压数据不能判同步（脚本自动 gate）。

用法：
  # 先采集（v4 协议：静止5s→突然握拳1s→保持2s→释放5s，10 次 ≈135s，建议开 --beat）
  python ../01_采集/collect_sync.py --name sync_test_v4 --duration 135 --beat
  # 再分析（默认读 01_采集/data/calibration/sync_test_v4_*）
  python sync_check.py --name sync_test_v4 --baseline-sec 5
  # 指定目录
  python sync_check.py --name sync_test_v4 --raw-dir <目录> --out-dir <目录>

输出：
  {name}_sanity.png  FSR / IMU accel magnitude / EMG envelope 三同轴图（第②层）
  {name}_drift.png   device-host 时钟映射 + 残差（第①层 clock drift 诊断）

依赖：numpy scipy h5py matplotlib
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体（Windows）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

from scipy.interpolate import interp1d
from scipy.signal import correlate, find_peaks

FSR_CH_ORDER = [4, 3, 2, 1, 0]  # A0=小指..A4=拇指 → (thumb,index,middle,ring,pinky)
FINGER_NAMES = ["拇指", "食指", "中指", "无名指", "小指"]
TARGET_HZ = 1000          # 对齐/互相关的统一网格（ForceBand 目标采样率，非硬件参数）

SCRIPT_DIR = Path(__file__).resolve().parent
WORKFLOW_ROOT = SCRIPT_DIR.parent
DEFAULT_RAW_DIR = WORKFLOW_ROOT / "01_采集" / "data" / "calibration"
DEFAULT_OUT_DIR = SCRIPT_DIR / "data" / "sync_check"


# ═══════════════════════════════════════════════════════════════════
# 工具
# ═══════════════════════════════════════════════════════════════════

def _monotonic(ts: np.ndarray) -> np.ndarray:
    ts = np.asarray(ts, dtype=np.float64)
    ts = np.maximum.accumulate(ts)
    eps = 1e-9
    inc = np.cumsum(np.concatenate([[0.0], (np.diff(ts) <= 0).astype(np.float64)])) * eps
    return ts + inc


def estimate_rate(ts: np.ndarray) -> float:
    """实测采样率（Hz）= 线性拟合斜率倒数。

    用 np.polyfit(k, ts, 1) 的斜率（= 平均每帧时间跨度）。对「串口成块到达
    造成大量相邻时间戳近似相等」稳健：median 间隔会因成块塌缩到 ≈0（严重
    高估采样率），而线性拟合反映「N 帧跨越的总时长」，等价于首末帧计率的
    最小二乘稳健版，正确反映真实采样率。
    """
    ts = np.asarray(ts, dtype=np.float64)
    if len(ts) < 2:
        return float("nan")
    k = np.arange(len(ts), dtype=np.float64)
    slope = np.polyfit(k, ts, 1)[0]  # 平均接收周期（秒/帧）
    return 1.0 / slope if slope > 0 else float("nan")


def _interval_report(ts: np.ndarray, label: str):
    """打印采样间隔统计（不假设固定 Hz）。ts 单位秒。"""
    print(f"  【{label}】")
    if len(ts) < 2:
        print(f"    样本不足（n={len(ts)}）")
        return
    dt = np.diff(_monotonic(ts))
    dt_pos = dt[dt > 0]
    n_dup = len(dt) - len(dt_pos)
    mean = dt_pos.mean() * 1000
    med = np.median(dt_pos) * 1000
    std = dt_pos.std() * 1000
    rate_fit = estimate_rate(ts)   # 线性拟合实测采样率（抗成块）
    n_gap = int(np.sum(dt_pos > 2.2 * med)) if med > 0 else 0
    print(f"    帧数={len(ts)}  实测采样率={rate_fit:.1f}Hz (线性拟合)")
    print(f"    间隔 mean={mean:.2f}ms  median={med:.2f}ms  std={std:.2f}ms")
    print(f"    相邻重复时间戳={n_dup}  疑似丢帧/成块(>2.2×中位)={n_gap}")
    if med < 0.5 * mean:
        print(f"    ⚠️ median 间隔({med:.2f}ms)远小于 mean({mean:.2f}ms)，成块到达显著；"
              f"实测采样率以线性拟合为准")


def emg_envelope(emg: np.ndarray, sr: float, win_sec: float = 0.25) -> np.ndarray:
    """EMG 8 通道 → 单条活动度包络。|x| 后滑动平均，8 通道平均。sr 为实测采样率。"""
    emg = emg - emg.mean(axis=0, keepdims=True)   # 减直流
    rect = np.abs(emg)
    win = max(1, int(round(win_sec * sr)))
    kernel = np.ones(win) / win
    env = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, rect)
    return env.mean(axis=1)


def _xcorr_lag_sec(a: np.ndarray, b: np.ndarray, fs: float) -> tuple[float, float]:
    """互相关峰值延迟：a 相对 b 的延迟（秒），正 = a 领先 b。

    返回 (lag_sec, r)。r 为归一化互相关峰值（0~1）。
    仅用于报告信号之间的时间关系，**不用于校正时钟、不用于平移标签**。
    """
    a = np.asarray(a, dtype=np.float64) - np.asarray(a).mean()
    b = np.asarray(b, dtype=np.float64) - np.asarray(b).mean()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan"), 0.0
    c = correlate(b, a, mode="full")      # 使正 lag = a 领先 b
    lags = np.arange(-(len(a) - 1), len(b))
    pk = int(np.argmax(c))
    norm = np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-12
    r = float(c.max() / norm)
    return float(lags[pk]) / fs, r


def _accel_magnitude_dyn(imu_raw: np.ndarray) -> np.ndarray:
    """IMU 加速度模长，去静态分量（中位数=重力）→ 动态运动信号。"""
    acc = imu_raw[:, :3]                    # [ax, ay, az] m/s²
    mag = np.sqrt((acc ** 2).sum(axis=1))
    return mag - np.median(mag)


def _find_fsr_peaks(fsr_sum: np.ndarray, t_plot: np.ndarray,
                    baseline_sec: float, T: float,
                    min_gap_sec: float = 5.0) -> tuple[np.ndarray, float, float]:
    """找每次按压的峰值索引（find_peaks），返回 (peaks_idx, base, noise)。

    协议「静止5s→突然握拳1s→保持2s→释放5s」×10：峰值须高于 baseline
    +5×噪声 且 ≥ 全局峰高 20%；distance=min_gap_sec 保证只检出「明显、孤立」的
    按压峰（连续揉压的密集多峰会被 distance 过滤，后续 release gate 再剔除）。
    只作用于第②层信号分析，不涉及任何 Hz/时间轴/采样率假设。
    """
    m = t_plot <= baseline_sec
    if m.sum() < 2:
        m = t_plot <= t_plot[-1] * 0.3
    if m.sum() < 2:
        m = np.ones_like(fsr_sum, dtype=bool)
    base = float(np.median(fsr_sum[m]))
    noise = float(np.std(fsr_sum[m]))
    rel = fsr_sum - base
    thr = max(5.0 * noise, 0.20 * float(rel.max())) if float(rel.max()) > 0 else 5.0 * noise
    peaks, _ = find_peaks(rel, height=thr, distance=int(round(min_gap_sec * T)))
    return peaks.astype(np.int64), base, noise


def _onset_from_peak(fsr_sum: np.ndarray, base: float, peak_idx: int,
                     T: float, frac: float = 0.2, max_back_sec: float = 2.0) -> int:
    """从峰值向前回溯，找「突然握拳」的 onset（上升沿）。

    onset = fsr 首次升至 base + frac*(peak-base) 处（在 peak 前 max_back_sec 内）。
    阈值取峰高 20%，远高于静息噪声，抗单点毛刺。
    """
    pk_val = float(fsr_sum[peak_idx]) - base
    if pk_val <= 0:
        return int(peak_idx)
    th = base + frac * pk_val
    lo = max(0, int(peak_idx) - int(round(max_back_sec * T)))
    seg = fsr_sum[lo:int(peak_idx) + 1]
    above = seg > th
    return lo + int(np.argmax(above)) if above.any() else int(peak_idx)


def _imu_peak_idx(acc: np.ndarray, onset_idx: int, T: float,
                  pre_sec: float = 0.3, post_sec: float = 1.0) -> int:
    """IMU 加速度模长在 onset 附近窗口内的峰值索引（突然握拳的运动加速度峰）。"""
    lo = max(0, int(onset_idx) - int(round(pre_sec * T)))
    hi = min(len(acc), int(onset_idx) + int(round(post_sec * T)))
    if hi <= lo:
        return int(onset_idx)
    return lo + int(np.argmax(acc[lo:hi]))


def _emg_onset_idx(env: np.ndarray, onset_idx: int, T: float,
                   baseline_sec: float, pre_sec: float = 0.5,
                   post_sec: float = 0.2) -> int:
    """EMG envelope onset：FSR onset 前窗口内首次越过 baseline+3σ 的位置。

    EMG 领先 FSR（electromechanical delay 30-150ms），窗口取 [onset-0.5s, onset+0.2s]；
    baseline 取自该 trial 前 3s 静息段（median+std），抗慢漂。无越过则返回 -1。
    """
    b_hi = max(1, int(onset_idx) - int(round(0.5 * T)))
    b_lo = max(0, int(onset_idx) - int(round(3.0 * T)))
    if b_hi - b_lo < int(round(0.3 * T)):
        b_lo = 0
        b_hi = min(len(env), int(round(baseline_sec * T)))
    base = float(np.median(env[b_lo:b_hi]))
    noise = float(np.std(env[b_lo:b_hi]))
    th = base + 3.0 * max(noise, 1e-9)
    lo = max(0, int(onset_idx) - int(round(pre_sec * T)))
    hi = min(len(env), int(onset_idx) + int(round(post_sec * T)))
    seg = env[lo:hi]
    above = seg > th
    if not above.any():
        return -1
    return lo + int(np.argmax(above))


# ═══════════════════════════════════════════════════════════════════
# 主分析
# ═══════════════════════════════════════════════════════════════════

def analyze(raw_hdf5: Path, force_csv: Path, out_dir: Path, baseline_sec: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = raw_hdf5.name[:-len("_raw.hdf5")]

    print(f"\n{'='*62}")
    print(f"  同步验证（两层）：{base}")
    print(f"{'='*62}")

    # ── 读腕带（新 schema：weili/emg/ts + weili/imu/ts；兼容旧 timeseries schema）──
    import h5py
    with h5py.File(raw_hdf5, "r") as h5:
        if "weili/emg" in h5:
            ts_emg = h5["weili/emg/ts"][:]          # host 接收时间（唯一时间轴）
            emg = h5["weili/emg/data"][:]
            ts_imu = h5["weili/imu/ts"][:]
            imu_raw = h5["weili/imu/data"][:]
        elif "weili/timeseries" in h5:
            # 旧 schema 回退（旧版重建时间轴，已废弃，IMU 时间轴有误，建议重采）
            ts_emg = h5["weili/timeseries/emg_host_rx_s"][:]
            emg = h5["weili/timeseries/emg"][:]
            ts_imu = h5["weili/timeseries/imu_host_rx_s"][:]
            imu_raw = h5["weili/timeseries/imu_raw"][:]
        else:
            raise KeyError("腕带数据 schema 无法识别，请用新版 collect_sync.py 重新采集")

    # ── 读 FSR ──
    dev_ms = []
    host_s = []
    adc_rows = []
    with open(force_csv) as f:
        for row in csv.DictReader(f):
            dev_ms.append(int(row["device_ms"]))
            host_s.append(float(row["host_s"]))
            adc_rows.append([float(row[f"a{i}"]) for i in range(8)])
    dev_ms = np.array(dev_ms, dtype=np.int64)
    host_s = np.array(host_s, dtype=np.float64)
    adc8 = np.array(adc_rows, dtype=np.float32)

    print(f"\n  数据量: EMG={len(ts_emg)}  IMU={len(ts_imu)}  FSR={len(host_s)}")

    # ════════════ 第①层：timestamp / clock 质量 ════════════
    print(f"\n  ── 第①层：timestamp / clock 质量 ──")

    # 实测采样率（由 host 时间戳自动估计，median 间隔倒数，不假设固定 Hz）
    emg_hz = estimate_rate(ts_emg)
    imu_hz = estimate_rate(ts_imu)
    force_hz = estimate_rate(host_s)
    print(f"\n  ★ 实测采样率（由 host 时间戳自动估计）:")
    print(f"      measured EMG Hz = {emg_hz:.2f}")
    print(f"      measured IMU Hz = {imu_hz:.2f}")
    print(f"      measured FSR Hz = {force_hz:.2f}")

    # 腕带：host 接收时间口径（gap/buffering/jitter）
    _interval_report(ts_emg, "腕带 EMG host 时间戳")
    _interval_report(ts_imu, "腕带 IMU host 时间戳")

    # FSR
    dev_s = dev_ms / 1000.0
    _interval_report(dev_s, "FSR device 时间戳")
    _interval_report(host_s, "FSR host 时间戳")

    # device-host 时钟映射
    print(f"\n  ── FSR device-host 时钟映射 ──")
    a, b = np.polyfit(dev_s, host_s, 1)
    resid_ms = (host_s - (a * dev_s + b)) * 1000
    print(f"    host = {a:.9f}·device + {b*1000:.1f} ms")
    print(f"    斜率偏离 1.0 = {abs(a-1.0)*1e6:.1f} ppm（≈AVR 晶振 vs PC 时钟偏差）")
    print(f"    startup offset b = {b*1000:.1f} ms（固件上电→host 采到第一帧）")
    print(f"    拟合残差 std = {resid_ms.std():.2f} ms（串口 buffering 抖动量级）")
    print(f"    拟合残差峰峰值 = {resid_ms.max()-resid_ms.min():.1f} ms")
    if len(dev_s) >= 5:
        a2, b2 = np.polyfit(dev_s, resid_ms, 1)
        print(f"    残差线性趋势斜率 = {a2*1e6:.2f} ms/s（>0.1 说明存在二阶漂移）")

    # ════════════ 第②层：signal sanity check ════════════
    print(f"\n  ── 第②层：signal sanity check ──")

    env = emg_envelope(emg, sr=emg_hz)
    acc_dyn = _accel_magnitude_dyn(imu_raw)

    # FSR 重排 + baseline（沿用文档第八节 baseline correction）
    force = adc8[:, FSR_CH_ORDER].astype(np.float32)
    ts_force_m = _monotonic(host_s)
    mask = ts_force_m <= (ts_force_m[0] + baseline_sec)
    if mask.sum() >= 2:
        baseline = force[mask].mean(axis=0)
    else:
        baseline = np.percentile(force, 5, axis=0)
    force_rel = force - baseline

    # 三流对齐到统一 1000Hz 网格（各自用 host 时间戳，同一 host 时钟基准）
    ts_emg_m = _monotonic(ts_emg)
    ts_imu_m = _monotonic(ts_imu)
    t_start = max(ts_emg_m[0], ts_imu_m[0], ts_force_m[0])
    t_end = min(ts_emg_m[-1], ts_imu_m[-1], ts_force_m[-1])
    duration = t_end - t_start
    if duration <= 0:
        print(f"\n  ❌ 三流时间戳无交集，无法对齐！")
        return
    n = max(1, int(round(duration * TARGET_HZ)))
    t_new = t_start + np.arange(n) / TARGET_HZ
    t_plot = t_new - t_start

    env_a = interp1d(ts_emg_m, env, kind="linear", bounds_error=False,
                     fill_value="extrapolate")(t_new)
    acc_a = interp1d(ts_imu_m, acc_dyn, kind="linear", bounds_error=False,
                     fill_value="extrapolate")(t_new)
    force_a = interp1d(ts_force_m, force_rel, axis=0, kind="linear",
                       bounds_error=False, fill_value="extrapolate")(t_new)
    fsr_sum = force_a.sum(axis=1)

    # FSR 静息占比（动作规范性辅助指标：协议要求静息段≈50%，<25% 提示几乎全程按压）
    base_mask = t_plot <= baseline_sec
    if base_mask.sum() >= 2:
        rest_noise = float(np.std(fsr_sum[base_mask]))
        rest_th = float(np.median(fsr_sum[base_mask]) + 3.0 * max(rest_noise, 1e-6))
        rest_ratio = float((fsr_sum <= rest_th).mean())
        print(f"    FSR 静息占比 = {rest_ratio*100:.1f}%"
              f"（<25% 提示动作不规范：几乎全程按压，缺清晰静息段）")

    # 互相关（仅报告，不作时钟校正、不设门槛、不平移标签）
    lag_imu, r_imu = _xcorr_lag_sec(acc_a, fsr_sum, TARGET_HZ)   # 正 = IMU 领先 FSR
    lag_emg, r_emg = _xcorr_lag_sec(env_a, fsr_sum, TARGET_HZ)   # 正 = EMG 领先 FSR

    print(f"    IMU accel - FSR onset 互相关延迟 = {lag_imu*1000:+.1f} ms  (r={r_imu:.2f})")
    print(f"      → 机械-机械，来自同一快速机械事件，应≈0，用于辅助判断技术对齐")
    print(f"    EMG envelope - FSR 互相关延迟 = {lag_emg*1000:+.1f} ms  (r={r_emg:.2f})")
    print(f"      → 含 electromechanical delay（生理预期 EMG 领先力 30-100ms）；")
    print(f"        仅报告，不作为 clock synchronization error，不据此平移标签")
    if not np.isfinite(lag_imu) or r_imu < 0.3:
        print(f"      ⚠️ IMU-FSR 相关性低(r<0.3)，可能该段机械事件动态不足，延迟读数仅供参考")
    if not np.isfinite(lag_emg) or r_emg < 0.3:
        print(f"      ⚠️ EMG-FSR 相关性低(r<0.3)，可能静息过多/动作不明显，延迟读数仅供参考")

    # ════════════ 第②层 增强：逐 trial 同步（v4 协议：静止5s→突然握拳1s→保持2s→释放5s ×10）════════════
    print(f"\n  ── 逐 trial 同步（FSR onset / IMU accel peak / EMG onset）──")
    peaks, fbase, fnoise = _find_fsr_peaks(fsr_sum, t_plot, baseline_sec, TARGET_HZ)
    n_peaks = peaks.size
    print(f"    检测到 {n_peaks} 次按压峰值（期望≈10 次）")

    onset_list = []
    imu_peak_list = []
    emg_onset_list = []
    d_imu_list = []
    d_emg_list = []
    imu_med = emg_med = None

    if n_peaks < 3:
        print(f"    ❌ 峰值太少，无法逐 trial 判同步。请确认动作协议（静止→突然握拳→保持→释放）是否执行。")
    else:
        print(f"    {'trial':>5} {'FSR onset(s)':>12} {'IMU-FSR(ms)':>12} "
              f"{'EMG-FSR(ms)':>12} {'静息%':>7} {'释放':>6}")
        for k, pk in enumerate(peaks):
            onset = _onset_from_peak(fsr_sum, fbase, pk, TARGET_HZ)
            onset_list.append(onset)

            # release gate：onset 前「释放+静止」段的静息时长占比。
            # 协议「释放5s+静止5s」→ onset 前 3.5s 应近乎全静息（≥70%）；
            # 连续揉捏时该占比很低，据此剔除。不再用 pre_min 单点判断，
            # 因 peak_val 过大时 0.25*peak 会主导阈值、且快节奏揉捏的短暂
            # 谷底会骗过单点 min 检查（v3 数据实证 17/17 全被误判为「有静息」）。
            pre_lo = max(0, onset - int(round(4.0 * TARGET_HZ)))
            pre_hi = max(0, onset - int(round(0.5 * TARGET_HZ)))
            rest_th = fbase + 3.0 * fnoise
            if pre_hi - pre_lo >= int(round(0.5 * TARGET_HZ)):
                rest_ratio = float((fsr_sum[pre_lo:pre_hi] <= rest_th).mean())
                release_ok = rest_ratio >= 0.70
            else:
                rest_ratio = 0.0
                release_ok = False

            i_peak = _imu_peak_idx(acc_a, onset, TARGET_HZ)
            imu_peak_list.append(i_peak)
            e_onset = _emg_onset_idx(env_a, onset, TARGET_HZ, baseline_sec)
            emg_onset_list.append(e_onset)

            d_imu = (t_plot[i_peak] - t_plot[onset]) * 1000.0
            d_emg = ((t_plot[e_onset] - t_plot[onset]) * 1000.0) if e_onset >= 0 else float("nan")

            mark = "✓" if release_ok else "✗"
            print(f"    {k+1:>5} {t_plot[onset]:>12.2f} {d_imu:>+12.1f} "
                  f"{d_emg:>+12.1f} {rest_ratio*100:>7.0f} {mark:>6}")
            if release_ok and np.isfinite(d_imu):
                d_imu_list.append(d_imu)
            if release_ok and np.isfinite(d_emg):
                d_emg_list.append(d_emg)

        if len(d_imu_list) < 3 or len(d_emg_list) < 3:
            print(f"\n    ❌ 有效（有静息间隔）trial 不足（{len(d_imu_list)}/{n_peaks}），"
                  f"无法判同步。请严格按协议重采，避免连续揉压。")
        else:
            imu_med = float(np.median(d_imu_list))
            emg_med = float(np.median(d_emg_list))
            emg_lead = -emg_med  # 正值 = EMG 领先
            print(f"\n    有效 trial = {len(d_imu_list)}/{n_peaks}（已剔除无静息间隔的揉压 trial）")
            print(f"    ★ 中位延迟：IMU-FSR = {imu_med:+.1f} ms；"
                  f"EMG-FSR = {emg_med:+.1f} ms（EMG 领先 {-emg_med:+.1f} ms）")

            imu_ok = abs(imu_med) < 50.0
            emg_ok = 30.0 <= emg_lead <= 150.0
            print(f"\n    ── 验收判断（v4 协议）──")
            print(f"    IMU-FSR：中位 |lag| = {abs(imu_med):.1f} ms  → "
                  f"{'[通过] <50ms' if imu_ok else '[未通过] 应 <50ms'}")
            print(f"    EMG-FSR：EMG 领先 {emg_lead:+.1f} ms  → "
                  f"{'[通过] 30~150ms' if emg_ok else '[未通过] 应领先 30~150ms'}")
            if imu_ok and emg_ok:
                print(f"    ⇒ 跨模态同步验证通过，可进入正式 ForceBand 迁移数据采集")
            else:
                print(f"    ⇒ 存在未通过项，请检查电极贴附/腕带松紧/动作是否一致后重采")

    # ════════════ 画图：三同轴 sanity 图 ════════════
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

    ax = axes[0]
    for i in range(5):
        ax.plot(t_plot, force_a[:, i], lw=1.0, label=f"{FINGER_NAMES[i]} (A{4-i})")
    ax.axvline(baseline_sec, color="gray", ls="--", lw=0.8, label=f"baseline 段(前{baseline_sec}s)")
    for oi in onset_list:
        ax.axvline(t_plot[oi], color="red", lw=0.7, alpha=0.6)
    ax.set_title("FSR 5 指（baseline 后，Relative FSR Response / ADC）")
    ax.set_ylabel("ADC rel")
    ax.legend(ncol=6, fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(t_plot, acc_a, color="tab:green", lw=0.9, label="IMU 加速度模长（去重力）")
    if imu_peak_list:
        ax.plot([t_plot[i] for i in imu_peak_list], [acc_a[i] for i in imu_peak_list],
                "o", color="red", ms=4, label="IMU peak")
    ax.set_title("IMU acceleration magnitude（动态分量，m/s²）")
    ax.set_ylabel("m/s²")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(t_plot, env_a, color="tab:blue", lw=1.0, label="EMG envelope（8ch 平均）")
    emg_valid = [i for i in emg_onset_list if i >= 0]
    if emg_valid:
        ax.plot([t_plot[i] for i in emg_valid], [env_a[i] for i in emg_valid],
                "o", color="red", ms=4, label="EMG onset")
    ax.set_title("EMG envelope（μV）")
    ax.set_ylabel("μV")
    ax.set_xlabel("时间 (s)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    if imu_med is not None and emg_med is not None:
        sync_summary = (f"逐trial中位: IMU-FSR {imu_med:+.1f}ms | "
                        f"EMG领先 {-emg_med:+.1f}ms")
    else:
        sync_summary = (f"IMU-FSR(全局) {lag_imu*1000:+.1f}ms | "
                        f"EMG-FSR(全局) {lag_emg*1000:+.1f}ms")
    fig.suptitle(
        f"{base} — signal sync（同一 host 时间轴）\n"
        f"实测 {emg_hz:.1f}Hz / {imu_hz:.1f}Hz / {force_hz:.1f}Hz  |  {sync_summary}",
        fontsize=11,
    )
    fig.tight_layout()
    png_sanity = out_dir / f"{base}_sanity.png"
    fig.savefig(png_sanity, dpi=130)
    plt.close(fig)
    print(f"\n  📊 三同轴 sanity 图 → {png_sanity}")

    # drift 图（第①层）
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax = axes[0]
    ax.scatter(dev_s, host_s, s=3, alpha=0.4, label="实测 (device, host)")
    ax.plot(dev_s, a * dev_s + b, color="red", lw=1.2, label=f"拟合 host={a:.6f}·device+{b*1000:.1f}ms")
    ax.set_ylabel("host_s (s)")
    ax.set_title(f"{base} — device-host 时钟映射（斜率偏离={abs(a-1.0)*1e6:.1f} ppm）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(dev_s, resid_ms, lw=0.8, color="tab:orange")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_ylabel("残差 (ms)")
    ax.set_xlabel("device 时间 (s)")
    ax.set_title(f"拟合残差（std={resid_ms.std():.2f} ms，反映串口 buffering 抖动）")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    png_drift = out_dir / f"{base}_drift.png"
    fig.savefig(png_drift, dpi=130)
    plt.close(fig)
    print(f"  📊 drift 图 → {png_drift}")

    print(f"\n{'='*62}")
    print(f"  同步验证完成。")
    print(f"  第①层看 clock 质量（实测采样率/间隔/jitter/gap/drift），第②层看图：")
    print(f"  IMU spike 与 FSR onset 是否同时（技术对齐），EMG 相对 FSR 是否领先 30-100ms。")
    print(f"{'='*62}\n")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="同步验证（两层）：实测采样率 + clock 质量 + signal sanity（三同轴图）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python sync_check.py --name sync_test
  python sync_check.py --name sync_test --raw-dir 01_采集/data/calibration
  python sync_check.py --name sync_test --baseline-sec 3.0
        """,
    )
    parser.add_argument("--name", type=str, required=True, help="session 名（如 sync_test）")
    parser.add_argument("--raw-dir", type=str, default=None,
                        help=f"原始数据目录（默认 {DEFAULT_RAW_DIR}）")
    parser.add_argument("--out-dir", type=str, default=None,
                        help=f"输出目录（默认 {DEFAULT_OUT_DIR}）")
    parser.add_argument("--baseline-sec", type=float, default=5.0,
                        help="FSR baseline 静息段时长（秒），默认 5（对应 v4 协议开头静止 5s）")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir) if args.raw_dir else DEFAULT_RAW_DIR
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR

    raw_hdf5 = raw_dir / f"{args.name}_raw.hdf5"
    force_csv = raw_dir / f"{args.name}_force.csv"

    if not raw_hdf5.exists():
        print(f"❌ 找不到 {raw_hdf5}")
        print(f"   请先采集：python ../01_采集/collect_sync.py --name {args.name} --duration 135 --beat")
        return
    if not force_csv.exists():
        print(f"❌ 找不到 {force_csv}")
        return

    analyze(raw_hdf5, force_csv, out_dir, args.baseline_sec)


if __name__ == "__main__":
    main()
