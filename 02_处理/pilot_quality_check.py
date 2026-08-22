#!/usr/bin/env python3
"""Phase 0 · Pilot 质量检查：验证 EMG + IMU + FSR 三模态数据质量（不训练）

读取 collect_sync.py 产出的 {name}_raw.hdf5 + {name}_force.csv，做四类数据质量
检查，并输出图文 HTML 质量报告 + 三模态时间 overlay 图。用于**正式 15–20 min
采集前的 pilot 闸门**，判断硬件/穿戴/采集时序是否正常，而不是训练模型。

四项检查（对应 B 阶段采集后的质量闸门）：

  ① EMG 激活        静息段 vs 按压段每通道 RMS，判定 EMG 是否有明显激活
  ② FSR 响应        每次按压上升段（onset→peak）递增差分占比 + 响应幅度，
                     判定 FSR 是否对按压产生可辨识响应
  ③ 五指对应        B 阶段 S1 段按已知顺序逐指按压，验证第 i 指按压时第 i 个
                     FSR 通道对角占优（防 crosstalk / 标签错位）
  ④ 时间同步误差     FSR 设备→主机时钟映射残差 std（决定性）+ EMG/IMU 信号层
                     响应率确认，判定双串口是否时间对齐

附加诊断：IMU 漂移（静息段加速度/陀螺仪模长线性趋势，不计入四项闸门）

输入（collect_sync.py 产出，默认 01_采集/data/calibration/）：
  {name}_raw.hdf5
      weili/emg/ts    (N,) float64  host 接收时间戳（相对 t0，秒）
      weili/emg/data  (N,8) float32 原始 μV（未减直流）
      weili/imu/ts    (M,) float64
      weili/imu/data  (M,6) float32 [ax,ay,az,gx,gy,gz]
  {name}_force.csv
      device_ms, host_s, a0..a7

输出（默认 02_处理/data/pilot_check/）：
  {name}_pilot_overlay.png   三模态时间 overlay 图
  {name}_pilot_report.html   HTML 质量报告（内嵌 overlay 图 + 四项判定）

用法：
  python pilot_quality_check.py --name pilot_001
  python pilot_quality_check.py --name b_stage_s01 --protocol bstage
  python pilot_quality_check.py --name pilot_001 --rest-sec 30.0
  python pilot_quality_check.py --name pilot_001 --raw-dir <目录> --out-dir <目录>

依赖：numpy scipy h5py matplotlib
"""

from __future__ import annotations

import argparse
import base64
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
from scipy.signal import find_peaks

FSR_CH_ORDER = [4, 3, 2, 1, 0]  # A0=小指..A4=拇指 → (thumb,index,middle,ring,pinky)
FINGER_NAMES = ["拇指", "食指", "中指", "无名指", "小指"]
TARGET_HZ = 1000          # 对齐的统一网格（ForceBand 目标采样率，非硬件参数）
GRAVITY = 9.8             # m/s²，静息加速度模长参考

SCRIPT_DIR = Path(__file__).resolve().parent
WORKFLOW_ROOT = SCRIPT_DIR.parent
DEFAULT_RAW_DIR = WORKFLOW_ROOT / "01_采集" / "data" / "calibration"
DEFAULT_OUT_DIR = SCRIPT_DIR / "data" / "pilot_check"

# 判定阈值（可调，集中在顶部便于维护）
EMG_RMS_RATIO_MIN = 2.0     # 激活段/静息段 RMS 比值下限
EMG_RMS_ABS_MIN = 3.0       # 激活段 RMS 绝对下限（μV），防静息段≈0 时比值虚高
FSR_MONO_FRAC_MIN = 0.55    # 按压上升段递增差分占比下限
FSR_VALID_TRIAL_MIN = 3     # 有效按压 trial 数下限
IMU_ACC_DRIFT_MAX = 0.05    # 静息加速度模长线性漂移上限（m/s²/s）
IMU_ACC_SPAN_MAX = 0.5      # 静息加速度模长首尾均值差上限（m/s²）
IMU_GYRO_REST_MAX = 0.15    # 静息陀螺仪模长均值上限（rad/s）
ALIGN_EMG_RATIO_MIN = 0.70  # EMG-FSR 对齐率下限
ALIGN_IMU_RATIO_MIN = 0.50  # IMU-FSR 对齐率下限（单指轻按 IMU 运动弱，放宽）

# ── 五指对应 / 时间同步误差（B 阶段新增） ──
FINGER_DIAG_MIN = 0.5       # 单指按压时目标 FSR 通道能量占比下限（对角占优）
FINGER_N_DIAG_MIN = 5       # 五指中「主导通道=真值」的指数量下限（5=全部对应正确）
SYNC_CLK_RESIDUAL_MAX = 50.0  # FSR device→host 时钟映射残差 std 上限（ms），决定性同步指标
SYNC_CLK_PPM_MAX = 2000.0     # 晶振偏差绝对值上限（ppm），606.7 为实测正常值
# 信号层响应率阈值：EMG 用 ALIGN_EMG_RATIO_MIN、IMU 用 ALIGN_IMU_RATIO_MIN（见上方判定阈值），
# 不再用统一的 SYNC_RESP_MIN（IMU 在单指轻按下运动弱，需放宽到 0.50）。


# ═══════════════════════════════════════════════════════════════════
# 工具（与 sync_check.py / convert_to_forceband.py 保持一致的实测采样率口径）
# ═══════════════════════════════════════════════════════════════════

def _monotonic(ts: np.ndarray) -> np.ndarray:
    ts = np.asarray(ts, dtype=np.float64)
    ts = np.maximum.accumulate(ts)
    eps = 1e-9
    inc = np.cumsum(np.concatenate([[0.0], (np.diff(ts) <= 0).astype(np.float64)])) * eps
    return ts + inc


def estimate_rate(ts: np.ndarray) -> float:
    """实测采样率（Hz）= 线性拟合斜率倒数（抗串口成块到达）。"""
    ts = np.asarray(ts, dtype=np.float64)
    if len(ts) < 2:
        return float("nan")
    k = np.arange(len(ts), dtype=np.float64)
    slope = np.polyfit(k, ts, 1)[0]
    return 1.0 / slope if slope > 0 else float("nan")


def emg_envelope(emg: np.ndarray, sr: float, win_sec: float = 0.25) -> np.ndarray:
    """EMG 8 通道 → 单条活动度包络（|x| 减直流后滑动平均，8 通道平均）。"""
    emg = emg - emg.mean(axis=0, keepdims=True)
    rect = np.abs(emg)
    win = max(1, int(round(win_sec * sr)))
    kernel = np.ones(win) / win
    env = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, rect)
    return env.mean(axis=1)


def _accel_magnitude(imu_raw: np.ndarray) -> np.ndarray:
    """IMU 加速度模长（含重力）。静息≈9.8，运动时偏离。"""
    acc = imu_raw[:, :3]
    return np.sqrt((acc ** 2).sum(axis=1))


def _gyro_magnitude(imu_raw: np.ndarray) -> np.ndarray:
    """IMU 陀螺仪模长（rad/s）。静息≈0。"""
    gyro = imu_raw[:, 3:]
    return np.sqrt((gyro ** 2).sum(axis=1))


def _accel_magnitude_dyn(imu_raw: np.ndarray) -> np.ndarray:
    """加速度模长去静态分量（中位数=重力）→ 动态运动信号，用于按压对齐。"""
    return _accel_magnitude(imu_raw) - np.median(_accel_magnitude(imu_raw))


# ═══════════════════════════════════════════════════════════════════
# 数据读取
# ═══════════════════════════════════════════════════════════════════

def load_raw(raw_hdf5: Path, force_csv: Path):
    import h5py
    with h5py.File(raw_hdf5, "r") as h5:
        if "weili/emg" in h5:
            ts_emg = h5["weili/emg/ts"][:]
            emg = h5["weili/emg/data"][:]
            ts_imu = h5["weili/imu/ts"][:]
            imu_raw = h5["weili/imu/data"][:]
        elif "weili/timeseries" in h5:
            ts_emg = h5["weili/timeseries/emg_host_rx_s"][:]
            emg = h5["weili/timeseries/emg"][:]
            ts_imu = h5["weili/timeseries/imu_host_rx_s"][:]
            imu_raw = h5["weili/timeseries/imu_raw"][:]
        else:
            raise KeyError("腕带 schema 无法识别，请用新版 collect_sync.py 重采")

    dev_ms, host_s, adc_rows = [], [], []
    with open(force_csv) as f:
        for row in csv.DictReader(f):
            dev_ms.append(int(row["device_ms"]))
            host_s.append(float(row["host_s"]))
            adc_rows.append([float(row[f"a{i}"]) for i in range(8)])
    dev_ms = np.array(dev_ms, dtype=np.int64)
    host_s = np.array(host_s, dtype=np.float64)
    adc8 = np.array(adc_rows, dtype=np.float32)

    # FSR 重排 + baseline（前 rest_sec 静息段均值）
    force = adc8[:, FSR_CH_ORDER].astype(np.float32)
    return ts_emg, emg, ts_imu, imu_raw, host_s, force, dev_ms


# ═══════════════════════════════════════════════════════════════════
# 逐项判定
# ═══════════════════════════════════════════════════════════════════

def check_emg_activation(emg_a: np.ndarray, t_plot: np.ndarray,
                         rest_sec: float, onset_idx: list[int]) -> dict:
    """① EMG 激活：静息段 vs 按压段（onset±0.5s）每通道 RMS。"""
    emg_ac = emg_a - emg_a.mean(axis=0, keepdims=True)

    rest_mask = t_plot <= rest_sec
    rms_rest = np.sqrt((emg_ac[rest_mask] ** 2).mean(axis=0)) if rest_mask.sum() > 1 \
        else np.zeros(emg_ac.shape[1])

    act_idx = []
    for o in onset_idx:
        lo = max(0, int(o - 0.5 * TARGET_HZ))
        hi = min(len(t_plot), int(o + 0.5 * TARGET_HZ))
        if hi > lo:
            act_idx.append(np.arange(lo, hi))
    if act_idx:
        act = np.concatenate(act_idx)
        rms_act = np.sqrt((emg_ac[act] ** 2).mean(axis=0))
    else:
        rms_act = np.zeros_like(rms_rest)

    ratio = rms_act / (rms_rest + 1e-9)
    n_active = int(np.sum((ratio >= EMG_RMS_RATIO_MIN) & (rms_act >= EMG_RMS_ABS_MIN)))
    passed = n_active >= 1

    return {
        "name": "EMG 激活",
        "passed": bool(passed),
        "rms_rest": rms_rest,
        "rms_act": rms_act,
        "ratio": ratio,
        "n_active": n_active,
        "detail": f"按压段激活通道数 = {n_active}/8（阈值：RMS 比值≥{EMG_RMS_RATIO_MIN:.0f}× 且 绝对值≥{EMG_RMS_ABS_MIN:.0f}μV）",
    }


def check_fsr_response(fsr_sum: np.ndarray, t_plot: np.ndarray,
                       base: float, noise: float, peaks_idx: list[int]) -> dict:
    """② FSR 响应：每次按压 onset→peak 上升段的递增差分占比 + 响应幅度。"""
    monos = []
    trials = []
    for pk in peaks_idx:
        pk_val = float(fsr_sum[pk] - base)
        if pk_val <= 5.0 * noise:
            continue  # 峰不够显著，跳过
        th = base + 0.2 * pk_val
        lo = max(0, int(pk - 2.0 * TARGET_HZ))
        seg = fsr_sum[lo:int(pk) + 1]
        above = seg > th
        onset = lo + int(np.argmax(above)) if above.any() else int(pk)
        rise = fsr_sum[onset:int(pk) + 1]
        if len(rise) < 3:
            continue
        d = np.diff(rise)
        mono_frac = float((d >= 0).mean())
        monos.append(mono_frac)
        trials.append((onset, pk, mono_frac, pk_val))

    if len(monos) >= FSR_VALID_TRIAL_MIN:
        med = float(np.median(monos))
        passed = med >= FSR_MONO_FRAC_MIN
    else:
        med = float("nan")
        passed = False

    pk_med = float(np.median([t[3] for t in trials])) if trials else float("nan")
    return {
        "name": "FSR 响应",
        "passed": bool(passed),
        "mono_med": med,
        "n_trial": len(monos),
        "trials": trials,
        "pk_med": pk_med,
        "detail": (f"有效按压 {len(monos)} 次，上升段递增差分占比中位数 = {med*100:.0f}%"
                   f"（阈值 ≥{FSR_MONO_FRAC_MIN*100:.0f}%），中位峰高 = {pk_med:.0f} ADC"
                   if np.isfinite(med) else f"有效按压 {len(monos)} 次（<{FSR_VALID_TRIAL_MIN}，不足判响应）"),
    }


def check_finger_correspondence(force_rel: np.ndarray, emg_a: np.ndarray,
                                t_plot: np.ndarray, rest_sec: float,
                                protocol: str, peaks: list[int]) -> dict:
    """③ 五指对应：验证「第 i 指按压时第 i 个 FSR 通道对角占优」。

    protocol="bstage" 时用 S1 段已知逐指顺序（每指 2 档×5s=10s 连续窗口）作为
    真值；否则（pilot 无逐指顺序）退化为按主导通道聚类做定位度/crosstalk 检查。
    同时输出每指窗口 EMG 激活最强通道，供人工核对外周 EMG↔手指映射（域偏移线索）。
    """
    n_f = force_rel.shape[1]  # 5
    emg_ac = emg_a - emg_a.mean(axis=0, keepdims=True)
    emg_dom = None

    if protocol == "bstage":
        s1_start = rest_sec
        M = np.zeros((n_f, n_f))
        Emg = np.zeros((n_f, emg_ac.shape[1]))
        for f in range(n_f):
            t0 = s1_start + f * 10.0
            t1 = t0 + 10.0
            m = (t_plot >= t0) & (t_plot < t1)
            if m.sum() < 10:
                return {
                    "name": "五指对应", "passed": False,
                    "detail": "S1 逐指窗口样本不足（<10），无法判定五指对应",
                    "label_mode": "已知顺序（S1）",
                }
            M[f] = np.median(np.maximum(force_rel[m], 0), axis=0)
            Emg[f] = np.sqrt((emg_ac[m] ** 2).mean(axis=0))  # 每指窗口 EMG RMS
        label_mode = "已知顺序（S1）"
        argmax_row = np.argmax(M, axis=1)
        n_diag = int(np.sum(argmax_row == np.arange(n_f)))
        rowsum = M.sum(axis=1, keepdims=True)
        diag = np.diag(M) / np.where(rowsum[:, 0] > 0, rowsum[:, 0], 1.0)
        diag_ok = bool(np.all(diag >= FINGER_DIAG_MIN))
        passed = bool(diag_ok and n_diag >= FINGER_N_DIAG_MIN)
    else:
        # pilot 退化：无逐指真值，用主导通道聚类评估「每次按压是否定位到单通道」
        if peaks is None or len(peaks) < FSR_VALID_TRIAL_MIN:
            return {
                "name": "五指对应", "passed": False,
                "detail": "pilot 协议无逐指顺序且按压数不足，无法判定五指对应（B 阶段请用 --protocol bstage）",
                "label_mode": "N/A",
            }
        M = np.zeros((n_f, n_f))
        cnt = np.zeros(n_f, dtype=int)
        for pk in peaks:
            lo = max(0, int(pk - 0.3 * TARGET_HZ))
            hi = min(len(force_rel), int(pk + 0.3 * TARGET_HZ))
            resp = np.maximum(force_rel[lo:hi].max(axis=0), 0)
            if resp.sum() <= 0:
                continue
            d = int(np.argmax(resp))
            M[d] += resp / resp.sum()
            cnt[d] += 1
        for d in range(n_f):
            if cnt[d] > 0:
                M[d] /= cnt[d]
        label_mode = "主导通道聚类（pilot 无逐指真值）"
        diag = np.diag(M)
        argmax_row = np.argmax(M, axis=1)
        n_diag = int(np.sum(argmax_row == np.arange(n_f)))
        passed = bool(np.mean(diag) >= FINGER_DIAG_MIN)
        Emg = None

    if Emg is not None:
        emg_dom = Emg.argmax(axis=1)  # 每指激活最强的 EMG 通道
        emg_summary = ", ".join(
            f"{FINGER_NAMES[f]}→EMG CH{int(emg_dom[f])}" for f in range(n_f))
    else:
        emg_summary = ""

    diag_pct = diag * 100
    diag_str = ", ".join(f"{FINGER_NAMES[f]} {diag_pct[f]:.0f}%" for f in range(n_f))
    detail = (f"{label_mode}：各指目标 FSR 通道能量占比 → {diag_str}；"
              f"主导通道正确 {n_diag}/{n_f} 指（对角占优阈值 {FINGER_DIAG_MIN*100:.0f}%）")
    if emg_summary:
        detail += f"｜EMG 最强通道：{emg_summary}"

    return {
        "name": "五指对应",
        "passed": bool(passed),
        "matrix": M,
        "diag": diag,
        "n_diag": n_diag,
        "label_mode": label_mode,
        "emg_map": emg_dom if Emg is not None else None,
        "detail": detail,
    }


def check_imu_drift(imu_raw: np.ndarray, ts_imu: np.ndarray, rest_sec: float) -> dict:
    """③ IMU 漂移：静息段加速度模长/陀螺仪模长的线性趋势 + 首尾均值差。"""
    acc_mag = _accel_magnitude(imu_raw)
    gyro_mag = _gyro_magnitude(imu_raw)

    ts_m = _monotonic(ts_imu)
    rest_mask = ts_m <= (ts_m[0] + rest_sec)
    if rest_mask.sum() < 5:
        return {
            "name": "IMU 漂移",
            "passed": False,
            "acc_mean": float("nan"), "acc_slope": float("nan"),
            "acc_span": float("nan"), "gyro_mean": float("nan"),
            "detail": "静息段样本不足（<5），无法判定 IMU 漂移",
        }

    t_rest = ts_m[rest_mask]
    acc_rest = acc_mag[rest_mask]
    gyro_rest = gyro_mag[rest_mask]

    acc_mean = float(acc_rest.mean())
    acc_slope = float(np.polyfit(t_rest - t_rest[0], acc_rest, 1)[0]) if len(t_rest) >= 3 else 0.0
    n3 = max(1, len(acc_rest) // 3)
    acc_span = float(acc_rest[-n3:].mean() - acc_rest[:n3].mean())
    gyro_mean = float(gyro_rest.mean())

    drift_ok = (abs(acc_slope) < IMU_ACC_DRIFT_MAX) and (abs(acc_span) < IMU_ACC_SPAN_MAX)
    gyro_ok = gyro_mean < IMU_GYRO_REST_MAX
    passed = bool(drift_ok and gyro_ok)

    hint = ""
    if abs(acc_mean - GRAVITY) > 2.0:
        hint = ("；⚠️ 静息 acc 模长显著偏离重力 9.8，优先排查 ACC_SCALE 换算系数 / IMU 量程配置"
                "（此前 sync_check 用去中位数动态分量，不会暴露此问题）")

    return {
        "name": "IMU 漂移",
        "passed": bool(passed),
        "acc_mean": acc_mean, "acc_slope": acc_slope,
        "acc_span": acc_span, "gyro_mean": gyro_mean,
        "detail": (f"静息加速度模长均值={acc_mean:.2f} m/s²（≈重力 {GRAVITY}），"
                   f"漂移斜率={acc_slope*1000:.2f} mm/s²/s，首尾差={acc_span*1000:.0f} mm/s²，"
                   f"陀螺仪静息模长={gyro_mean:.3f} rad/s{hint}"),
    }


def check_time_sync(dev_ms: np.ndarray, host_s: np.ndarray,
                    env_a: np.ndarray, acc_dyn_a: np.ndarray, t_plot: np.ndarray,
                    rest_sec: float, onset_idx: list[int]) -> dict:
    """④ 时间同步误差：分两层。

    第①层（决定性）：FSR device_ms → host_s 线性映射残差 std，直接量化 Arduino
    FSR 设备时钟与 host 时钟（腕带 EMG/IMU 也以 host 时钟为准）的对齐误差。
    第②层（确认）：FSR onset 后 EMG envelope / IMU 动态分量是否有响应（响应率），
    并给出逐 trial 延迟中位数（生理/物理延迟，仅供参考，快节奏数据下 std 偏大）。
    """
    # ── 第①层：设备-主机时钟映射 ──
    # device_ms 是毫秒，必须先 /1000 转秒再拟合，否则斜率 a≈0.001（s/ms）、
    # ppm=(a-1)*1e6 恒为约 -1e6，clk_ok 永远 False（时间同步闸门形同虚设）。
    # 参照 sync_check.py / collect_sync.py 的口径：dev_s = dev_ms / 1000.0。
    t = dev_ms.astype(np.float64) / 1000.0
    if len(t) >= 3:
        a, b = np.polyfit(t, host_s, 1)
        resid = host_s - (a * t + b)
        resid_std_ms = float(np.std(resid)) * 1000.0
        ppm = (a - 1.0) * 1e6
    else:
        a = b = resid_std_ms = ppm = float("nan")

    # ── 第②层：信号层响应率 + 逐 trial 延迟 ──
    def _rest_stats(sig):
        m = t_plot <= rest_sec
        if m.sum() < 2:
            m = np.ones_like(sig, dtype=bool)
        return float(np.median(sig[m])), float(np.std(sig[m]))

    e_base, e_noise = _rest_stats(env_a)
    a_base, a_noise = _rest_stats(acc_dyn_a)

    emg_lags, imu_lags = [], []
    n_emg = n_imu = 0
    for o in onset_idx:
        lo = max(0, int(o - 0.5 * TARGET_HZ))
        hi = min(len(t_plot), int(o + 0.5 * TARGET_HZ))
        if hi <= lo:
            continue
        seg = env_a[lo:hi]
        if seg.max() > e_base + 3.0 * max(e_noise, 1e-9):
            emg_lags.append((float(np.argmax(seg)) - 0.5 * TARGET_HZ) / TARGET_HZ)
            n_emg += 1
        aseg = acc_dyn_a[lo:hi]
        if aseg.max() > a_base + 3.0 * max(a_noise, 1e-9):
            imu_lags.append((float(np.argmax(aseg)) - 0.5 * TARGET_HZ) / TARGET_HZ)
            n_imu += 1

    emg_lags = np.asarray(emg_lags)
    imu_lags = np.asarray(imu_lags)
    n_total = len(onset_idx)
    emg_ratio = n_emg / n_total if n_total else 0.0
    imu_ratio = n_imu / n_total if n_total else 0.0
    emg_med = float(np.median(emg_lags)) if len(emg_lags) else float("nan")
    imu_med = float(np.median(imu_lags)) if len(imu_lags) else float("nan")

    # 判定：clock 残差 + 信号层响应率
    clk_ok = bool(np.isfinite(resid_std_ms) and resid_std_ms < SYNC_CLK_RESIDUAL_MAX
                  and np.isfinite(ppm) and abs(ppm) < SYNC_CLK_PPM_MAX)
    resp_ok = bool(emg_ratio >= ALIGN_EMG_RATIO_MIN and imu_ratio >= ALIGN_IMU_RATIO_MIN)
    passed = bool(clk_ok and resp_ok)

    clk_str = (f"FSR 设备→主机时钟映射残差 std={resid_std_ms:.1f}ms"
               f"（阈值 <{SYNC_CLK_RESIDUAL_MAX:.0f}ms），晶振偏差 {ppm:+.0f}ppm"
               if np.isfinite(resid_std_ms) else "FSR 时钟映射样本不足，无法判定")

    lag_str = (f"EMG 响应 {n_emg}/{n_total}（{emg_ratio*100:.0f}%），延迟中位 {emg_med*1000:+.0f}ms；"
               f"IMU 响应 {n_imu}/{n_total}（{imu_ratio*100:.0f}%），延迟中位 {imu_med*1000:+.0f}ms"
               if n_total else "无按压 onset")

    detail = f"{clk_str}；信号层：{lag_str}（EMG 阈值 ≥{ALIGN_EMG_RATIO_MIN*100:.0f}%，IMU 阈值 ≥{ALIGN_IMU_RATIO_MIN*100:.0f}%）"

    return {
        "name": "时间同步误差",
        "passed": bool(passed),
        "clk_resid_std_ms": resid_std_ms, "clk_ppm": ppm,
        "emg_ratio": emg_ratio, "imu_ratio": imu_ratio,
        "n_emg": n_emg, "n_imu": n_imu, "n_total": n_total,
        "emg_lag_med": emg_med, "imu_lag_med": imu_med,
        "detail": detail,
    }


# ═══════════════════════════════════════════════════════════════════
# 主分析
# ═══════════════════════════════════════════════════════════════════

def analyze(raw_hdf5: Path, force_csv: Path, out_dir: Path, rest_sec: float,
            protocol: str = "pilot") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = raw_hdf5.name[:-len("_raw.hdf5")]

    print(f"\n{'='*62}")
    print(f"  数据质量检查：{base}（protocol={protocol}）")
    print(f"{'='*62}")

    ts_emg, emg, ts_imu, imu_raw, host_s, force, dev_ms = load_raw(raw_hdf5, force_csv)

    emg_hz = estimate_rate(ts_emg)
    imu_hz = estimate_rate(ts_imu)
    force_hz = estimate_rate(host_s)

    print(f"\n  数据量: EMG={len(ts_emg)}  IMU={len(ts_imu)}  FSR={len(host_s)}")
    print(f"  实测采样率: EMG={emg_hz:.1f}Hz  IMU={imu_hz:.1f}Hz  FSR={force_hz:.1f}Hz")

    # 对齐三流到 1000Hz 网格（同一 host 时钟基准）
    ts_emg_m = _monotonic(ts_emg)
    ts_imu_m = _monotonic(ts_imu)
    ts_force_m = _monotonic(host_s)
    t_start = max(ts_emg_m[0], ts_imu_m[0], ts_force_m[0])
    t_end = min(ts_emg_m[-1], ts_imu_m[-1], ts_force_m[-1])
    duration = t_end - t_start
    if duration <= 0:
        raise ValueError("三流时间戳无交集，无法对齐！")

    n = max(1, int(round(duration * TARGET_HZ)))
    t_new = t_start + np.arange(n) / TARGET_HZ
    t_plot = t_new - t_start

    emg_a = interp1d(ts_emg_m, emg, axis=0, kind="linear", bounds_error=False,
                     fill_value="extrapolate")(t_new)
    imu_dyn_a = interp1d(ts_imu_m, _accel_magnitude_dyn(imu_raw), kind="linear",
                         bounds_error=False, fill_value="extrapolate")(t_new)
    imu_mag_a = interp1d(ts_imu_m, _accel_magnitude(imu_raw), kind="linear",
                         bounds_error=False, fill_value="extrapolate")(t_new)
    force_a = interp1d(ts_force_m, force, axis=0, kind="linear",
                       bounds_error=False, fill_value="extrapolate")(t_new)

    # FSR baseline（前 rest_sec 静息段）
    rest_mask = t_plot <= rest_sec
    if rest_mask.sum() >= 2:
        fsr_base = force_a[rest_mask].mean(axis=0)
    else:
        fsr_base = np.percentile(force_a, 5, axis=0)
    force_rel = force_a - fsr_base
    fsr_sum = force_rel.sum(axis=1)

    env_a = emg_envelope(emg_a, sr=TARGET_HZ)

    # FSR 峰值 + onset（按压事件）
    fbase = float(np.median(fsr_sum[rest_mask])) if rest_mask.sum() >= 2 else float(np.median(fsr_sum))
    fnoise = float(np.std(fsr_sum[rest_mask])) if rest_mask.sum() >= 2 else float(np.std(fsr_sum))
    rel = fsr_sum - fbase
    # 阈值用静息噪声驱动（5σ），不能用 0.2×rel.max()。
    # 原因：单指按压(~200-600)与握力(~3000)幅度相差一个量级，
    # 若用全局最大峰定阈值，会把单指小峰全部漏检（曾导致 15 次按压误报为 6 次）。
    thr = 5.0 * fnoise
    peaks, _ = find_peaks(rel, height=thr, distance=int(round(2.5 * TARGET_HZ)))
    peaks = peaks.astype(np.int64)
    peaks = peaks[t_plot[peaks] > rest_sec]  # 排除静息段（rest 内不应有按压）

    # onset（从峰回溯到 base+0.2*peak 的上升沿）
    onset_idx = []
    for pk in peaks:
        pk_val = float(fsr_sum[pk] - fbase)
        if pk_val <= 0:
            continue
        th = fbase + 0.2 * pk_val
        lo = max(0, int(pk - 2.0 * TARGET_HZ))
        seg = fsr_sum[lo:int(pk) + 1]
        above = seg > th
        onset_idx.append(lo + int(np.argmax(above)) if above.any() else int(pk))

    print(f"  检测到按压峰值 {len(peaks)} 次，onset {len(onset_idx)} 个（期望 pilot≈15 次）")

    # 四项判定（用户要求）+ IMU 漂移（附加诊断，不计入闸门）
    checks = [
        check_emg_activation(emg_a, t_plot, rest_sec, onset_idx),
        check_fsr_response(fsr_sum, t_plot, fbase, fnoise, list(peaks)),
        check_finger_correspondence(force_rel, emg_a, t_plot, rest_sec, protocol, list(peaks)),
        check_time_sync(dev_ms, host_s, env_a, imu_dyn_a, t_plot, rest_sec, onset_idx),
    ]
    aux_checks = [check_imu_drift(imu_raw, ts_imu, rest_sec)]

    print(f"\n  ── 四项判定 ──")
    for c in checks:
        mark = "✅ PASS" if c["passed"] else "❌ FAIL"
        print(f"    {mark}  {c['name']}: {c['detail']}")
    for c in aux_checks:
        mark = "✅ PASS" if c["passed"] else "⚠️ INFO"
        print(f"    {mark}  [附加] {c['name']}: {c['detail']}")
    n_pass = sum(1 for c in checks if c["passed"])
    overall = n_pass == len(checks)
    print(f"\n  ⇒ 通过 {n_pass}/{len(checks)} 项，整体 {'PASS（数据质量达标）' if overall else 'FAIL（请排查后重采）'}")

    # ════════════ 三模态 overlay 图 ════════════
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

    ax = axes[0]
    for i in range(5):
        ax.plot(t_plot, force_rel[:, i], lw=1.0, label=f"{FINGER_NAMES[i]} (A{4-i})")
    ax.axvline(rest_sec, color="gray", ls="--", lw=0.8, label=f"静息段(前{rest_sec:.0f}s)")
    for oi in onset_idx:
        ax.axvline(t_plot[oi], color="red", lw=0.7, alpha=0.6)
    ax.set_title("FSR 5 指（baseline 后，Relative FSR Response / ADC）")
    ax.set_ylabel("ADC rel")
    ax.legend(ncol=6, fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(t_plot, imu_dyn_a, color="tab:green", lw=0.9, label="IMU 加速度模长（去重力，动态）")
    ax.axhline(0, color="gray", lw=0.6)
    for oi in onset_idx:
        ax.axvline(t_plot[oi], color="red", lw=0.7, alpha=0.6)
    ax.set_title("IMU acceleration magnitude（动态分量，m/s²）")
    ax.set_ylabel("m/s²")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(t_plot, env_a, color="tab:blue", lw=1.0, label="EMG envelope（8ch 平均）")
    for oi in onset_idx:
        ax.axvline(t_plot[oi], color="red", lw=0.7, alpha=0.6)
    ax.set_title("EMG envelope（μV）")
    ax.set_ylabel("μV")
    ax.set_xlabel("时间 (s)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(
        f"{base} — 三模态时间 overlay（同一 host 时间轴）\n"
        f"实测 EMG {emg_hz:.1f}Hz / IMU {imu_hz:.1f}Hz / FSR {force_hz:.1f}Hz | "
        f"按压 {len(peaks)} 次 | 整体 {'PASS' if overall else 'FAIL'}",
        fontsize=11,
    )
    fig.tight_layout()
    png_overlay = out_dir / f"{base}_pilot_overlay.png"
    fig.savefig(png_overlay, dpi=130)
    plt.close(fig)
    print(f"\n  📊 overlay 图 → {png_overlay}")

    # ════════════ HTML 报告 ════════════
    html_path = out_dir / f"{base}_pilot_report.html"
    html = render_html(base, duration, emg_hz, imu_hz, force_hz,
                       len(ts_emg), len(ts_imu), len(host_s), len(peaks),
                       checks, aux_checks, overall, png_overlay)
    html_path.write_text(html, encoding="utf-8")
    print(f"  📄 HTML 报告 → {html_path}")

    print(f"\n{'='*62}")
    print(f"  数据质量检查完成。")
    print(f"{'='*62}\n")

    return {
        "base": base, "overall": overall, "n_pass": n_pass,
        "checks": checks, "png": str(png_overlay), "html": str(html_path),
    }


# ═══════════════════════════════════════════════════════════════════
# HTML 渲染
# ═══════════════════════════════════════════════════════════════════

def render_html(base: str, duration: float, emg_hz: float, imu_hz: float, force_hz: float,
                n_emg: int, n_imu: int, n_fsr: int, n_peaks: int,
                checks: list[dict], aux: list[dict], overall: bool, png_path: Path) -> str:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    n_pass = sum(1 for c in checks if c["passed"])

    def badge(passed: bool) -> str:
        color = "#16a34a" if passed else "#dc2626"
        text = "PASS" if passed else "FAIL"
        return f'<span style="background:{color};color:#fff;padding:3px 12px;border-radius:12px;font-weight:700;font-size:13px">{text}</span>'

    def row_html(c: dict, is_aux: bool = False) -> str:
        tag = " <span style='color:#9ca3af;font-size:11px'>(附加)</span>" if is_aux else ""
        badge_html = badge(c["passed"]) if not is_aux else \
            "<span style='background:#9ca3af;color:#fff;padding:3px 12px;border-radius:12px;font-weight:700;font-size:13px'>INFO</span>"
        return (f"<tr>"
                f"<td style='padding:10px;border-bottom:1px solid #eee;font-weight:600'>{c['name']}{tag}</td>"
                f"<td style='padding:10px;border-bottom:1px solid #eee;text-align:center'>{badge_html}</td>"
                f"<td style='padding:10px;border-bottom:1px solid #eee;color:#555;font-size:13px'>{c['detail']}</td>"
                f"</tr>")

    rows = "".join(row_html(c) for c in checks)
    aux_rows = "".join(row_html(c, is_aux=True) for c in aux)

    # 五指对应 5×5 激活矩阵卡
    finger_card = ""
    fc = next((c for c in checks if c["name"] == "五指对应"), None)
    if fc is not None and fc.get("matrix") is not None and fc["matrix"].ndim == 2:
        M = fc["matrix"]
        if M.shape[0] == 5:
            cells = "<tr><th style='padding:6px;border:1px solid #eee;font-size:12px'>按压指 \\ FSR通道</th>"
            for j in range(5):
                cells += f"<th style='padding:6px;border:1px solid #eee;font-size:12px'>{FINGER_NAMES[j]}<br>(A{4-j})</th>"
            cells += "</tr>"
            for i in range(5):
                cells += f"<tr><td style='padding:6px;border:1px solid #eee;font-weight:600;font-size:12px'>{FINGER_NAMES[i]}</td>"
                dom = int(np.argmax(M[i]))
                for j in range(5):
                    v = float(M[i, j])
                    bg = "#d1fae5" if j == dom else "#fff"
                    cells += f"<td style='padding:6px;border:1px solid #eee;text-align:center;background:{bg};font-size:12px'>{v:.0f}</td>"
                cells += "</tr>"
            finger_card = (
                f"<div class='card'><h2 style='font-size:16px;margin:0 0 8px'>五指对应 · FSR 激活矩阵"
                f"（{fc.get('label_mode','')}，绿色=每行主导通道）</h2>"
                f"<table style='table-layout:fixed'>{cells}</table>"
                f"<div class='note'>对角线应占优（第 i 指按压 → 第 i 个 FSR 通道最亮）。"
                f"若某行偏离对角线，提示该指 FSR 标签错位或 crosstalk。</div></div>")

    overall_color = "#16a34a" if overall else "#dc2626"
    overall_text = "✅ 四项全 PASS — 数据质量达标" if overall else "❌ 存在 FAIL — 请排查硬件/穿戴/时序后重采"

    # 指标明细表（EMG RMS 每通道、IMU、FSR）
    emg_check = next(c for c in checks if c["name"] == "EMG 激活")
    imu_check = next(c for c in aux if c["name"] == "IMU 漂移")

    emg_cells = ""
    for i in range(8):
        r = emg_check["ratio"][i]
        ra = emg_check["rms_act"][i]
        color = "#16a34a" if (r >= EMG_RMS_RATIO_MIN and ra >= EMG_RMS_ABS_MIN) else "#9ca3af"
        emg_cells += (f"<td style='padding:6px;text-align:center;border:1px solid #eee'>"
                      f"<b>CH{i}</b><br><span style='color:{color};font-size:12px'>RMS {ra:.1f}μV<br>×{r:.1f}</span></td>")

    imu_extra = ""
    if "acc_mean" in imu_check and np.isfinite(imu_check.get("acc_mean", float("nan"))):
        imu_extra = (f"<tr><td style='padding:8px;border:1px solid #eee;font-weight:600'>IMU 静息指标</td>"
                     f"<td colspan='2' style='padding:8px;border:1px solid #eee;color:#555;font-size:13px'>"
                     f"加速度模长均值 {imu_check['acc_mean']:.2f} m/s²（重力≈{GRAVITY:.1f}）｜漂移斜率 {imu_check['acc_slope']*1000:.2f} mm/s²/s｜"
                     f"首尾差 {imu_check['acc_span']*1000:.0f} mm/s²｜陀螺仪模长 {imu_check['gyro_mean']:.3f} rad/s</td></tr>")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{base} — 数据质量报告</title>
<style>
  body {{ font-family: "Microsoft YaHei", "PingFang SC", sans-serif; margin: 0; background: #f5f6f8; color: #1f2937; }}
  .wrap {{ max-width: 980px; margin: 0 auto; padding: 24px 16px 48px; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  .sub {{ color: #6b7280; font-size: 13px; margin-bottom: 20px; }}
  .card {{ background: #fff; border-radius: 12px; padding: 20px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  .stat {{ background: #fff; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  .stat .v {{ font-size: 22px; font-weight: 700; }}
  .stat .k {{ font-size: 12px; color: #6b7280; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; }}
  .verdict {{ font-size: 15px; font-weight: 700; padding: 14px 16px; border-radius: 10px; text-align: center; }}
  img {{ width: 100%; border-radius: 10px; }}
  .note {{ font-size: 12px; color: #9ca3af; margin-top: 8px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>数据质量报告 — {base}</h1>
  <div class="sub">三模态（EMG + IMU + FSR）质量检查 · 四项闸门（EMG 激活 / FSR 响应 / 五指对应 / 时间同步误差）+ IMU 漂移附加诊断</div>

  <div class="grid">
    <div class="stat"><div class="v">{duration:.0f}s</div><div class="k">有效时长</div></div>
    <div class="stat"><div class="v">{n_peaks}</div><div class="k">检测按压</div></div>
    <div class="stat"><div class="v">{n_pass}/4</div><div class="k">通过项</div></div>
    <div class="stat"><div class="v">{emg_hz:.0f}/{imu_hz:.0f}/{force_hz:.0f}</div><div class="k">EMG/IMU/FSR Hz</div></div>
  </div>

  <div class="card" style="margin-top:16px">
    <div class="verdict" style="background:{overall_color};color:#fff">{overall_text}</div>
    <table style="margin-top:12px">
      <tr style="background:#f9fafb"><th style="padding:10px;text-align:left;font-size:13px">检查项</th>
      <th style="padding:10px;text-align:center;font-size:13px">判定</th>
      <th style="padding:10px;text-align:left;font-size:13px">详情</th></tr>
      {rows}{aux_rows}
    </table>
  </div>

  <div class="card">
    <h2 style="font-size:16px;margin:0 0 8px">EMG 各通道激活情况（按压段 RMS / 静息段比值）</h2>
    <table style="table-layout:fixed"><tr>{emg_cells}</tr></table>
    {imu_extra}
    <div class="note">绿色 = 该通道按压段明显激活（RMS 比值 ≥{EMG_RMS_RATIO_MIN:.0f}× 且 ≥{EMG_RMS_ABS_MIN:.0f}μV）；灰色 = 未达标。</div>
  </div>

  {finger_card}

  <div class="card">
    <h2 style="font-size:16px;margin:0 0 12px">三模态时间 overlay 图</h2>
    <img src="data:image/png;base64,{b64}" alt="三模态 overlay">
    <div class="note">红线 = FSR 按压 onset；三张子图共用同一 host 时间轴，用于目视核对三模态是否同时响应。</div>
  </div>

  <div class="note">数据源：{png_path.name} ｜ 本报告由 02_处理/pilot_quality_check.py 自动生成，用于采集质量闸门，不涉及训练。</div>
</div>
</body>
</html>"""
    return html


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="数据质量检查：EMG 激活 / FSR 响应 / 五指对应 / 时间同步误差（不训练）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python pilot_quality_check.py --name pilot_001
  python pilot_quality_check.py --name b_stage_s01 --protocol bstage
  python pilot_quality_check.py --name pilot_001 --rest-sec 30.0
  python pilot_quality_check.py --name b_stage_s01 --raw-dir <目录> --out-dir <目录>
        """,
    )
    parser.add_argument("--name", type=str, required=True, help="session 名（如 pilot_001 / b_stage_s01）")
    parser.add_argument("--raw-dir", type=str, default=None,
                        help=f"原始数据目录（默认 {DEFAULT_RAW_DIR}）")
    parser.add_argument("--out-dir", type=str, default=None,
                        help=f"输出目录（默认 {DEFAULT_OUT_DIR}）")
    parser.add_argument("--rest-sec", type=float, default=None,
                        help="FSR/EMG/IMU 静息段时长（秒）；pilot 默认 30，bstage 默认 15")
    parser.add_argument("--protocol", type=str, default="pilot", choices=["pilot", "bstage"],
                        help="采集协议：pilot（默认，无逐指顺序）或 bstage（B 阶段 S1 有已知逐指顺序）")
    args = parser.parse_args()

    rest_sec = args.rest_sec if args.rest_sec is not None else \
        (15.0 if args.protocol == "bstage" else 30.0)

    raw_dir = Path(args.raw_dir) if args.raw_dir else DEFAULT_RAW_DIR
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR

    raw_hdf5 = raw_dir / f"{args.name}_raw.hdf5"
    force_csv = raw_dir / f"{args.name}_force.csv"

    if not raw_hdf5.exists():
        print(f"❌ 找不到 {raw_hdf5}")
        print(f"   请先采集：python ../01_采集/collect_sync.py --name {args.name} --duration 180 --bstage")
        return
    if not force_csv.exists():
        print(f"❌ 找不到 {force_csv}")
        return

    analyze(raw_hdf5, force_csv, out_dir, rest_sec, args.protocol)


if __name__ == "__main__":
    main()
