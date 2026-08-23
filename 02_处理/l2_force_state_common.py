#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared helpers for Level 2 force-state experiments.

Level 2 should model wristband signal -> force state. FSR remains a teacher
signal during dataset generation, not a runtime input.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

import l2_train_baseline as baseline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "01_采集" / "data" / "calibration"
DEFAULT_OUT_DIR = ROOT / "02_处理" / "data" / "l2_force_state"

STATE_NAMES = ["low", "normal", "high"]
STATE_TO_ID = {name: i for i, name in enumerate(STATE_NAMES)}
LEVELS = ["轻", "正常", "重"]


def read_labels(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_force_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ts: list[float] = []
    vals: list[list[float]] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ts.append(float(row["host_s"]))
            vals.append([float(row[f"a{i}"]) for i in range(8)])
    t = np.asarray(ts, dtype=np.float64)
    force = np.asarray(vals, dtype=np.float32)
    return t - t[0], force


def load_raw(name: str, raw_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(raw_dir / f"{name}_raw.hdf5", "r") as h5:
        emg_t = h5["weili/emg/ts"][:].astype(np.float64)
        emg = h5["weili/emg/data"][:].astype(np.float32)
        imu_t = h5["weili/imu/ts"][:].astype(np.float64)
        imu = h5["weili/imu/data"][:].astype(np.float32)
    return emg_t - emg_t[0], emg, imu_t - imu_t[0], imu


def expected_channels(spec: str) -> list[int]:
    chans = [int(m.group(1)) for m in re.finditer(r"A([0-7])", spec or "")]
    if "IMU" in (spec or "") and not chans:
        return list(range(5))
    return chans


def trimmed_bounds(start: float, end: float, trim_s: float = 0.50) -> tuple[float, float]:
    dur = max(0.0, end - start)
    trim = min(trim_s, dur * 0.25)
    if dur <= 2 * trim + 0.05:
        trim = 0.0
    return start + trim, end - trim


def smooth_force(force: np.ndarray, median_n: int = 7, mean_n: int = 11) -> np.ndarray:
    """Light smoothing for FSR ADC after baseline subtraction."""
    x = force.astype(np.float32, copy=True)
    try:
        from scipy.ndimage import median_filter

        x = median_filter(x, size=(median_n, 1), mode="nearest")
    except Exception:
        pass
    if mean_n > 1:
        kernel = np.ones(mean_n, dtype=np.float32) / float(mean_n)
        for ch in range(x.shape[1]):
            x[:, ch] = np.convolve(x[:, ch], kernel, mode="same")
    return x


def force_baseline(force_t: np.ndarray, force: np.ndarray, labels: list[dict]) -> np.ndarray:
    rest = labels[0]
    s0, s1 = trimmed_bounds(float(rest["start_s"]), float(rest["end_s"]), trim_s=1.0)
    mask = (force_t >= s0) & (force_t < s1)
    if not mask.any():
        return np.percentile(force[:, :8], 5, axis=0)
    return np.percentile(force[mask, :8], 5, axis=0)


def emg_imu_baseline(
    emg_t: np.ndarray,
    emg: np.ndarray,
    imu_t: np.ndarray,
    imu: np.ndarray,
    labels: list[dict],
) -> tuple[np.ndarray, float]:
    rest = labels[0]
    s0, s1 = trimmed_bounds(float(rest["start_s"]), float(rest["end_s"]), trim_s=1.0)
    emask = (emg_t >= s0) & (emg_t < s1)
    imask = (imu_t >= s0) & (imu_t < s1)
    emg_base = np.median(emg[emask], axis=0).astype(np.float32) if emask.any() else np.zeros(8, dtype=np.float32)
    if imask.any():
        g0 = float(np.median(np.linalg.norm(imu[imask, :3], axis=1)))
    else:
        g0 = 9.81
    return emg_base, g0


def row_mode(row: dict) -> str:
    phase = row.get("phase", "")
    if phase == "S3_powder_tap":
        return "tap"
    if phase in ("S1_single_finger", "S2_tool_pinch"):
        return "steady"
    return "none"


def metric_series(row: dict, force_rel: np.ndarray) -> np.ndarray:
    mode = row_mode(row)
    if mode == "tap":
        return np.sum(force_rel[:, :5], axis=1)
    chans = expected_channels(row.get("expected_fsr", ""))
    if chans:
        return np.mean(force_rel[:, chans], axis=1)
    return np.max(force_rel[:, :5], axis=1)


def calibrate_thresholds(labels: list[dict], force_t: np.ndarray, force_rel: np.ndarray) -> dict:
    """Estimate per-session FSR teacher thresholds for steady and tap modes."""
    grouped: dict[str, dict[str, list[float]]] = {
        "steady": defaultdict(list),
        "tap": defaultdict(list),
    }
    for row in labels:
        mode = row_mode(row)
        level = row.get("force_level", "")
        if mode not in grouped or level not in LEVELS:
            continue
        s0, s1 = trimmed_bounds(float(row["start_s"]), float(row["end_s"]), trim_s=0.50)
        mask = (force_t >= s0) & (force_t < s1)
        if mask.sum() < 5:
            continue
        grouped[mode][level].append(float(np.percentile(metric_series(row, force_rel[mask]), 90)))

    fallback = {
        "steady": {"low_normal": 240.0, "normal_high": 500.0},
        "tap": {"low_normal": 1200.0, "normal_high": 1900.0},
    }
    out: dict[str, dict] = {}
    for mode, levels in grouped.items():
        med = {level: float(np.median(vals)) for level, vals in levels.items() if vals}
        if "轻" in med and "正常" in med:
            low_normal = 0.5 * (med["轻"] + med["正常"])
        else:
            low_normal = fallback[mode]["low_normal"]
        if "正常" in med and "重" in med:
            normal_high = 0.5 * (med["正常"] + med["重"])
        else:
            normal_high = fallback[mode]["normal_high"]
        if normal_high <= low_normal + 1.0:
            normal_high = low_normal + max(50.0, abs(low_normal) * 0.25)
        out[mode] = {
            "medians": med,
            "low_normal": float(low_normal),
            "normal_high": float(normal_high),
        }
    out.setdefault("steady", {"medians": {}, **fallback["steady"]})
    out.setdefault("tap", {"medians": {}, **fallback["tap"]})
    return out


def state_from_teacher(
    row: dict,
    metric_p90: float,
    thresholds: dict,
) -> tuple[str, float, str]:
    phase = row.get("phase", "")
    if row.get("active") != "1" or phase in ("S0_rest", "S4_negative", "S5_rest"):
        return "low", 0.0, "negative_protocol"
    mode = row_mode(row)
    th = thresholds["tap" if mode == "tap" else "steady"]
    low_normal = float(th["low_normal"])
    normal_high = float(th["normal_high"])
    score = float(np.clip(metric_p90 / max(normal_high, 1.0), 0.0, 1.0))
    if metric_p90 >= normal_high:
        state = "high"
    elif metric_p90 >= low_normal:
        state = "normal"
    else:
        state = "low"
    return state, score, "fsr_teacher"


def build_windows_for_session(
    name: str,
    raw_dir: Path,
    window_s: float,
    stride_s: float,
    trim_s: float,
) -> tuple[np.ndarray, list[dict], list[str], dict]:
    labels = read_labels(raw_dir / f"{name}_labels.csv")
    force_t, force = read_force_csv(raw_dir / f"{name}_force.csv")
    emg_t, emg, imu_t, imu = load_raw(name, raw_dir)

    fsr_base = force_baseline(force_t, force, labels)
    force_rel = np.maximum(force - fsr_base[None, :], 0.0)
    force_rel = smooth_force(force_rel)
    thresholds = calibrate_thresholds(labels, force_t, force_rel)
    emg_base, g0 = emg_imu_baseline(emg_t, emg, imu_t, imu, labels)

    feats: list[np.ndarray] = []
    rows: list[dict] = []
    for seg_idx, row in enumerate(labels):
        if row.get("phase") == "prep_next_trial":
            continue
        start, end = trimmed_bounds(float(row["start_s"]), float(row["end_s"]), trim_s=trim_s)
        if end - start < window_s * 0.75:
            continue
        t = start
        local_idx = 0
        while t + window_s <= end + 1e-9:
            feat = baseline._extract_feature(emg_t, emg, imu_t, imu, t, t + window_s, emg_base, g0)
            fmask = (force_t >= t) & (force_t < t + window_s)
            if feat is not None and fmask.sum() >= 5:
                metric = metric_series(row, force_rel[fmask])
                metric_p90 = float(np.percentile(metric, 90))
                metric_mean = float(np.mean(metric))
                state, score, label_source = state_from_teacher(row, metric_p90, thresholds)
                feats.append(feat)
                rows.append({
                    "session": name,
                    "segment_idx": seg_idx,
                    "window_idx": local_idx,
                    "start_s": f"{t:.3f}",
                    "end_s": f"{t + window_s:.3f}",
                    "phase": row.get("phase", ""),
                    "task": row.get("task", ""),
                    "target": row.get("target", ""),
                    "protocol_level": row.get("force_level", ""),
                    "expected_fsr": row.get("expected_fsr", ""),
                    "mode": row_mode(row),
                    "force_metric_mean": f"{metric_mean:.4f}",
                    "force_metric_p90": f"{metric_p90:.4f}",
                    "force_score": f"{score:.5f}",
                    "force_state": state,
                    "label_source": label_source,
                })
            t += stride_s
            local_idx += 1
    if not feats:
        raise RuntimeError(f"No windows built for {name}")
    feature_names = [f"f{i}" for i in range(len(feats[0]))]
    meta = {
        "session": name,
        "window_s": window_s,
        "stride_s": stride_s,
        "trim_s": trim_s,
        "fsr_baseline": fsr_base.tolist(),
        "thresholds": thresholds,
    }
    return np.stack(feats).astype(np.float32), rows, feature_names, meta
