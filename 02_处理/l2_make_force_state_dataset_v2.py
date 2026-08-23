#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build Level 2 force_score dataset with phase/target-aware FSR teacher.

V1 used one steady threshold and one tap threshold per session. That made some
protocol "normal" actions become high labels because fingers/tools have very
different FSR ranges.

V2 keeps the existing 48-feature schema unchanged, but calibrates the FSR
teacher per action group:

    mode + phase + target (+ expected FSR channels for steady actions)

The output is still force_score [0, 1] plus low/normal/high force_state.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import l2_train_baseline as baseline
from l2_force_state_common import (
    DEFAULT_OUT_DIR,
    DEFAULT_RAW_DIR,
    emg_imu_baseline,
    force_baseline,
    load_raw,
    metric_series,
    read_force_csv,
    read_labels,
    row_mode,
    smooth_force,
    trimmed_bounds,
)


LOW_LEVEL = "轻"
NORMAL_LEVEL = "正常"
HEAVY_LEVEL = "重"
FAST_LEVEL = "快"
ACTIVE_PHASES = {"S1_single_finger", "S2_tool_pinch", "S3_powder_tap"}


def teacher_group_key(row: dict) -> str:
    mode = row_mode(row)
    if mode == "none":
        return "none"
    phase = row.get("phase", "") or "-"
    target = row.get("target", "") or "-"
    expected = row.get("expected_fsr", "") or "-"
    if mode == "steady":
        return f"{mode}|{phase}|{target}|{expected}"
    return f"{mode}|{phase}|{target}"


def window_metric_p90s(
    row: dict,
    force_t: np.ndarray,
    force_rel: np.ndarray,
    window_s: float,
    stride_s: float,
    trim_s: float,
) -> list[float]:
    start, end = trimmed_bounds(float(row["start_s"]), float(row["end_s"]), trim_s=trim_s)
    if end - start < window_s * 0.75:
        return []
    out: list[float] = []
    t = start
    while t + window_s <= end + 1e-9:
        mask = (force_t >= t) & (force_t < t + window_s)
        if mask.sum() >= 5:
            out.append(float(np.percentile(metric_series(row, force_rel[mask]), 90)))
        t += stride_s
    return out


def median_or(values: list[float], fallback: float) -> float:
    if values:
        return float(np.median(np.asarray(values, dtype=np.float64)))
    return float(fallback)


def percentile_or(values: list[float], q: float, fallback: float) -> float:
    if values:
        return float(np.percentile(np.asarray(values, dtype=np.float64), q))
    return float(fallback)


def enforce_monotonic(light: float, normal: float, high: float, cap: float) -> tuple[float, float, float, float]:
    scale = max(1.0, abs(light), abs(normal), abs(high), abs(cap))
    gap = max(10.0, scale * 0.05)
    light = max(0.0, float(light))
    normal = max(float(normal), light + gap)
    high = max(float(high), normal + gap)
    cap = max(float(cap), high + gap)
    return light, normal, high, cap


def summarize_mode_fallback(grouped: dict[str, dict[str, list[float]]]) -> dict[str, dict]:
    by_mode: dict[str, dict[str, list[float]]] = {
        "steady": defaultdict(list),
        "tap": defaultdict(list),
    }
    for key, levels in grouped.items():
        mode = key.split("|", 1)[0]
        if mode not in by_mode:
            continue
        for level, vals in levels.items():
            by_mode[mode][level].extend(vals)

    fallback = {}
    for mode, levels in by_mode.items():
        all_vals = [v for vals in levels.values() for v in vals]
        if not all_vals:
            fallback[mode] = {"light": 100.0, "normal": 250.0, "high": 500.0, "cap": 650.0}
            continue
        light = median_or(levels.get(LOW_LEVEL, []), percentile_or(all_vals, 25, 100.0))
        normal = median_or(levels.get(NORMAL_LEVEL, []), percentile_or(all_vals, 50, light * 1.8))
        high_source = list(levels.get(HEAVY_LEVEL, []))
        if mode == "tap":
            high_source += list(levels.get(FAST_LEVEL, []))
        high = median_or(high_source, percentile_or(all_vals, 80, normal * 1.6))
        cap = percentile_or(high_source, 90, high * 1.25)
        light, normal, high, cap = enforce_monotonic(light, normal, high, cap)
        fallback[mode] = {"light": light, "normal": normal, "high": high, "cap": cap}
    return fallback


def calibrate_group_anchors(
    labels: list[dict],
    force_t: np.ndarray,
    force_rel: np.ndarray,
    window_s: float,
    stride_s: float,
    trim_s: float,
) -> dict:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in labels:
        if row.get("active") != "1" or row.get("phase") not in ACTIVE_PHASES:
            continue
        level = row.get("force_level", "")
        if level not in (LOW_LEVEL, NORMAL_LEVEL, HEAVY_LEVEL, FAST_LEVEL):
            continue
        metrics = window_metric_p90s(row, force_t, force_rel, window_s=window_s, stride_s=stride_s, trim_s=trim_s)
        if not metrics:
            continue
        grouped[teacher_group_key(row)][level].extend(metrics)

    mode_fallback = summarize_mode_fallback(grouped)
    anchors: dict[str, dict] = {}
    for key, levels in grouped.items():
        mode = key.split("|", 1)[0]
        fb = mode_fallback.get(mode, {"light": 100.0, "normal": 250.0, "high": 500.0, "cap": 650.0})
        all_vals = [v for vals in levels.values() for v in vals]
        light = median_or(levels.get(LOW_LEVEL, []), fb["light"])
        normal = median_or(levels.get(NORMAL_LEVEL, []), fb["normal"])
        high_source = list(levels.get(HEAVY_LEVEL, []))
        if mode == "tap":
            high_source += list(levels.get(FAST_LEVEL, []))
        high = median_or(high_source, fb["high"])
        cap = percentile_or(high_source, 90, max(fb["cap"], percentile_or(all_vals, 90, high * 1.25)))
        light, normal, high, cap = enforce_monotonic(light, normal, high, cap)
        anchors[key] = {
            "mode": mode,
            "levels": {level: [float(v) for v in vals] for level, vals in levels.items()},
            "light_anchor": light,
            "normal_anchor": normal,
            "high_anchor": high,
            "cap_anchor": cap,
        }
    return {"groups": anchors, "mode_fallback": mode_fallback}


def score_from_anchor(metric: float, anchor: dict) -> float:
    points = np.asarray(
        [0.0, anchor["light_anchor"], anchor["normal_anchor"], anchor["high_anchor"], anchor["cap_anchor"]],
        dtype=np.float64,
    )
    values = np.asarray([0.0, 0.20, 0.50, 0.85, 1.0], dtype=np.float64)
    return float(np.clip(np.interp(metric, points, values), 0.0, 1.0))


def state_from_score(score: float) -> str:
    if score >= 0.80:
        return "high"
    if score >= 0.35:
        return "normal"
    return "low"


def teacher_from_metric(row: dict, metric_p90: float, anchors: dict) -> tuple[str, float, str, str]:
    phase = row.get("phase", "")
    if row.get("active") != "1" or phase not in ACTIVE_PHASES:
        return "low", 0.0, "negative_protocol", "none"
    key = teacher_group_key(row)
    anchor = anchors["groups"].get(key)
    if anchor is None:
        mode = row_mode(row)
        fallback = anchors["mode_fallback"].get(mode, {"light": 100.0, "normal": 250.0, "high": 500.0, "cap": 650.0})
        anchor = {
            "light_anchor": fallback["light"],
            "normal_anchor": fallback["normal"],
            "high_anchor": fallback["high"],
            "cap_anchor": fallback["cap"],
        }
        label_source = "fsr_teacher_v2_mode_fallback"
    else:
        label_source = "fsr_teacher_v2_group"
    score = score_from_anchor(metric_p90, anchor)
    return state_from_score(score), score, label_source, key


def build_windows_for_session_v2(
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
    anchors = calibrate_group_anchors(labels, force_t, force_rel, window_s=window_s, stride_s=stride_s, trim_s=trim_s)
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
                state, score, label_source, group_key = teacher_from_metric(row, metric_p90, anchors)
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
                    "teacher_group": group_key,
                    "force_metric_mean": f"{metric_mean:.4f}",
                    "force_metric_p90": f"{metric_p90:.4f}",
                    "force_score": f"{score:.5f}",
                    "force_state": state,
                    "label_source": label_source,
                })
                feats.append(feat)
            t += stride_s
            local_idx += 1

    if not feats:
        raise RuntimeError(f"No windows built for {name}")
    feature_names = [f"f{i}" for i in range(len(feats[0]))]
    meta = {
        "session": name,
        "teacher_version": "phase_target_v2",
        "window_s": window_s,
        "stride_s": stride_s,
        "trim_s": trim_s,
        "fsr_baseline": fsr_base.tolist(),
        "anchors": anchors,
        "score_mapping": {
            "metric_points": ["0", "light_anchor", "normal_anchor", "high_anchor", "cap_anchor"],
            "score_points": [0.0, 0.20, 0.50, 0.85, 1.0],
            "state_cutoffs": {"low_normal": 0.35, "normal_high": 0.80},
        },
    }
    return np.stack(feats).astype(np.float32), rows, feature_names, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Level 2 force-state dataset with v2 teacher labels")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--out-name", default="l2_force_state_s03_s04_v2_windows.csv")
    ap.add_argument("--window-s", type=float, default=0.5)
    ap.add_argument("--stride-s", type=float, default=0.25)
    ap.add_argument("--trim-s", type=float, default=0.5)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_all: list[dict] = []
    feats_all: list[np.ndarray] = []
    metas = []
    feature_names: list[str] | None = None
    for name in args.names:
        x, rows, names_i, meta = build_windows_for_session_v2(
            name=name,
            raw_dir=raw_dir,
            window_s=args.window_s,
            stride_s=args.stride_s,
            trim_s=args.trim_s,
        )
        if feature_names is None:
            feature_names = names_i
        elif feature_names != names_i:
            raise RuntimeError("feature schema mismatch")
        feats_all.append(x)
        rows_all.extend(rows)
        metas.append(meta)

    x_all = np.concatenate(feats_all, axis=0)
    out_csv = out_dir / args.out_name
    fields = list(rows_all[0].keys()) + list(feature_names or [])
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row, feat in zip(rows_all, x_all):
            out = dict(row)
            for name, value in zip(feature_names or [], feat):
                out[name] = f"{float(value):.7g}"
            writer.writerow(out)

    counts = Counter(r["force_state"] for r in rows_all)
    scores = np.asarray([float(r["force_score"]) for r in rows_all], dtype=np.float64)
    meta_json = out_csv.with_suffix(".meta.json")
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump({
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "teacher_version": "phase_target_v2",
            "source_sessions": args.names,
            "window_s": args.window_s,
            "stride_s": args.stride_s,
            "trim_s": args.trim_s,
            "rows": len(rows_all),
            "feature_count": len(feature_names or []),
            "state_counts": dict(counts),
            "score_summary": {
                "mean": float(np.mean(scores)),
                "p50": float(np.percentile(scores, 50)),
                "p80": float(np.percentile(scores, 80)),
                "p90": float(np.percentile(scores, 90)),
                "zero_rate": float(np.mean(scores <= 1e-6)),
                "one_rate": float(np.mean(scores >= 0.999)),
                "high_rate": float(np.mean(scores >= 0.80)),
            },
            "session_meta": metas,
            "notes": [
                "V2 keeps the same EMG+IMU 48-feature schema.",
                "FSR teacher is calibrated per mode/phase/target action group.",
                "Runtime input remains wristband EMG 8ch + IMU 6d.",
                "force_state is low/normal/high, not a vibration decision.",
            ],
        }, f, ensure_ascii=False, indent=2)

    print("\nLevel 2 force-state v2 dataset built")
    print(f"  sessions: {' '.join(args.names)}")
    print(f"  rows:     {len(rows_all)}")
    print(f"  states:   {dict(counts)}")
    print(
        f"  score:    mean={np.mean(scores):.3f} p90={np.percentile(scores, 90):.3f} "
        f"zero={np.mean(scores <= 1e-6):.3f} one={np.mean(scores >= 0.999):.3f}"
    )
    print(f"  csv   -> {out_csv}")
    print(f"  meta  -> {meta_json}")


if __name__ == "__main__":
    main()
