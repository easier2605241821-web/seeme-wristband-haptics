#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit Level 2 force_score teacher labels and XGBoost predictions.

The feature schema is unchanged. This is an offline diagnostic for answering:

1. Does the FSR teacher label high-risk windows in plausible places?
2. Which action groups cause model false alarms or missed high-force events?
3. Do s03 and s04 disagree for the same protocol action?
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from l2_force_state_common import DEFAULT_OUT_DIR, ROOT
from l2_train_force_regression import (
    clip_score,
    fit_xgboost_regression,
    predict_xgboost,
    read_dataset,
    regression_metrics,
)


DEFAULT_DATASET = DEFAULT_OUT_DIR / "l2_force_state_s03_s04_windows.csv"
DEFAULT_REPORT_DIR = ROOT / "02_处理" / "data" / "l2_force_score_audit"
DEFAULT_THRESHOLDS = [0.6, 0.7]


PHASE_COLORS = {
    "S0_rest": "#e8e8e8",
    "S1_single_finger": "#d8ecff",
    "S2_tool_pinch": "#e4f7df",
    "S3_powder_tap": "#fff1cc",
    "S4_negative": "#f2dcf5",
    "S5_rest": "#e8e8e8",
}


def session_masks(rows: list[dict], session: str) -> np.ndarray:
    return np.asarray([r["session"] == session for r in rows], dtype=bool)


def sorted_row_indices(rows: list[dict], indices: np.ndarray | list[int]) -> list[int]:
    return sorted(
        [int(i) for i in indices],
        key=lambda i: (
            rows[i]["session"],
            int(rows[i].get("segment_idx", 0)),
            float(rows[i]["start_s"]),
        ),
    )


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def binary_counts(y_true: np.ndarray, pred: np.ndarray, threshold: float, truth_high: float) -> dict:
    truth = clip_score(y_true) >= truth_high
    alert = clip_score(pred) >= threshold
    tp = int(np.sum(truth & alert))
    fp = int(np.sum((~truth) & alert))
    fn = int(np.sum(truth & (~alert)))
    tn = int(np.sum((~truth) & (~alert)))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def metrics_for_group(
    y_true: np.ndarray,
    pred: np.ndarray,
    thresholds: list[float],
    truth_high: float,
) -> dict:
    y = clip_score(y_true)
    p = clip_score(pred)
    err = p - y
    out = {
        "n": int(len(y)),
        "true_mean": float(np.mean(y)) if len(y) else 0.0,
        "true_p90": float(np.percentile(y, 90)) if len(y) else 0.0,
        "true_high_rate": float(np.mean(y >= truth_high)) if len(y) else 0.0,
        "pred_mean": float(np.mean(p)) if len(p) else 0.0,
        "pred_p90": float(np.percentile(p, 90)) if len(p) else 0.0,
        "mae": float(np.mean(np.abs(err))) if len(err) else 0.0,
        "rmse": float(math.sqrt(np.mean(err * err))) if len(err) else 0.0,
        "corr": pearson(y, p),
    }
    for th in thresholds:
        counts = binary_counts(y, p, th, truth_high)
        tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
        out[f"th{th:.1f}_precision"] = float(tp / (tp + fp)) if tp + fp else 0.0
        out[f"th{th:.1f}_recall"] = float(tp / (tp + fn)) if tp + fn else 0.0
        out[f"th{th:.1f}_false_alarm"] = float(fp / (fp + tn)) if fp + tn else 0.0
        out[f"th{th:.1f}_alert_rate"] = float((tp + fp) / max(1, tp + fp + fn + tn))
        out[f"th{th:.1f}_tn"] = tn
        out[f"th{th:.1f}_fp"] = fp
        out[f"th{th:.1f}_fn"] = fn
        out[f"th{th:.1f}_tp"] = tp
    return out


def predict_cross_session(
    x: np.ndarray,
    y: np.ndarray,
    rows: list[dict],
    sessions: list[str],
    seed: int,
) -> tuple[np.ndarray, list[dict]]:
    pred_cv = np.zeros(len(rows), dtype=np.float64)
    split_metrics: list[dict] = []
    for train_session, test_session in ((sessions[0], sessions[1]), (sessions[1], sessions[0])):
        train = session_masks(rows, train_session)
        test = session_masks(rows, test_session)
        model = fit_xgboost_regression(x[train], y[train], seed=seed)
        pred = clip_score(predict_xgboost(model, x[test]))
        pred_cv[test] = pred
        split_metrics.append({
            "train_session": train_session,
            "test_session": test_session,
            **regression_metrics(y[test], pred),
        })
    return pred_cv, split_metrics


def group_rows(
    y: np.ndarray,
    pred: np.ndarray,
    rows: list[dict],
    thresholds: list[float],
    truth_high: float,
    keys: tuple[str, ...],
) -> list[dict]:
    grouped: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[tuple(row.get(k, "") or "-" for k in keys)].append(i)

    out: list[dict] = []
    for key, idxs in sorted(grouped.items()):
        idx = np.asarray(idxs, dtype=int)
        metrics = metrics_for_group(y[idx], pred[idx], thresholds, truth_high)
        item = {k: v for k, v in zip(keys, key)}
        item.update(metrics)
        out.append(item)
    return out


def write_group_csv(path: Path, items: list[dict], thresholds: list[float]) -> None:
    base_fields = [
        "session",
        "phase",
        "protocol_level",
        "target",
        "mode",
        "n",
        "true_mean",
        "true_p90",
        "true_high_rate",
        "pred_mean",
        "pred_p90",
        "mae",
        "rmse",
        "corr",
    ]
    th_fields: list[str] = []
    for th in thresholds:
        prefix = f"th{th:.1f}"
        th_fields += [
            f"{prefix}_precision",
            f"{prefix}_recall",
            f"{prefix}_false_alarm",
            f"{prefix}_alert_rate",
            f"{prefix}_tn",
            f"{prefix}_fp",
            f"{prefix}_fn",
            f"{prefix}_tp",
        ]
    fields = base_fields + th_fields
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for item in items:
            row = {}
            for field in fields:
                value = item.get(field, "")
                if isinstance(value, float):
                    row[field] = f"{value:.6f}"
                else:
                    row[field] = value
            writer.writerow(row)


def write_windows_csv(path: Path, rows: list[dict], y: np.ndarray, pred: np.ndarray) -> None:
    fields = [
        "session",
        "segment_idx",
        "window_idx",
        "start_s",
        "end_s",
        "phase",
        "task",
        "target",
        "protocol_level",
        "mode",
        "force_metric_p90",
        "force_score",
        "pred_force_score",
        "force_state",
        "expected_fsr",
        "label_source",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i in sorted_row_indices(rows, range(len(rows))):
            row = {field: rows[i].get(field, "") for field in fields}
            row["force_score"] = f"{float(y[i]):.6f}"
            row["pred_force_score"] = f"{float(pred[i]):.6f}"
            writer.writerow(row)


def contiguous_segments(rows: list[dict], indices: list[int]) -> list[tuple[float, float, str]]:
    out: list[tuple[float, float, str]] = []
    if not indices:
        return out
    start = float(rows[indices[0]]["start_s"])
    end = float(rows[indices[0]]["end_s"])
    phase = rows[indices[0]]["phase"]
    seg = rows[indices[0]].get("segment_idx", "")
    for idx in indices[1:]:
        row = rows[idx]
        row_phase = row["phase"]
        row_seg = row.get("segment_idx", "")
        row_start = float(row["start_s"])
        row_end = float(row["end_s"])
        if row_phase == phase and row_seg == seg and row_start <= end + 0.30:
            end = max(end, row_end)
        else:
            out.append((start, end, phase))
            start, end, phase, seg = row_start, row_end, row_phase, row_seg
    out.append((start, end, phase))
    return out


def plot_session_timeline(
    path: Path,
    session: str,
    y: np.ndarray,
    pred: np.ndarray,
    rows: list[dict],
    thresholds: list[float],
) -> None:
    indices = sorted_row_indices(rows, np.where(session_masks(rows, session))[0])
    t = np.asarray([float(rows[i]["start_s"]) for i in indices], dtype=np.float64)
    true = clip_score(y[indices])
    score = clip_score(pred[indices])

    fig, ax = plt.subplots(figsize=(16, 6))
    seen: set[str] = set()
    for start, end, phase in contiguous_segments(rows, indices):
        color = PHASE_COLORS.get(phase, "#eeeeee")
        label = phase if phase not in seen else None
        ax.axvspan(start, end, color=color, alpha=0.38, label=label, linewidth=0)
        seen.add(phase)

    ax.plot(t, true, color="black", lw=1.4, label="FSR teacher force_score")
    ax.plot(t, score, color="#1f77b4", lw=1.1, label="XGBoost predicted force_score")
    high_mask = true >= 0.8
    if np.any(high_mask):
        ax.scatter(t[high_mask], true[high_mask], s=12, color="#d62728", label="teacher high", zorder=4)

    for th in thresholds:
        ax.axhline(th, lw=0.9, ls="--", alpha=0.75, label=f"threshold {th:.1f}")

    ax.set_title(f"Level 2 force_score timeline: {session}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("score")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    dedup: dict[str, object] = {}
    for handle, label in zip(handles, labels):
        if label:
            dedup[label] = handle
    ax.legend(dedup.values(), dedup.keys(), loc="upper right", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scatter(path: Path, y: np.ndarray, pred: np.ndarray, rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    phases = sorted({r["phase"] for r in rows})
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(phases))))
    for color, phase in zip(colors, phases):
        idx = np.asarray([i for i, r in enumerate(rows) if r["phase"] == phase], dtype=int)
        if len(idx) == 0:
            continue
        ax.scatter(y[idx], pred[idx], s=12, alpha=0.55, label=phase, color=color)
    ax.plot([0, 1], [0, 1], color="black", lw=1.0, ls="--")
    ax.axvline(0.8, color="#d62728", lw=0.9, ls=":")
    ax.set_xlabel("FSR teacher force_score")
    ax.set_ylabel("XGBoost predicted force_score")
    ax.set_title("Cross-session predictions")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def find_protocol_mismatches(group_items: list[dict]) -> list[dict]:
    interesting: list[dict] = []
    for item in group_items:
        phase = item.get("phase", "")
        level = item.get("protocol_level", "")
        if phase in ("S0_rest", "S5_rest") or int(item.get("n", 0)) < 10:
            continue
        high_rate = float(item["true_high_rate"])
        if level in ("轻", "负样本") and high_rate > 0.05:
            flag = "light_or_negative_has_high_teacher"
        elif level == "正常" and high_rate > 0.15:
            flag = "normal_has_many_high_teacher"
        elif level in ("重", "快") and high_rate < 0.45:
            flag = "heavy_or_fast_has_low_high_teacher"
        else:
            continue
        row = dict(item)
        row["flag"] = flag
        interesting.append(row)
    return interesting


def write_report(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("Level 2 force_score teacher/model audit\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Dataset: {payload['dataset']}\n")
        f.write(f"Rows: {payload['rows']}  feature_count: {payload['feature_count']}\n")
        f.write("Model: XGBoost regression, cross-session predictions only\n")
        f.write(f"Truth high: force_score >= {payload['truth_high']:.2f}\n\n")
        f.write("Split regression:\n")
        for item in payload["split_regression"]:
            f.write(
                f"  {item['train_session']} -> {item['test_session']}: "
                f"MAE={item['mae']:.3f} RMSE={item['rmse']:.3f} "
                f"R2={item['r2']:.3f} corr={item['pearson']:.3f}\n"
            )

        f.write("\nBy phase:\n")
        for item in payload["by_phase"]:
            f.write(
                f"  {item['session']} | {item['phase']}: n={item['n']} "
                f"true_high={item['true_high_rate']:.3f} pred_p90={item['pred_p90']:.3f} "
                f"MAE={item['mae']:.3f} th0.7_FAR={item['th0.7_false_alarm']:.3f} "
                f"th0.7_R={item['th0.7_recall']:.3f}\n"
            )

        f.write("\nTeacher-label flags:\n")
        if not payload["flags"]:
            f.write("  none\n")
        for item in payload["flags"]:
            f.write(
                f"  {item['flag']}: {item['session']} | {item['phase']} | "
                f"{item['protocol_level']} | {item['target']} "
                f"n={item['n']} true_high={item['true_high_rate']:.3f}\n"
            )

        f.write("\nArtifacts:\n")
        for key, value in payload["artifacts"].items():
            f.write(f"  {key}: {value}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Level 2 force_score labels and predictions")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    ap.add_argument("--truth-high", type=float, default=0.8)
    ap.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dataset = Path(args.dataset)
    out_dir = Path(args.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x, y, rows, feature_names = read_dataset(dataset)
    sessions = sorted({r["session"] for r in rows})
    if len(sessions) != 2:
        raise RuntimeError("This audit expects exactly two sessions")

    pred, split_regression = predict_cross_session(x, y, rows, sessions, args.seed)
    by_phase = group_rows(y, pred, rows, args.thresholds, args.truth_high, ("session", "phase"))
    by_group = group_rows(
        y,
        pred,
        rows,
        args.thresholds,
        args.truth_high,
        ("session", "phase", "protocol_level", "target", "mode"),
    )
    flags = find_protocol_mismatches(by_group)

    windows_csv = out_dir / "l2_force_score_windows_with_predictions.csv"
    group_csv = out_dir / "l2_force_score_group_metrics.csv"
    report_json = out_dir / "l2_force_score_audit_report.json"
    report_txt = out_dir / "l2_force_score_audit_report.txt"
    scatter_png = out_dir / "l2_force_score_scatter.png"

    write_windows_csv(windows_csv, rows, y, pred)
    write_group_csv(group_csv, by_group, args.thresholds)
    plot_scatter(scatter_png, y, pred, rows)

    timeline_paths = {}
    for session in sessions:
        png = out_dir / f"{session}_force_score_timeline.png"
        plot_session_timeline(png, session, y, pred, rows, args.thresholds)
        timeline_paths[session] = str(png)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset),
        "rows": int(len(rows)),
        "feature_count": len(feature_names),
        "truth_high": float(args.truth_high),
        "thresholds": args.thresholds,
        "split_regression": split_regression,
        "by_phase": by_phase,
        "by_group": by_group,
        "flags": flags,
        "artifacts": {
            "windows_csv": str(windows_csv),
            "group_csv": str(group_csv),
            "scatter_png": str(scatter_png),
            **{f"{k}_timeline_png": v for k, v in timeline_paths.items()},
        },
    }
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_report(report_txt, payload)

    print("\nLevel 2 force_score teacher/model audit")
    print(f"  dataset -> {dataset}")
    print(f"  report  -> {report_txt}")
    print(f"  groups  -> {group_csv}")
    print(f"  windows -> {windows_csv}")
    for session, path in timeline_paths.items():
        print(f"  plot {session} -> {path}")
    print(f"  scatter -> {scatter_png}")
    if flags:
        print("\nTeacher-label flags:")
        for item in flags[:12]:
            print(
                f"  {item['flag']}: {item['session']} {item['phase']} "
                f"{item['protocol_level']} {item['target']} "
                f"true_high={item['true_high_rate']:.3f} n={item['n']}"
            )
    else:
        print("\nTeacher-label flags: none")


if __name__ == "__main__":
    main()
