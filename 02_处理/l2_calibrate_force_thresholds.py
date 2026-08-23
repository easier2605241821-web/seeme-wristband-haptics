#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calibrate Level 2 force_score thresholds for XGBoost regression.

This script does not change the 48-feature schema. It only evaluates how a
trained XGBoost force_score regressor behaves under different runtime
thresholds and causal rolling-average smoothing windows.

Ground truth for "high force risk" is still the offline FSR teacher:
    force_score >= --truth-high
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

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
DEFAULT_REPORT_DIR = ROOT / "02_处理" / "data" / "l2_force_threshold_calibration"
DEFAULT_THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8]
DEFAULT_SMOOTHING_MS = [0, 500, 1000]
STRIDE_S = 0.25


def session_masks(rows: list[dict], session: str) -> np.ndarray:
    return np.asarray([r["session"] == session for r in rows], dtype=bool)


def sorted_indices(rows: list[dict]) -> list[int]:
    return sorted(
        range(len(rows)),
        key=lambda i: (
            rows[i]["session"],
            int(rows[i].get("segment_idx", 0)),
            float(rows[i]["start_s"]),
        ),
    )


def smoothing_window_count(smoothing_ms: int, stride_s: float) -> int:
    if smoothing_ms <= 0:
        return 1
    return max(1, int(round((smoothing_ms / 1000.0) / stride_s)))


def causal_rolling_mean(scores: np.ndarray, rows: list[dict], smoothing_ms: int, stride_s: float) -> np.ndarray:
    """Causal rolling mean, reset per session and segment."""
    n = smoothing_window_count(smoothing_ms, stride_s)
    scores = clip_score(scores)
    if n <= 1:
        return scores

    out = scores.copy()
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[(row["session"], row.get("segment_idx", ""))].append(i)

    for indices in grouped.values():
        indices.sort(key=lambda i: float(rows[i]["start_s"]))
        values = scores[indices]
        csum = np.cumsum(np.insert(values, 0, 0.0))
        for j, idx in enumerate(indices):
            lo = max(0, j - n + 1)
            out[idx] = (csum[j + 1] - csum[lo]) / float(j - lo + 1)
    return out


def binary_metrics_from_scores(y_score: np.ndarray, pred_score: np.ndarray, threshold: float, truth_high: float) -> dict:
    truth = clip_score(y_score) >= truth_high
    pred = clip_score(pred_score) >= threshold
    tp = int(np.sum(truth & pred))
    fp = int(np.sum((~truth) & pred))
    fn = int(np.sum(truth & (~pred)))
    tn = int(np.sum((~truth) & (~pred)))
    return {
        "threshold": float(threshold),
        "truth_high": float(truth_high),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "false_alarm_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "alert_rate": float((tp + fp) / (tp + fp + fn + tn)) if tp + fp + fn + tn else 0.0,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def high_run_metrics(
    y_score: np.ndarray,
    pred_score: np.ndarray,
    rows: list[dict],
    threshold: float,
    truth_high: float,
) -> dict:
    """Measure whether true-high runs are detected, and how late.

    Runs are grouped inside each protocol segment so gaps between trials do not
    become fake continuous events.
    """
    truth = clip_score(y_score) >= truth_high
    pred = clip_score(pred_score) >= threshold
    total = 0
    detected = 0
    delays: list[float] = []

    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[(row["session"], row.get("segment_idx", ""))].append(i)

    for indices in grouped.values():
        indices.sort(key=lambda i: float(rows[i]["start_s"]))
        run: list[int] = []
        prev_start: float | None = None
        for idx in indices:
            start = float(rows[idx]["start_s"])
            is_contiguous = prev_start is None or (start - prev_start) <= STRIDE_S * 1.6
            if truth[idx] and is_contiguous:
                run.append(idx)
            else:
                if run:
                    total += 1
                    hit = next((j for j in run if pred[j]), None)
                    if hit is not None:
                        detected += 1
                        delays.append(max(0.0, float(rows[hit]["start_s"]) - float(rows[run[0]]["start_s"])))
                    run = [idx] if truth[idx] else []
            prev_start = start
        if run:
            total += 1
            hit = next((j for j in run if pred[j]), None)
            if hit is not None:
                detected += 1
                delays.append(max(0.0, float(rows[hit]["start_s"]) - float(rows[run[0]]["start_s"])))

    return {
        "true_high_runs": int(total),
        "detected_high_runs": int(detected),
        "event_recall": float(detected / total) if total else 0.0,
        "mean_delay_s": float(mean(delays)) if delays else None,
        "median_delay_s": float(np.median(delays)) if delays else None,
    }


def evaluate_predictions(
    y_true: np.ndarray,
    pred: np.ndarray,
    rows: list[dict],
    thresholds: list[float],
    smoothing_ms_values: list[int],
    truth_high: float,
    stride_s: float,
) -> list[dict]:
    out: list[dict] = []
    for smoothing_ms in smoothing_ms_values:
        smooth = causal_rolling_mean(pred, rows, smoothing_ms, stride_s)
        for threshold in thresholds:
            point = binary_metrics_from_scores(y_true, smooth, threshold, truth_high)
            event = high_run_metrics(y_true, smooth, rows, threshold, truth_high)
            out.append({
                "smoothing_ms": int(smoothing_ms),
                "smoothing_windows": smoothing_window_count(smoothing_ms, stride_s),
                **point,
                **event,
            })
    return out


def aggregate(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[int, float], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["smoothing_ms"]), float(row["threshold"]))].append(row)

    out: list[dict] = []
    for (smoothing_ms, threshold), items in sorted(grouped.items()):
        conf = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
        total_runs = 0
        detected_runs = 0
        delays: list[float] = []
        for item in items:
            for key in conf:
                conf[key] += int(item["confusion"][key])
            total_runs += int(item["true_high_runs"])
            detected_runs += int(item["detected_high_runs"])
            if item["mean_delay_s"] is not None:
                # Keep one split-level delay value; enough for ranking in this small P0 audit.
                delays.append(float(item["mean_delay_s"]))
        tp, fp, fn, tn = conf["tp"], conf["fp"], conf["fn"], conf["tn"]
        out.append({
            "smoothing_ms": smoothing_ms,
            "threshold": threshold,
            "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
            "false_alarm_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
            "alert_rate": float((tp + fp) / max(1, tp + fp + fn + tn)),
            "event_recall": float(detected_runs / total_runs) if total_runs else 0.0,
            "mean_delay_s": float(mean(delays)) if delays else None,
            "confusion": conf,
        })
    return out


def recommend_strategy(items: list[dict]) -> dict:
    """Pick the least-bad runtime candidate for P0.

    We do not optimize raw accuracy. For a wearable reminder, a high false alarm
    rate quickly destroys the experience, so the first filter is false alarms.
    """
    low_false_alarm = [r for r in items if r["false_alarm_rate"] <= 0.15]
    if low_false_alarm:
        rec = sorted(
            low_false_alarm,
            key=lambda r: (-r["event_recall"], -r["recall"], r["false_alarm_rate"], r["smoothing_ms"]),
        )[0].copy()
        rec["deployment_ready"] = bool(rec["recall"] >= 0.60 and rec["event_recall"] >= 0.75)
        rec["reason"] = "best event recall while false_alarm_rate <= 0.15"
        return rec

    rec = sorted(items, key=lambda r: (-r["recall"], r["false_alarm_rate"], r["smoothing_ms"]))[0].copy()
    rec["deployment_ready"] = False
    rec["reason"] = "no tested setting kept false_alarm_rate <= 0.15"
    return rec


def write_csv(path: Path, items: list[dict]) -> None:
    fields = [
        "scope",
        "split",
        "smoothing_ms",
        "threshold",
        "precision",
        "recall",
        "false_alarm_rate",
        "alert_rate",
        "event_recall",
        "mean_delay_s",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in items:
            conf = item["confusion"]
            row = {
                "scope": item.get("scope", "split"),
                "split": item.get("split", ""),
                "smoothing_ms": item["smoothing_ms"],
                "threshold": item["threshold"],
                "precision": f"{item['precision']:.6f}",
                "recall": f"{item['recall']:.6f}",
                "false_alarm_rate": f"{item['false_alarm_rate']:.6f}",
                "alert_rate": f"{item['alert_rate']:.6f}",
                "event_recall": f"{item['event_recall']:.6f}",
                "mean_delay_s": "" if item["mean_delay_s"] is None else f"{item['mean_delay_s']:.6f}",
                "tn": conf["tn"],
                "fp": conf["fp"],
                "fn": conf["fn"],
                "tp": conf["tp"],
            }
            writer.writerow(row)


def write_report(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("Level 2 force_score threshold calibration\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Dataset: {payload['dataset']}\n")
        f.write(f"Rows: {payload['rows']}  feature_count: {payload['feature_count']}\n")
        f.write(f"Model: XGBoost regression, features unchanged\n")
        f.write(f"Truth high: force_score >= {payload['truth_high']:.2f}\n")
        f.write("Cross-session splits only; no adjacent-window leakage across train/test.\n\n")
        f.write("Aggregate test metrics:\n")
        f.write("smooth_ms,threshold,precision,recall,false_alarm,event_recall,mean_delay_s\n")
        for row in payload["aggregate"]:
            delay = "" if row["mean_delay_s"] is None else f"{row['mean_delay_s']:.3f}"
            f.write(
                f"{row['smoothing_ms']},{row['threshold']:.2f},{row['precision']:.3f},"
                f"{row['recall']:.3f},{row['false_alarm_rate']:.3f},"
                f"{row['event_recall']:.3f},{delay}\n"
            )
        rec = payload["recommended"]
        f.write("\nRecommended candidate:\n")
        f.write(
            f"smooth={rec['smoothing_ms']}ms threshold={rec['threshold']:.2f} "
            f"P={rec['precision']:.3f} R={rec['recall']:.3f} "
            f"false_alarm={rec['false_alarm_rate']:.3f} event_R={rec['event_recall']:.3f}\n"
        )
        f.write(f"deployment_ready={rec['deployment_ready']} reason={rec['reason']}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate XGBoost force_score thresholds")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    ap.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    ap.add_argument("--smoothing-ms", nargs="+", type=int, default=DEFAULT_SMOOTHING_MS)
    ap.add_argument("--truth-high", type=float, default=0.8)
    ap.add_argument("--stride-s", type=float, default=STRIDE_S)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dataset = Path(args.dataset)
    x, y, rows, feature_names = read_dataset(dataset)
    sessions = sorted({r["session"] for r in rows})
    if len(sessions) != 2:
        raise RuntimeError("This calibration expects exactly two sessions")

    split_items: list[dict] = []
    split_regression: list[dict] = []
    for train_session, test_session in ((sessions[0], sessions[1]), (sessions[1], sessions[0])):
        train = session_masks(rows, train_session)
        test = session_masks(rows, test_session)
        rows_test = [rows[i] for i in np.where(test)[0]]
        model = fit_xgboost_regression(x[train], y[train], seed=args.seed)
        pred_test = predict_xgboost(model, x[test])
        split_regression.append({
            "split": f"{train_session}_to_{test_session}",
            **regression_metrics(y[test], pred_test),
        })
        for item in evaluate_predictions(
            y[test],
            pred_test,
            rows_test,
            thresholds=args.thresholds,
            smoothing_ms_values=args.smoothing_ms,
            truth_high=args.truth_high,
            stride_s=args.stride_s,
        ):
            item["scope"] = "split"
            item["split"] = f"{train_session}_to_{test_session}"
            split_items.append(item)

    aggregate_items = aggregate(split_items)
    for item in aggregate_items:
        item["scope"] = "aggregate"
        item["split"] = "cross_session"
    recommended = recommend_strategy(aggregate_items)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset),
        "rows": int(len(rows)),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "model": "xgboost_regression",
        "truth_high": float(args.truth_high),
        "thresholds": args.thresholds,
        "smoothing_ms": args.smoothing_ms,
        "stride_s": float(args.stride_s),
        "splits": split_items,
        "split_regression": split_regression,
        "aggregate": aggregate_items,
        "recommended": recommended,
        "notes": [
            "Feature extraction is unchanged.",
            "Smoothing is causal rolling average over model force_score.",
            "FSR teacher is used only for offline truth-high evaluation.",
        ],
    }

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_json = report_dir / "l2_force_threshold_calibration_report.json"
    report_txt = report_dir / "l2_force_threshold_calibration_report.txt"
    report_csv = report_dir / "l2_force_threshold_calibration_summary.csv"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_report(report_txt, payload)
    write_csv(report_csv, split_items + aggregate_items)

    print("\nLevel 2 force_score threshold calibration")
    print(f"  dataset -> {dataset}")
    print(f"  report  -> {report_txt}")
    print(f"  csv     -> {report_csv}")
    print("\nAggregate test metrics:")
    print("  smooth_ms  th    precision  recall  false_alarm  event_recall")
    for row in aggregate_items:
        print(
            f"  {row['smoothing_ms']:>8}  {row['threshold']:.1f}      "
            f"{row['precision']:.3f}   {row['recall']:.3f}      "
            f"{row['false_alarm_rate']:.3f}        {row['event_recall']:.3f}"
        )
    print("\nRecommended candidate:")
    print(
        f"  smooth={recommended['smoothing_ms']}ms threshold={recommended['threshold']:.2f} "
        f"precision={recommended['precision']:.3f} recall={recommended['recall']:.3f} "
        f"false_alarm={recommended['false_alarm_rate']:.3f} "
        f"event_recall={recommended['event_recall']:.3f} "
        f"deployment_ready={recommended['deployment_ready']}"
    )
    print(f"  reason={recommended['reason']}")


if __name__ == "__main__":
    main()
