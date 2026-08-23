#!/usr/bin/env python3
"""Train the deployable Level 2 reminder model.

This trains on all supplied Level 2 sessions and saves a compact JSON model for
real-time inference. Validation should be done separately with
``l2_train_baseline.py --train-names ... --test-names ... --label-mode reminder``.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import l2_train_baseline as baseline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "01_采集" / "data" / "calibration"
DEFAULT_OUT_MODEL = ROOT / "03_推理" / "models" / "l2_reminder_s03_s04.json"
DEFAULT_REPORT_DIR = ROOT / "02_处理" / "data" / "l2_deploy"


def _predict_prob(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - model["mean"]) / model["std"]
    xb = np.concatenate([z, np.ones((z.shape[0], 1), dtype=z.dtype)], axis=1).astype(np.float64)
    logits = xb @ model["weights"]
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train deployable Level 2 ok/remind model")
    ap.add_argument("--names", nargs="+", required=True, help="Level 2 sessions to train on, e.g. l2_s03 l2_s04")
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    ap.add_argument("--out-model", default=str(DEFAULT_OUT_MODEL))
    ap.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    ap.add_argument("--window-s", type=float, default=1.0)
    ap.add_argument("--stride-s", type=float, default=0.5)
    ap.add_argument("--l2", type=float, default=0.02)
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--threshold", type=float, default=0.70,
                    help="default real-time p(remind) threshold saved into the model")
    ap.add_argument("--confirm-windows", type=int, default=3)
    ap.add_argument("--release-windows", type=int, default=1)
    args = ap.parse_args()

    baseline.set_label_mode("reminder")
    x, y, rows, feature_names = baseline._build_many_windows(
        names=args.names,
        raw_dir=Path(args.raw_dir),
        window_s=args.window_s,
        stride_s=args.stride_s,
        include_prep_none=False,
    )
    model = baseline._fit_softmax(x, y, l2=args.l2, max_iter=args.max_iter)
    pred = baseline._predict_softmax(model, x)
    cm, per_class, acc = baseline._metrics(y, pred)
    prob = _predict_prob(model, x)

    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": "SeeMe Level 2 reminder",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "train_sessions": args.names,
        "label_mode": "reminder",
        "classes": baseline.CLASSES,
        "remind_class": "remind",
        "feature_names": feature_names,
        "feature_count": int(x.shape[1]),
        "window_s": args.window_s,
        "train_stride_s": args.stride_s,
        "runtime_stride_s": 0.25,
        "model_kind": "softmax",
        "standardize_mean": model["mean"].tolist(),
        "standardize_std": model["std"].tolist(),
        "weights": model["weights"].tolist(),
        "class_weight": model["class_weight"].tolist(),
        "l2": args.l2,
        "optimizer_success": model["optimizer_success"],
        "optimizer_message": model["optimizer_message"],
        "train_accuracy": acc,
        "train_confusion": cm.tolist(),
        "train_per_class": per_class,
        "reminder_threshold": args.threshold,
        "confirm_windows": args.confirm_windows,
        "release_windows": args.release_windows,
        "notes": [
            "FSR is used only during data collection/labeling.",
            "Runtime input is Weili wristband EMG 8ch + IMU 6d only.",
            "ok = rest/negative/light/normal; remind = heavy/fast.",
        ],
    }
    with open(out_model, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / (out_model.stem + "_train_report.txt")
    with open(report, "w", encoding="utf-8") as f:
        f.write(f"Level 2 deploy model: {out_model.name}\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Train sessions: {', '.join(args.names)}\n")
        f.write(f"Windows: {len(rows)}  features: {x.shape[1]}\n")
        f.write(f"Train accuracy: {acc:.3f}\n")
        f.write(f"Threshold: {args.threshold:.2f}\n\n")
        f.write("Confusion matrix (rows=true, cols=pred):\n")
        f.write("," + ",".join(baseline.CLASSES) + "\n")
        for cname, row in zip(baseline.CLASSES, cm):
            f.write(cname + "," + ",".join(str(int(v)) for v in row) + "\n")
        f.write("\nPer-class:\n")
        for item in per_class:
            f.write(
                f"  {item['class']}: precision={item['precision']:.3f}, "
                f"recall={item['recall']:.3f}, f1={item['f1']:.3f}, support={item['support']}\n"
            )

    windows_csv = report_dir / (out_model.stem + "_windows.csv")
    with open(windows_csv, "w", newline="", encoding="utf-8") as f:
        fields = list(rows[0].keys()) + ["pred", "p_remind"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        remind_idx = baseline.CLASSES.index("remind")
        for i, row in enumerate(rows):
            out = dict(row)
            out["start_s"] = f"{float(out['start_s']):.3f}"
            out["end_s"] = f"{float(out['end_s']):.3f}"
            out["pred"] = baseline.CLASSES[int(pred[i])]
            out["p_remind"] = f"{prob[i, remind_idx]:.4f}"
            w.writerow(out)

    print(f"\nLevel 2 deploy model trained")
    print(f"  sessions: {' '.join(args.names)}")
    print(f"  windows:  {len(rows)}")
    print(f"  accuracy: {acc:.3f}")
    print(f"  model  -> {out_model}")
    print(f"  report -> {report}")


if __name__ == "__main__":
    main()
