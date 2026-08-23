#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train/evaluate a small Level 2 force-state classifier."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from l2_force_state_common import DEFAULT_OUT_DIR, ROOT, STATE_NAMES, STATE_TO_ID


DEFAULT_DATASET = DEFAULT_OUT_DIR / "l2_force_state_s03_s04_windows.csv"
DEFAULT_REPORT_DIR = ROOT / "02_处理" / "data" / "l2_force_state_models"
DEFAULT_MODEL = ROOT / "03_推理" / "models" / "l2_force_state_s03_s04.json"


def read_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, list[dict], list[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    feature_names = [k for k in rows[0].keys() if k.startswith("f") and k[1:].isdigit()]
    feature_names = sorted(feature_names, key=lambda s: int(s[1:]))
    x = np.asarray([[float(r[k]) for k in feature_names] for r in rows], dtype=np.float32)
    y = np.asarray([STATE_TO_ID[r["force_state"]] for r in rows], dtype=np.int64)
    return x, y, rows, feature_names


def fit_softmax(x: np.ndarray, y: np.ndarray, l2: float, max_iter: int) -> dict:
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    z = (x - mean) / std
    xb = np.concatenate([z, np.ones((z.shape[0], 1), dtype=z.dtype)], axis=1).astype(np.float64)
    n, d = xb.shape
    k = len(STATE_NAMES)
    counts = np.bincount(y, minlength=k).astype(np.float64)
    class_w = n / (k * np.maximum(counts, 1.0))
    sample_w = class_w[y]
    sample_w /= np.mean(sample_w)

    def loss_grad(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat.reshape(d, k)
        logits = xb @ w
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        prob = exp / exp.sum(axis=1, keepdims=True)
        ce = -np.log(prob[np.arange(n), y] + 1e-12)
        reg_w = w.copy()
        reg_w[-1, :] = 0.0
        loss = float(np.mean(sample_w * ce) + 0.5 * l2 * np.sum(reg_w * reg_w))
        grad_prob = prob
        grad_prob[np.arange(n), y] -= 1.0
        grad_prob *= sample_w[:, None] / n
        grad = xb.T @ grad_prob + l2 * reg_w
        return loss, grad.ravel()

    result = minimize(
        fun=lambda flat: loss_grad(flat),
        x0=np.zeros((d, k), dtype=np.float64).ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-8},
    )
    return {
        "mean": mean,
        "std": std,
        "weights": result.x.reshape(d, k),
        "class_weight": class_w,
        "loss": float(result.fun),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
    }


def predict_prob(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - model["mean"]) / model["std"]
    xb = np.concatenate([z, np.ones((z.shape[0], 1), dtype=z.dtype)], axis=1).astype(np.float64)
    logits = xb @ model["weights"]
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    k = len(STATE_NAMES)
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    per = []
    for cid, name in enumerate(STATE_NAMES):
        tp = cm[cid, cid]
        fp = cm[:, cid].sum() - tp
        fn = cm[cid, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per.append({
            "class": name,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(cm[cid].sum()),
        })
    high_id = STATE_TO_ID["high"]
    false_high = int(np.sum((y_true != high_id) & (y_pred == high_id)))
    non_high = int(np.sum(y_true != high_id))
    return {
        "accuracy": float(np.mean(y_true == y_pred)) if y_true.size else 0.0,
        "confusion": cm.tolist(),
        "per_class": per,
        "false_high_rate": float(false_high / non_high) if non_high else 0.0,
        "false_high": false_high,
        "non_high": non_high,
    }


def eval_split(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    rows: list[dict],
    train_sessions: list[str],
    test_sessions: list[str],
    l2: float,
    max_iter: int,
) -> dict:
    train_mask = np.asarray([r["session"] in train_sessions for r in rows], dtype=bool)
    test_mask = np.asarray([r["session"] in test_sessions for r in rows], dtype=bool)
    model = fit_softmax(x[train_mask], y[train_mask], l2=l2, max_iter=max_iter)
    pred_train = np.argmax(predict_prob(model, x[train_mask]), axis=1)
    pred_test = np.argmax(predict_prob(model, x[test_mask]), axis=1)
    return {
        "name": name,
        "train_sessions": train_sessions,
        "test_sessions": test_sessions,
        "train_counts": dict(Counter(STATE_NAMES[int(v)] for v in y[train_mask])),
        "test_counts": dict(Counter(STATE_NAMES[int(v)] for v in y[test_mask])),
        "train": metrics(y[train_mask], pred_train),
        "test": metrics(y[test_mask], pred_test),
        "optimizer_success": model["optimizer_success"],
        "optimizer_message": model["optimizer_message"],
    }


def write_report(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("Level 2 force-state model report\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Dataset: {payload['dataset']}\n")
        f.write(f"Classes: {STATE_NAMES}\n")
        f.write(f"Feature count: {payload['feature_count']}\n\n")
        for item in payload["cross_session"]:
            f.write(f"[{item['name']}]\n")
            f.write(f"train={item['train_sessions']} test={item['test_sessions']}\n")
            f.write(f"train_counts={item['train_counts']} test_counts={item['test_counts']}\n")
            f.write(f"train_acc={item['train']['accuracy']:.3f} test_acc={item['test']['accuracy']:.3f}\n")
            f.write(f"test_false_high_rate={item['test']['false_high_rate']:.3f}\n")
            f.write("test confusion rows=true cols=pred:\n")
            f.write("," + ",".join(STATE_NAMES) + "\n")
            for cname, row in zip(STATE_NAMES, item["test"]["confusion"]):
                f.write(cname + "," + ",".join(str(v) for v in row) + "\n")
            f.write("test per-class:\n")
            for m in item["test"]["per_class"]:
                f.write(
                    f"  {m['class']}: precision={m['precision']:.3f}, "
                    f"recall={m['recall']:.3f}, f1={m['f1']:.3f}, support={m['support']}\n"
                )
            f.write("\n")
        allm = payload["train_all_metrics"]
        f.write("[train_all]\n")
        f.write(f"accuracy={allm['accuracy']:.3f} false_high_rate={allm['false_high_rate']:.3f}\n")
        f.write(json.dumps(allm, ensure_ascii=False, indent=2))
        f.write("\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Level 2 force-state softmax model")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--out-model", default=str(DEFAULT_MODEL))
    ap.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    ap.add_argument("--l2", type=float, default=0.05)
    ap.add_argument("--max-iter", type=int, default=600)
    ap.add_argument("--enter-high", type=float, default=0.70)
    ap.add_argument("--exit-high", type=float, default=0.45)
    ap.add_argument("--confirm-windows", type=int, default=2)
    ap.add_argument("--release-windows", type=int, default=2)
    args = ap.parse_args()

    dataset = Path(args.dataset)
    x, y, rows, feature_names = read_dataset(dataset)
    sessions = sorted({r["session"] for r in rows})
    if len(sessions) < 2:
        raise RuntimeError("Need at least two sessions for cross-session evaluation")

    cross = []
    if len(sessions) == 2:
        cross.append(eval_split(f"{sessions[0]}_to_{sessions[1]}", x, y, rows, [sessions[0]], [sessions[1]], args.l2, args.max_iter))
        cross.append(eval_split(f"{sessions[1]}_to_{sessions[0]}", x, y, rows, [sessions[1]], [sessions[0]], args.l2, args.max_iter))
    else:
        for test in sessions:
            train = [s for s in sessions if s != test]
            cross.append(eval_split(f"loo_to_{test}", x, y, rows, train, [test], args.l2, args.max_iter))

    deploy = fit_softmax(x, y, l2=args.l2, max_iter=args.max_iter)
    prob = predict_prob(deploy, x)
    pred = np.argmax(prob, axis=1)
    train_all_metrics = metrics(y, pred)

    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    model_payload = {
        "model_name": "SeeMe Level 2 force-state",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset),
        "train_sessions": sessions,
        "classes": STATE_NAMES,
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "window_s": 0.5,
        "runtime_stride_s": 0.125,
        "model_kind": "softmax",
        "standardize_mean": deploy["mean"].tolist(),
        "standardize_std": deploy["std"].tolist(),
        "weights": deploy["weights"].tolist(),
        "class_weight": deploy["class_weight"].tolist(),
        "l2": args.l2,
        "optimizer_success": deploy["optimizer_success"],
        "optimizer_message": deploy["optimizer_message"],
        "train_all_metrics": train_all_metrics,
        "decision_layer": {
            "enter_high_prob": args.enter_high,
            "exit_high_prob": args.exit_high,
            "confirm_windows": args.confirm_windows,
            "release_windows": args.release_windows,
            "notes": "Model predicts force_state. Vibration decisions must live outside the model.",
        },
    }
    with open(out_model, "w", encoding="utf-8") as f:
        json.dump(model_payload, f, ensure_ascii=False, indent=2)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "dataset": str(dataset),
        "feature_count": len(feature_names),
        "cross_session": cross,
        "train_all_metrics": train_all_metrics,
    }
    report_json = report_dir / "l2_force_state_report.json"
    report_txt = report_dir / "l2_force_state_report.txt"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, ensure_ascii=False, indent=2)
    write_report(report_txt, report_payload)

    print("\nLevel 2 force-state model trained")
    print(f"  dataset -> {dataset}")
    print(f"  model   -> {out_model}")
    print(f"  report  -> {report_txt}")
    for item in cross:
        print(
            f"  {item['name']}: test_acc={item['test']['accuracy']:.3f}, "
            f"high_precision={item['test']['per_class'][STATE_TO_ID['high']]['precision']:.3f}, "
            f"high_recall={item['test']['per_class'][STATE_TO_ID['high']]['recall']:.3f}, "
            f"false_high_rate={item['test']['false_high_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
