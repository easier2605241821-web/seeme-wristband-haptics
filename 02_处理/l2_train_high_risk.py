#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train/evaluate Level 2 high-exertion risk detectors.

Target task:
    EMG+IMU features -> P(high exertion)

The model does not directly control vibration. Deployment should use a
decision layer: enter when P(high)>0.8 persists for about 500ms; exit when
P(high)<0.5.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from l2_force_state_common import DEFAULT_OUT_DIR, ROOT


DEFAULT_DATASET = DEFAULT_OUT_DIR / "l2_force_state_s03_s04_windows.csv"
DEFAULT_REPORT_DIR = ROOT / "02_处理" / "data" / "l2_high_risk_models"
DEFAULT_LOGISTIC_MODEL = ROOT / "03_推理" / "models" / "l2_high_risk_logistic_s03_s04.json"
DEFAULT_XGB_MODEL = ROOT / "03_推理" / "models" / "l2_high_risk_xgboost_s03_s04.json"


def read_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, list[dict], list[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    feature_names = [k for k in rows[0].keys() if k.startswith("f") and k[1:].isdigit()]
    feature_names = sorted(feature_names, key=lambda s: int(s[1:]))
    x = np.asarray([[float(r[k]) for k in feature_names] for r in rows], dtype=np.float32)
    y = np.asarray([1 if r["force_state"] == "high" else 0 for r in rows], dtype=np.int64)
    return x, y, rows, feature_names


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    l2: float,
    max_iter: int,
    high_weight: float,
) -> dict:
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    z = (x - mean) / std
    xb = np.concatenate([z, np.ones((z.shape[0], 1), dtype=z.dtype)], axis=1).astype(np.float64)
    n, d = xb.shape
    pos = float(np.sum(y == 1))
    neg = float(np.sum(y == 0))
    base_pos_w = n / (2.0 * max(pos, 1.0))
    base_neg_w = n / (2.0 * max(neg, 1.0))
    sample_w = np.where(y == 1, base_pos_w * high_weight, base_neg_w).astype(np.float64)
    sample_w /= np.mean(sample_w)
    y_f = y.astype(np.float64)

    def loss_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = xb @ w
        p = sigmoid(logits)
        ce = -(y_f * np.log(p + 1e-12) + (1.0 - y_f) * np.log(1.0 - p + 1e-12))
        reg_w = w.copy()
        reg_w[-1] = 0.0
        loss = float(np.mean(sample_w * ce) + 0.5 * l2 * np.sum(reg_w * reg_w))
        grad = xb.T @ ((p - y_f) * sample_w) / n + l2 * reg_w
        return loss, grad

    result = minimize(
        fun=lambda w: loss_grad(w),
        x0=np.zeros(d, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-8},
    )
    return {
        "kind": "logistic",
        "mean": mean,
        "std": std,
        "weights": result.x[:-1],
        "bias": float(result.x[-1]),
        "loss": float(result.fun),
        "high_weight": float(high_weight),
        "base_pos_weight": float(base_pos_w),
        "base_neg_weight": float(base_neg_w),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
    }


def predict_logistic(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - model["mean"]) / model["std"]
    return sigmoid(z @ model["weights"] + model["bias"])


def point_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = (prob >= threshold).astype(np.int64)
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    tn = int(np.sum((y_true == 0) & (pred == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    false_high_rate = fp / (fp + tn) if fp + tn else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / max(tp + tn + fp + fn, 1)),
        "high_precision": float(precision),
        "high_recall": float(recall),
        "false_high_rate": float(false_high_rate),
        "confusion": [[tn, fp], [fn, tp]],
    }


def decision_predictions(
    y_true: np.ndarray,
    prob: np.ndarray,
    rows: list[dict],
    enter: float,
    exit_: float,
    confirm_windows: int,
) -> np.ndarray:
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["session"], float(rows[i]["start_s"])))
    pred = np.zeros(len(rows), dtype=np.int64)
    state = 0
    streak = 0
    current_session = None
    for i in order:
        session = rows[i]["session"]
        if session != current_session:
            state = 0
            streak = 0
            current_session = session
        if state == 0:
            if prob[i] > enter:
                streak += 1
                if streak >= confirm_windows:
                    state = 1
            else:
                streak = 0
        else:
            if prob[i] < exit_:
                state = 0
                streak = 0
        pred[i] = state
    return pred


def metrics_from_pred(y_true: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    tn = int(np.sum((y_true == 0) & (pred == 0)))
    return {
        "accuracy": float((tp + tn) / max(tp + tn + fp + fn, 1)),
        "high_precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "high_recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "false_high_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "confusion": [[tn, fp], [fn, tp]],
    }


def evaluate_prob(
    y_true: np.ndarray,
    prob: np.ndarray,
    rows: list[dict],
    thresholds: list[float],
    enter: float,
    exit_: float,
    confirm_windows: int,
) -> dict:
    out = {
        "thresholds": {f"{th:.2f}": point_metrics(y_true, prob, th) for th in thresholds},
    }
    decision_pred = decision_predictions(y_true, prob, rows, enter, exit_, confirm_windows)
    out["decision_layer"] = {
        "enter": float(enter),
        "exit": float(exit_),
        "confirm_windows": int(confirm_windows),
        **metrics_from_pred(y_true, decision_pred),
    }
    return out


def xgboost_available() -> bool:
    return importlib.util.find_spec("xgboost") is not None


def fit_xgboost(x: np.ndarray, y: np.ndarray, scale_pos_weight_mult: float, seed: int) -> object:
    import xgboost as xgb

    pos = max(float(np.sum(y == 1)), 1.0)
    neg = max(float(np.sum(y == 0)), 1.0)
    dtrain = xgb.DMatrix(x, label=y)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "eta": 0.06,
        "max_depth": 2,
        "min_child_weight": 4.0,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "lambda": 6.0,
        "alpha": 0.2,
        "scale_pos_weight": (neg / pos) * scale_pos_weight_mult,
        "seed": seed,
        "nthread": 1,
    }
    return xgb.train(params, dtrain, num_boost_round=90, verbose_eval=False)


def predict_xgboost(model: object, x: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    return np.asarray(model.predict(xgb.DMatrix(x)), dtype=np.float64)


def choose_best(results: list[dict]) -> dict:
    """Prefer recall, but keep false-high somewhat bounded for P0."""
    feasible = [r for r in results if worst_fhr(r) <= 0.20]
    pool = feasible or results
    return max(pool, key=lambda r: (mean_recall(r), mean_precision(r), -worst_fhr(r)))


def mean_recall(result: dict) -> float:
    vals = [split["test"]["thresholds"]["0.80"]["high_recall"] for split in result["splits"]]
    return float(np.mean(vals))


def mean_precision(result: dict) -> float:
    vals = [split["test"]["thresholds"]["0.80"]["high_precision"] for split in result["splits"]]
    return float(np.mean(vals))


def worst_fhr(result: dict) -> float:
    vals = [split["test"]["thresholds"]["0.80"]["false_high_rate"] for split in result["splits"]]
    return float(np.max(vals))


def run_logistic_grid(
    x: np.ndarray,
    y: np.ndarray,
    rows: list[dict],
    sessions: list[str],
    high_weights: list[float],
    l2: float,
    max_iter: int,
    thresholds: list[float],
    enter: float,
    exit_: float,
    confirm_windows: int,
) -> tuple[list[dict], dict]:
    results = []
    for hw in high_weights:
        splits = []
        for train_s, test_s in ((sessions[0], sessions[1]), (sessions[1], sessions[0])):
            train = np.asarray([r["session"] == train_s for r in rows], dtype=bool)
            test = np.asarray([r["session"] == test_s for r in rows], dtype=bool)
            model = fit_logistic(x[train], y[train], l2=l2, max_iter=max_iter, high_weight=hw)
            p_train = predict_logistic(model, x[train])
            p_test = predict_logistic(model, x[test])
            splits.append({
                "name": f"{train_s}_to_{test_s}",
                "train_counts": dict(Counter(int(v) for v in y[train])),
                "test_counts": dict(Counter(int(v) for v in y[test])),
                "train": evaluate_prob(y[train], p_train, [rows[i] for i in np.where(train)[0]], thresholds, enter, exit_, confirm_windows),
                "test": evaluate_prob(y[test], p_test, [rows[i] for i in np.where(test)[0]], thresholds, enter, exit_, confirm_windows),
                "optimizer_success": model["optimizer_success"],
            })
        results.append({
            "model": "logistic",
            "high_weight": hw,
            "l2": l2,
            "splits": splits,
        })
    best = choose_best(results)
    return results, best


def run_xgboost_grid(
    x: np.ndarray,
    y: np.ndarray,
    rows: list[dict],
    sessions: list[str],
    scale_mults: list[float],
    thresholds: list[float],
    enter: float,
    exit_: float,
    confirm_windows: int,
    seed: int,
) -> tuple[list[dict], dict | None]:
    if not xgboost_available():
        return [], None
    results = []
    for mult in scale_mults:
        splits = []
        for train_s, test_s in ((sessions[0], sessions[1]), (sessions[1], sessions[0])):
            train = np.asarray([r["session"] == train_s for r in rows], dtype=bool)
            test = np.asarray([r["session"] == test_s for r in rows], dtype=bool)
            model = fit_xgboost(x[train], y[train], scale_pos_weight_mult=mult, seed=seed)
            p_train = predict_xgboost(model, x[train])
            p_test = predict_xgboost(model, x[test])
            splits.append({
                "name": f"{train_s}_to_{test_s}",
                "train_counts": dict(Counter(int(v) for v in y[train])),
                "test_counts": dict(Counter(int(v) for v in y[test])),
                "train": evaluate_prob(y[train], p_train, [rows[i] for i in np.where(train)[0]], thresholds, enter, exit_, confirm_windows),
                "test": evaluate_prob(y[test], p_test, [rows[i] for i in np.where(test)[0]], thresholds, enter, exit_, confirm_windows),
            })
        results.append({
            "model": "xgboost",
            "scale_pos_weight_mult": mult,
            "splits": splits,
        })
    return results, choose_best(results)


def compact_result(result: dict | None) -> str:
    if not result:
        return "not available"
    rows = []
    for split in result["splits"]:
        th = split["test"]["thresholds"]["0.80"]
        dl = split["test"]["decision_layer"]
        rows.append(
            f"{split['name']} @0.80: P={th['high_precision']:.3f} R={th['high_recall']:.3f} "
            f"FHR={th['false_high_rate']:.3f}; decision: P={dl['high_precision']:.3f} "
            f"R={dl['high_recall']:.3f} FHR={dl['false_high_rate']:.3f}"
        )
    return "\n".join(rows)


def write_report(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("Level 2 high-exertion risk experiment\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Dataset: {payload['dataset']}\n")
        f.write(f"Rows: {payload['rows']}  feature_count: {payload['feature_count']}\n")
        f.write(f"Label: high=force_state high, not_high=low/normal\n")
        f.write(f"Decision layer: P(high)>{payload['decision']['enter']} for "
                f"{payload['decision']['confirm_windows']} windows; exit < {payload['decision']['exit']}\n\n")
        f.write("[Best Logistic]\n")
        f.write(f"high_weight={payload['best_logistic']['high_weight']}\n")
        f.write(compact_result(payload["best_logistic"]) + "\n\n")
        if payload.get("best_xgboost"):
            f.write("[Best XGBoost]\n")
            f.write(f"scale_pos_weight_mult={payload['best_xgboost']['scale_pos_weight_mult']}\n")
            f.write(compact_result(payload["best_xgboost"]) + "\n\n")
        else:
            f.write("[XGBoost]\nnot available in current Python environment\n\n")
        f.write("[Interpretation]\n")
        f.write(payload["interpretation"] + "\n")


def save_logistic_model(path: Path, model: dict, feature_names: list[str], payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "model_name": "SeeMe Level 2 high-risk logistic",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": "EMG+IMU -> P(high exertion)",
        "model_kind": "logistic",
        "classes": ["not_high", "high"],
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "window_s": 0.5,
        "runtime_stride_s": 0.25,
        "standardize_mean": model["mean"].tolist(),
        "standardize_std": model["std"].tolist(),
        "weights": model["weights"].tolist(),
        "bias": model["bias"],
        "high_weight": model["high_weight"],
        "decision_layer": payload["decision"],
        "notes": [
            "Model outputs P(high exertion); vibration is controlled by a separate decision layer.",
            "FSR is used as offline teacher only.",
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Level 2 high-exertion risk detectors")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    ap.add_argument("--out-logistic-model", default=str(DEFAULT_LOGISTIC_MODEL))
    ap.add_argument("--out-xgb-model", default=str(DEFAULT_XGB_MODEL))
    ap.add_argument("--high-weights", nargs="+", type=float, default=[1.0, 2.0, 3.0, 5.0, 8.0, 12.0])
    ap.add_argument("--xgb-scale-mults", nargs="+", type=float, default=[0.5, 1.0, 2.0, 3.0, 5.0])
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--enter-high", type=float, default=0.8)
    ap.add_argument("--exit-high", type=float, default=0.5)
    ap.add_argument("--confirm-windows", type=int, default=2)
    ap.add_argument("--l2", type=float, default=0.05)
    ap.add_argument("--max-iter", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dataset = Path(args.dataset)
    x, y, rows, feature_names = read_dataset(dataset)
    sessions = sorted({r["session"] for r in rows})
    if len(sessions) != 2:
        raise RuntimeError("This P0 experiment expects exactly two sessions for symmetric cross validation")

    logistic_results, best_logistic = run_logistic_grid(
        x, y, rows, sessions, args.high_weights, args.l2, args.max_iter,
        args.thresholds, args.enter_high, args.exit_high, args.confirm_windows,
    )
    xgb_results, best_xgb = run_xgboost_grid(
        x, y, rows, sessions, args.xgb_scale_mults, args.thresholds,
        args.enter_high, args.exit_high, args.confirm_windows, args.seed,
    )

    best_any = best_logistic
    if best_xgb and mean_recall(best_xgb) > mean_recall(best_logistic) + 0.05:
        best_any = best_xgb

    interpretation = (
        "Do not deploy automatically unless both cross-session splits show useful recall "
        "with acceptable false-high rate. Current report should be reviewed before wiring vibration."
    )
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset),
        "rows": int(len(rows)),
        "feature_count": len(feature_names),
        "class_counts": dict(Counter(int(v) for v in y)),
        "decision": {
            "enter": args.enter_high,
            "exit": args.exit_high,
            "confirm_windows": args.confirm_windows,
        },
        "logistic_results": logistic_results,
        "best_logistic": best_logistic,
        "xgboost_available": xgboost_available(),
        "xgboost_results": xgb_results,
        "best_xgboost": best_xgb,
        "recommended_model": best_any["model"],
        "interpretation": interpretation,
    }

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_json = report_dir / "l2_high_risk_report.json"
    report_txt = report_dir / "l2_high_risk_report.txt"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_report(report_txt, payload)

    deploy_train = fit_logistic(x, y, l2=args.l2, max_iter=args.max_iter, high_weight=best_logistic["high_weight"])
    save_logistic_model(Path(args.out_logistic_model), deploy_train, feature_names, payload)
    if best_xgb:
        xgb_model = fit_xgboost(x, y, best_xgb["scale_pos_weight_mult"], seed=args.seed)
        Path(args.out_xgb_model).parent.mkdir(parents=True, exist_ok=True)
        xgb_model.save_model(str(args.out_xgb_model))

    print("\nLevel 2 high-risk experiment")
    print(f"  dataset -> {dataset}")
    print(f"  report  -> {report_txt}")
    print(f"  logistic best high_weight={best_logistic['high_weight']}")
    print(compact_result(best_logistic))
    if best_xgb:
        print(f"  xgboost best scale_pos_weight_mult={best_xgb['scale_pos_weight_mult']}")
        print(compact_result(best_xgb))
    else:
        print("  xgboost unavailable")


if __name__ == "__main__":
    main()
