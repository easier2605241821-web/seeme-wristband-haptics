#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Level 2 force_score regression experiments.

Target:
    EMG+IMU features -> force_score in [0, 1]

FSR is only an offline teacher. Runtime vibration should be controlled by a
decision layer over force_score, never directly by the regression model.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from l2_force_state_common import DEFAULT_OUT_DIR, ROOT


DEFAULT_DATASET = DEFAULT_OUT_DIR / "l2_force_state_s03_s04_windows.csv"
DEFAULT_REPORT_DIR = ROOT / "02_处理" / "data" / "l2_force_regression_models"
DEFAULT_RIDGE_MODEL = ROOT / "03_推理" / "models" / "l2_force_score_ridge_s03_s04.json"
DEFAULT_XGB_MODEL = ROOT / "03_推理" / "models" / "l2_force_score_xgboost_s03_s04.json"
DEFAULT_RF_MODEL = ROOT / "03_推理" / "models" / "l2_force_score_rf_s03_s04.joblib"
DEFAULT_RF_META = ROOT / "03_推理" / "models" / "l2_force_score_rf_s03_s04_meta.json"


def read_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, list[dict], list[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    feature_names = [k for k in rows[0].keys() if k.startswith("f") and k[1:].isdigit()]
    feature_names = sorted(feature_names, key=lambda s: int(s[1:]))
    x = np.asarray([[float(r[k]) for k in feature_names] for r in rows], dtype=np.float32)
    y = np.asarray([float(r["force_score"]) for r in rows], dtype=np.float32)
    return x, y, rows, feature_names


def clip_score(y: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(y, dtype=np.float64), 0.0, 1.0)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    pred = clip_score(y_pred)
    y = clip_score(y_true)
    err = pred - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    denom = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(err * err) / denom) if denom > 1e-12 else 0.0
    if np.std(y) > 1e-12 and np.std(pred) > 1e-12:
        corr = float(np.corrcoef(y, pred)[0, 1])
    else:
        corr = 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2, "pearson": corr}


def decision_predictions(
    scores: np.ndarray,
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
    scores = clip_score(scores)
    for i in order:
        session = rows[i]["session"]
        if session != current_session:
            state = 0
            streak = 0
            current_session = session
        if state == 0:
            if scores[i] > enter:
                streak += 1
                if streak >= confirm_windows:
                    state = 1
            else:
                streak = 0
        else:
            if scores[i] < exit_:
                state = 0
                streak = 0
        pred[i] = state
    return pred


def binary_metrics(y_true_score: np.ndarray, y_pred_score: np.ndarray, rows: list[dict], enter: float, exit_: float, confirm_windows: int) -> dict:
    truth = (clip_score(y_true_score) > enter).astype(np.int64)
    pred = decision_predictions(y_pred_score, rows, enter, exit_, confirm_windows)
    tp = int(np.sum((truth == 1) & (pred == 1)))
    fp = int(np.sum((truth == 0) & (pred == 1)))
    fn = int(np.sum((truth == 1) & (pred == 0)))
    tn = int(np.sum((truth == 0) & (pred == 0)))
    return {
        "enter": float(enter),
        "exit": float(exit_),
        "confirm_windows": int(confirm_windows),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "false_high_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "confusion": [[tn, fp], [fn, tp]],
    }


def fit_ridge(x: np.ndarray, y: np.ndarray, l2: float) -> dict:
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    z = (x - mean) / std
    xb = np.concatenate([z, np.ones((len(z), 1), dtype=z.dtype)], axis=1).astype(np.float64)
    reg = np.eye(xb.shape[1], dtype=np.float64) * l2
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xb.T @ xb + reg, xb.T @ y.astype(np.float64))
    return {"mean": mean, "std": std, "weights": w[:-1], "bias": float(w[-1]), "l2": float(l2)}


def predict_ridge(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - model["mean"]) / model["std"]
    return z @ model["weights"] + model["bias"]


def fit_rms_rule(x: np.ndarray, y: np.ndarray) -> dict:
    # f33 is EMG sum RMS in the shared 48-feature schema.
    rms_sum = x[:, 33].astype(np.float64)
    low_anchor = float(np.percentile(rms_sum[y <= 0.25], 20)) if np.any(y <= 0.25) else float(np.percentile(rms_sum, 10))
    high_anchor = float(np.percentile(rms_sum[y >= 0.80], 50)) if np.any(y >= 0.80) else float(np.percentile(rms_sum, 90))
    if high_anchor <= low_anchor + 1e-6:
        high_anchor = low_anchor + max(1.0, abs(low_anchor) * 0.25)
    return {"kind": "rms_sum_rule", "feature": "f33_emg_sum_rms", "low_anchor": low_anchor, "high_anchor": high_anchor}


def predict_rms_rule(model: dict, x: np.ndarray) -> np.ndarray:
    rms_sum = x[:, 33].astype(np.float64)
    return (rms_sum - model["low_anchor"]) / (model["high_anchor"] - model["low_anchor"])


def fit_xgboost_regression(x: np.ndarray, y: np.ndarray, seed: int) -> xgb.Booster:
    dtrain = xgb.DMatrix(x, label=y)
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "eta": 0.045,
        "max_depth": 2,
        "min_child_weight": 5.0,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "lambda": 8.0,
        "alpha": 0.3,
        "seed": seed,
        "nthread": 1,
    }
    return xgb.train(params, dtrain, num_boost_round=140, verbose_eval=False)


def predict_xgboost(model: xgb.Booster, x: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(xgb.DMatrix(x)), dtype=np.float64)


def fit_random_forest(x: np.ndarray, y: np.ndarray, seed: int) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=240,
        max_depth=5,
        min_samples_leaf=8,
        max_features=0.75,
        random_state=seed,
        n_jobs=1,
    )
    model.fit(x, y)
    return model


def evaluate_split(
    model_name: str,
    train_session: str,
    test_session: str,
    y_train: np.ndarray,
    p_train: np.ndarray,
    rows_train: list[dict],
    y_test: np.ndarray,
    p_test: np.ndarray,
    rows_test: list[dict],
    enter: float,
    exit_: float,
    confirm_windows: int,
) -> dict:
    return {
        "model": model_name,
        "name": f"{train_session}_to_{test_session}",
        "train_session": train_session,
        "test_session": test_session,
        "train": {
            "regression": regression_metrics(y_train, p_train),
            "decision": binary_metrics(y_train, p_train, rows_train, enter, exit_, confirm_windows),
        },
        "test": {
            "regression": regression_metrics(y_test, p_test),
            "decision": binary_metrics(y_test, p_test, rows_test, enter, exit_, confirm_windows),
        },
    }


def session_masks(rows: list[dict], session: str) -> np.ndarray:
    return np.asarray([r["session"] == session for r in rows], dtype=bool)


def run_cross_session(
    x: np.ndarray,
    y: np.ndarray,
    rows: list[dict],
    sessions: list[str],
    enter: float,
    exit_: float,
    confirm_windows: int,
    ridge_l2: float,
    seed: int,
) -> tuple[dict, dict]:
    all_results: dict[str, list[dict]] = {"rms_rule": [], "ridge": [], "random_forest": [], "xgboost": []}
    deploy_models: dict[str, object] = {}

    for train_session, test_session in ((sessions[0], sessions[1]), (sessions[1], sessions[0])):
        train = session_masks(rows, train_session)
        test = session_masks(rows, test_session)
        rows_train = [rows[i] for i in np.where(train)[0]]
        rows_test = [rows[i] for i in np.where(test)[0]]

        rms = fit_rms_rule(x[train], y[train])
        all_results["rms_rule"].append(evaluate_split(
            "rms_rule", train_session, test_session,
            y[train], predict_rms_rule(rms, x[train]), rows_train,
            y[test], predict_rms_rule(rms, x[test]), rows_test,
            enter, exit_, confirm_windows,
        ))

        ridge = fit_ridge(x[train], y[train], ridge_l2)
        all_results["ridge"].append(evaluate_split(
            "ridge", train_session, test_session,
            y[train], predict_ridge(ridge, x[train]), rows_train,
            y[test], predict_ridge(ridge, x[test]), rows_test,
            enter, exit_, confirm_windows,
        ))

        rf = fit_random_forest(x[train], y[train], seed)
        all_results["random_forest"].append(evaluate_split(
            "random_forest", train_session, test_session,
            y[train], rf.predict(x[train]), rows_train,
            y[test], rf.predict(x[test]), rows_test,
            enter, exit_, confirm_windows,
        ))

        xgb_model = fit_xgboost_regression(x[train], y[train], seed)
        all_results["xgboost"].append(evaluate_split(
            "xgboost", train_session, test_session,
            y[train], predict_xgboost(xgb_model, x[train]), rows_train,
            y[test], predict_xgboost(xgb_model, x[test]), rows_test,
            enter, exit_, confirm_windows,
        ))

    deploy_models["rms_rule"] = fit_rms_rule(x, y)
    deploy_models["ridge"] = fit_ridge(x, y, ridge_l2)
    deploy_models["random_forest"] = fit_random_forest(x, y, seed)
    deploy_models["xgboost"] = fit_xgboost_regression(x, y, seed)
    return all_results, deploy_models


def aggregate(results: list[dict]) -> dict:
    vals = [r["test"]["regression"] for r in results]
    decs = [r["test"]["decision"] for r in results]
    return {
        "mae": float(np.mean([v["mae"] for v in vals])),
        "rmse": float(np.mean([v["rmse"] for v in vals])),
        "r2": float(np.mean([v["r2"] for v in vals])),
        "pearson": float(np.mean([v["pearson"] for v in vals])),
        "decision_precision": float(np.mean([d["precision"] for d in decs])),
        "decision_recall": float(np.mean([d["recall"] for d in decs])),
        "decision_false_high_rate": float(np.mean([d["false_high_rate"] for d in decs])),
    }


def write_report(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("Level 2 force_score regression experiment\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Dataset: {payload['dataset']}\n")
        f.write(f"Rows: {payload['rows']}  feature_count: {payload['feature_count']}\n")
        f.write("Target: force_score [0,1] generated from smoothed, baseline-corrected, normalized FSR teacher\n")
        f.write(
            f"Decision layer: score>{payload['decision']['enter']} for "
            f"{payload['decision']['confirm_windows']} windows; exit<{payload['decision']['exit']}\n\n"
        )
        f.write("Cross-session aggregate (test only):\n")
        f.write("model,MAE,RMSE,R2,pearson,decision_precision,decision_recall,false_high_rate\n")
        for name, agg in payload["aggregate"].items():
            f.write(
                f"{name},{agg['mae']:.4f},{agg['rmse']:.4f},{agg['r2']:.4f},{agg['pearson']:.4f},"
                f"{agg['decision_precision']:.4f},{agg['decision_recall']:.4f},{agg['decision_false_high_rate']:.4f}\n"
            )
        f.write("\nPer split:\n")
        for name, items in payload["results"].items():
            f.write(f"\n[{name}]\n")
            for item in items:
                reg = item["test"]["regression"]
                dec = item["test"]["decision"]
                f.write(
                    f"{item['name']}: MAE={reg['mae']:.4f} RMSE={reg['rmse']:.4f} "
                    f"R2={reg['r2']:.4f} corr={reg['pearson']:.4f}; "
                    f"decision P={dec['precision']:.4f} R={dec['recall']:.4f} FHR={dec['false_high_rate']:.4f}\n"
                )
        f.write("\nInterpretation:\n")
        f.write(payload["interpretation"] + "\n")


def save_ridge(path: Path, model: dict, feature_names: list[str], payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "model_name": "SeeMe Level 2 force_score ridge",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": "EMG+IMU -> force_score [0,1]",
        "model_kind": "ridge_regression",
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "window_s": 0.5,
        "runtime_stride_s": 0.25,
        "standardize_mean": model["mean"].tolist(),
        "standardize_std": model["std"].tolist(),
        "weights": model["weights"].tolist(),
        "bias": model["bias"],
        "l2": model["l2"],
        "decision_layer": payload["decision"],
        "notes": [
            "Model outputs force_score. Vibration decisions must stay in the decision layer.",
            "FSR is used as offline teacher only.",
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def save_rf_meta(path: Path, feature_names: list[str], payload: dict) -> None:
    out = {
        "model_name": "SeeMe Level 2 force_score random forest",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_kind": "random_forest_regression",
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "window_s": 0.5,
        "runtime_stride_s": 0.25,
        "decision_layer": payload["decision"],
        "model_file": str(DEFAULT_RF_MODEL),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train/evaluate Level 2 force_score regression models")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    ap.add_argument("--out-ridge-model", default=str(DEFAULT_RIDGE_MODEL))
    ap.add_argument("--out-xgb-model", default=str(DEFAULT_XGB_MODEL))
    ap.add_argument("--out-rf-model", default=str(DEFAULT_RF_MODEL))
    ap.add_argument("--out-rf-meta", default=str(DEFAULT_RF_META))
    ap.add_argument("--enter-score", type=float, default=0.8)
    ap.add_argument("--exit-score", type=float, default=0.5)
    ap.add_argument("--confirm-windows", type=int, default=2)
    ap.add_argument("--ridge-l2", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dataset = Path(args.dataset)
    x, y, rows, feature_names = read_dataset(dataset)
    sessions = sorted({r["session"] for r in rows})
    if len(sessions) != 2:
        raise RuntimeError("This P0 experiment expects exactly two sessions")

    results, deploy_models = run_cross_session(
        x, y, rows, sessions,
        enter=args.enter_score,
        exit_=args.exit_score,
        confirm_windows=args.confirm_windows,
        ridge_l2=args.ridge_l2,
        seed=args.seed,
    )
    aggregate_results = {name: aggregate(items) for name, items in results.items()}
    interpretation = (
        "Regression avoids hard high/not_high label boundaries, but deployment should wait unless "
        "cross-session correlation and decision-layer false-high/recall are acceptable."
    )
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset),
        "rows": int(len(rows)),
        "feature_count": len(feature_names),
        "target_summary": {
            "mean": float(np.mean(y)),
            "std": float(np.std(y)),
            "p50": float(np.percentile(y, 50)),
            "p80": float(np.percentile(y, 80)),
            "p90": float(np.percentile(y, 90)),
            "counts_by_force_state": dict(Counter(r["force_state"] for r in rows)),
        },
        "decision": {
            "enter": args.enter_score,
            "exit": args.exit_score,
            "confirm_windows": args.confirm_windows,
        },
        "results": results,
        "aggregate": aggregate_results,
        "interpretation": interpretation,
    }

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_json = report_dir / "l2_force_regression_report.json"
    report_txt = report_dir / "l2_force_regression_report.txt"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_report(report_txt, payload)

    save_ridge(Path(args.out_ridge_model), deploy_models["ridge"], feature_names, payload)
    Path(args.out_xgb_model).parent.mkdir(parents=True, exist_ok=True)
    deploy_models["xgboost"].save_model(str(args.out_xgb_model))
    joblib.dump(deploy_models["random_forest"], args.out_rf_model)
    save_rf_meta(Path(args.out_rf_meta), feature_names, payload)

    print("\nLevel 2 force_score regression experiment")
    print(f"  dataset -> {dataset}")
    print(f"  report  -> {report_txt}")
    for name, agg in aggregate_results.items():
        print(
            f"  {name}: MAE={agg['mae']:.3f} RMSE={agg['rmse']:.3f} "
            f"R2={agg['r2']:.3f} corr={agg['pearson']:.3f} "
            f"decision_R={agg['decision_recall']:.3f} FHR={agg['decision_false_high_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
