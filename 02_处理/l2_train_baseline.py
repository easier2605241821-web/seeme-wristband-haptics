#!/usr/bin/env python3
"""Train/evaluate a tiny Level 2 baseline classifier.

This is intentionally small and dependency-light: no sklearn, no torch. It
extracts 1-second EMG+IMU windows from a Level 2 session and trains a
standardized nearest-centroid classifier. The goal is a fast sanity check:
can the wristband signal separate no-reminder/light/normal/heavy/fast states?

Inputs are the files produced by collect_l2.py:
  01_采集/data/calibration/{name}_raw.hdf5
  01_采集/data/calibration/{name}_labels.csv

Outputs:
  02_处理/data/l2_baseline/{name}_report.txt
  02_处理/data/l2_baseline/{name}_windows.csv
  02_处理/data/l2_baseline/{name}_centroid_model.json
  02_处理/data/l2_baseline/{name}_confusion.png
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "01_采集" / "data" / "calibration"
DEFAULT_OUT_DIR = ROOT / "02_处理" / "data" / "l2_baseline"

CLASSES = ["none", "light", "normal", "heavy", "fast"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
LEVEL_TO_CLASS = {"轻": "light", "正常": "normal", "重": "heavy", "快": "fast"}
NEGATIVE_CLASS = "none"


def set_label_mode(mode: str) -> None:
    """Select the target taxonomy before extracting labels."""
    global CLASSES, CLASS_TO_ID, LEVEL_TO_CLASS, NEGATIVE_CLASS
    if mode == "5class":
        CLASSES = ["none", "light", "normal", "heavy", "fast"]
        LEVEL_TO_CLASS = {"轻": "light", "正常": "normal", "重": "heavy", "快": "fast"}
        NEGATIVE_CLASS = "none"
    elif mode == "reminder":
        CLASSES = ["ok", "remind"]
        LEVEL_TO_CLASS = {"轻": "ok", "正常": "ok", "重": "remind", "快": "remind"}
        NEGATIVE_CLASS = "ok"
    else:
        raise ValueError(f"unknown label mode: {mode}")
    CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def _read_labels(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _trimmed_bounds(start: float, end: float) -> tuple[float, float]:
    dur = max(0.0, end - start)
    trim = min(0.35, dur * 0.20)
    if dur <= 2 * trim + 0.05:
        trim = 0.0
    return start + trim, end - trim


def _window_label(row: dict, include_prep_none: bool) -> str | None:
    if row.get("phase") == "prep_next_trial" and not include_prep_none:
        return None
    if row.get("active") != "1":
        return NEGATIVE_CLASS
    if row.get("phase") == "S4_negative":
        return NEGATIVE_CLASS
    return LEVEL_TO_CLASS.get(row.get("force_level", ""), NEGATIVE_CLASS)


def _safe_pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if x.size else 0.0


def _extract_feature(
    emg_t: np.ndarray,
    emg: np.ndarray,
    imu_t: np.ndarray,
    imu: np.ndarray,
    start: float,
    end: float,
    emg_base: np.ndarray,
    g0: float,
) -> np.ndarray | None:
    emask = (emg_t >= start) & (emg_t < end)
    imask = (imu_t >= start) & (imu_t < end)
    if emask.sum() < 20 or imask.sum() < 8:
        return None

    ec = emg[emask] - emg_base
    abs_ec = np.abs(ec)
    feats: list[float] = []

    # 8ch EMG envelope-ish features.
    rms = np.sqrt(np.mean(ec ** 2, axis=0))
    feats.extend(rms.tolist())
    feats.extend(np.mean(abs_ec, axis=0).tolist())
    feats.extend(np.percentile(abs_ec, 90, axis=0).tolist())
    feats.extend(np.max(abs_ec, axis=0).tolist())
    feats.append(float(np.max(rms)))
    feats.append(float(np.sum(rms)))

    # IMU dynamic features.
    iv = imu[imask]
    acc = iv[:, :3]
    gyro = iv[:, 3:]
    acc_mag = np.linalg.norm(acc, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)
    adyn = np.abs(acc_mag - g0)
    for vec in (adyn, gyro_mag):
        feats.extend([
            float(np.mean(vec)),
            _safe_pct(vec, 90),
            float(np.max(vec)) if vec.size else 0.0,
            float(np.std(vec)),
        ])
    feats.extend(np.std(acc, axis=0).tolist())
    feats.extend(np.std(gyro, axis=0).tolist())

    return np.asarray(feats, dtype=np.float32)


def _build_windows(
    name: str,
    raw_dir: Path,
    window_s: float,
    stride_s: float,
    include_prep_none: bool,
) -> tuple[np.ndarray, np.ndarray, list[dict], list[str]]:
    raw_h5 = raw_dir / f"{name}_raw.hdf5"
    labels_csv = raw_dir / f"{name}_labels.csv"
    if not raw_h5.exists() or not labels_csv.exists():
        raise FileNotFoundError(f"Missing Level 2 raw/labels for {name}")

    labels = _read_labels(labels_csv)
    with h5py.File(raw_h5, "r") as h5:
        emg_t = h5["weili/emg/ts"][:].astype(np.float64)
        emg = h5["weili/emg/data"][:].astype(np.float32)
        imu_t = h5["weili/imu/ts"][:].astype(np.float64)
        imu = h5["weili/imu/data"][:].astype(np.float32)

    emg_t = emg_t - emg_t[0]
    imu_t = imu_t - imu_t[0]

    rest0 = labels[0]
    rb0, rb1 = _trimmed_bounds(float(rest0["start_s"]), float(rest0["end_s"]))
    rest_e = (emg_t >= rb0) & (emg_t < rb1)
    rest_i = (imu_t >= rb0) & (imu_t < rb1)
    emg_base = np.median(emg[rest_e], axis=0)
    g0 = float(np.median(np.linalg.norm(imu[rest_i, :3], axis=1))) if rest_i.any() else 9.81

    rows: list[dict] = []
    feats: list[np.ndarray] = []
    y: list[int] = []

    for seg_idx, lab in enumerate(labels):
        label = _window_label(lab, include_prep_none)
        if label is None:
            continue
        start, end = _trimmed_bounds(float(lab["start_s"]), float(lab["end_s"]))
        if end - start < window_s * 0.75:
            continue
        t = start
        local_idx = 0
        while t + window_s <= end + 1e-9:
            feat = _extract_feature(emg_t, emg, imu_t, imu, t, t + window_s, emg_base, g0)
            if feat is not None:
                feats.append(feat)
                y.append(CLASS_TO_ID[label])
                rows.append({
                    "session": name,
                    "segment_idx": seg_idx,
                    "window_idx": local_idx,
                    "start_s": t,
                    "end_s": t + window_s,
                    "phase": lab.get("phase", ""),
                    "task": lab.get("task", ""),
                    "target": lab.get("target", ""),
                    "force_level": lab.get("force_level", ""),
                    "label": label,
                })
            t += stride_s
            local_idx += 1

    if not feats:
        raise RuntimeError("No usable windows extracted")
    feature_names = [f"f{i}" for i in range(len(feats[0]))]
    return np.stack(feats), np.asarray(y, dtype=np.int64), rows, feature_names


def _build_many_windows(
    names: list[str],
    raw_dir: Path,
    window_s: float,
    stride_s: float,
    include_prep_none: bool,
) -> tuple[np.ndarray, np.ndarray, list[dict], list[str]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    rows_all: list[dict] = []
    feature_names: list[str] | None = None
    for name in names:
        x, y, rows, names_i = _build_windows(name, raw_dir, window_s, stride_s, include_prep_none)
        xs.append(x)
        ys.append(y)
        rows_all.extend(rows)
        if feature_names is None:
            feature_names = names_i
        elif feature_names != names_i:
            raise RuntimeError("Feature schema mismatch between sessions")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), rows_all, feature_names or []


def _split_by_segment(rows: list[dict], val_every: int) -> tuple[np.ndarray, np.ndarray]:
    class_to_segments: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        seg = int(r["segment_idx"])
        label = r["label"]
        if seg not in class_to_segments[label]:
            class_to_segments[label].append(seg)

    val_segments: set[int] = set()
    for label, segs in class_to_segments.items():
        segs = sorted(segs)
        if len(segs) >= val_every:
            val_segments.update(segs[val_every - 1::val_every])
        elif len(segs) >= 2:
            val_segments.add(segs[-1])

    train_idx = []
    val_idx = []
    for i, r in enumerate(rows):
        if int(r["segment_idx"]) in val_segments:
            val_idx.append(i)
        else:
            train_idx.append(i)
    return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


def _fit_centroid(x: np.ndarray, y: np.ndarray) -> dict:
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    z = (x - mean) / std
    centroids = []
    for cid in range(len(CLASSES)):
        mask = y == cid
        if not mask.any():
            centroids.append(np.full(z.shape[1], np.nan, dtype=np.float32))
        else:
            centroids.append(z[mask].mean(axis=0))
    return {"mean": mean, "std": std, "centroids": np.stack(centroids)}


def _fit_softmax(x: np.ndarray, y: np.ndarray, l2: float, max_iter: int) -> dict:
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    z = (x - mean) / std
    xb = np.concatenate([z, np.ones((z.shape[0], 1), dtype=z.dtype)], axis=1).astype(np.float64)
    n, d = xb.shape
    k = len(CLASSES)
    counts = np.bincount(y, minlength=k).astype(np.float64)
    class_w = n / (k * np.maximum(counts, 1.0))
    sample_w = class_w[y]
    sample_w = sample_w / np.mean(sample_w)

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

    init = np.zeros((d, k), dtype=np.float64).ravel()
    result = minimize(
        fun=lambda flat: loss_grad(flat),
        x0=init,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-8},
    )
    weights = result.x.reshape(d, k)
    return {
        "mean": mean,
        "std": std,
        "weights": weights,
        "loss": float(result.fun),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "class_weight": class_w,
    }


def _predict_centroid(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - model["mean"]) / model["std"]
    centroids = model["centroids"]
    valid = np.isfinite(centroids).all(axis=1)
    dist = np.full((len(x), len(CLASSES)), np.inf, dtype=np.float64)
    for cid in np.where(valid)[0]:
        d = z - centroids[cid]
        dist[:, cid] = np.sum(d * d, axis=1)
    return np.argmin(dist, axis=1)


def _predict_softmax(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - model["mean"]) / model["std"]
    xb = np.concatenate([z, np.ones((z.shape[0], 1), dtype=z.dtype)], axis=1).astype(np.float64)
    logits = xb @ model["weights"]
    return np.argmax(logits, axis=1)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, list[dict], float]:
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    per_class = []
    for cid, name in enumerate(CLASSES):
        tp = cm[cid, cid]
        fp = cm[:, cid].sum() - tp
        fn = cm[cid, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"class": name, "precision": precision, "recall": recall, "f1": f1, "support": int(cm[cid].sum())})
    acc = float(np.mean(y_true == y_pred)) if y_true.size else 0.0
    return cm, per_class, acc


def _write_confusion_png(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(
    name: str,
    raw_dir: Path,
    out_dir: Path,
    window_s: float,
    stride_s: float,
    val_every: int,
    include_prep_none: bool,
    model_kind: str,
    l2: float,
    max_iter: int,
    train_names: list[str] | None = None,
    test_names: list[str] | None = None,
    label_mode: str = "5class",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_label = "val"
    if train_names or test_names:
        if not train_names or not test_names:
            raise RuntimeError("--train-names and --test-names must be used together")
        run_id = f"{'_'.join(train_names)}_to_{'_'.join(test_names)}"
        x_train, y_train, train_rows, feature_names = _build_many_windows(
            train_names, raw_dir, window_s, stride_s, include_prep_none
        )
        x_val, y_val, val_rows, feature_names_val = _build_many_windows(
            test_names, raw_dir, window_s, stride_s, include_prep_none
        )
        if feature_names != feature_names_val:
            raise RuntimeError("Feature schema mismatch between train/test sessions")
        x = np.concatenate([x_train, x_val], axis=0)
        y = np.concatenate([y_train, y_val], axis=0)
        rows = train_rows + val_rows
        train_idx = np.arange(len(train_rows), dtype=np.int64)
        val_idx = np.arange(len(train_rows), len(rows), dtype=np.int64)
        eval_label = "test"
    else:
        run_id = name
        x, y, rows, feature_names = _build_windows(name, raw_dir, window_s, stride_s, include_prep_none)
        train_idx, val_idx = _split_by_segment(rows, val_every)
    if label_mode != "5class":
        run_id = f"{run_id}_{label_mode}"
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise RuntimeError("Train/val split is empty; collect another session or adjust --val-every")

    if model_kind == "centroid":
        model = _fit_centroid(x[train_idx], y[train_idx])
        predictor = _predict_centroid
    elif model_kind == "softmax":
        model = _fit_softmax(x[train_idx], y[train_idx], l2=l2, max_iter=max_iter)
        predictor = _predict_softmax
    else:
        raise ValueError(f"unknown model kind: {model_kind}")

    pred_train = predictor(model, x[train_idx])
    pred_val = predictor(model, x[val_idx])
    cm_train, per_train, acc_train = _metrics(y[train_idx], pred_train)
    cm_val, per_val, acc_val = _metrics(y[val_idx], pred_val)

    split = np.full(len(rows), "train", dtype=object)
    split[val_idx] = eval_label
    win_csv = out_dir / f"{run_id}_windows.csv"
    with open(win_csv, "w", newline="", encoding="utf-8") as f:
        fields = list(rows[0].keys()) + ["split", "pred"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        pred_all = predictor(model, x)
        for i, row in enumerate(rows):
            out = dict(row)
            out["start_s"] = f"{float(out['start_s']):.3f}"
            out["end_s"] = f"{float(out['end_s']):.3f}"
            out["split"] = split[i]
            out["pred"] = CLASSES[int(pred_all[i])]
            w.writerow(out)

    model_json = out_dir / f"{run_id}_{model_kind}_model.json"
    with open(model_json, "w", encoding="utf-8") as f:
        json.dump({
            "session": run_id,
            "train_sessions": train_names or [name],
            "test_sessions": test_names or [],
            "label_mode": label_mode,
            "classes": CLASSES,
            "feature_names": feature_names,
            "window_s": window_s,
            "stride_s": stride_s,
            "model_kind": model_kind,
            "standardize_mean": model["mean"].tolist(),
            "standardize_std": model["std"].tolist(),
            "centroids": model.get("centroids", np.empty((0, 0))).tolist(),
            "weights": model.get("weights", np.empty((0, 0))).tolist(),
            "optimizer_success": model.get("optimizer_success", None),
            "optimizer_message": model.get("optimizer_message", ""),
            "class_weight": model.get("class_weight", np.ones(len(CLASSES))).tolist(),
        }, f, ensure_ascii=False, indent=2)

    png = out_dir / f"{run_id}_confusion.png"
    _write_confusion_png(cm_val, png)

    report = out_dir / f"{run_id}_report.txt"
    with open(report, "w", encoding="utf-8") as f:
        f.write(f"Level 2 baseline classifier: {run_id}\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Model: {model_kind} over 1s EMG+IMU features\n")
        f.write(f"Label mode: {label_mode}\n")
        if test_names:
            f.write(f"Split: cross-session train={train_names} test={test_names}.\n\n")
        else:
            f.write("Split: segment-level holdout inside one session; use as smoke test, not final proof.\n\n")
        f.write(f"Prep segments included as none: {include_prep_none}\n")
        if model_kind == "softmax":
            f.write(
                f"Softmax optimizer: success={model.get('optimizer_success')} "
                f"loss={model.get('loss', math.nan):.4f} message={model.get('optimizer_message')}\n"
            )
        f.write(f"Windows: total={len(rows)}, train={len(train_idx)}, {eval_label}={len(val_idx)}\n")
        f.write(f"Train accuracy: {acc_train:.3f}\n")
        f.write(f"{eval_label.title()} accuracy:   {acc_val:.3f}\n\n")
        f.write(f"{eval_label.title()} confusion matrix (rows=true, cols=pred):\n")
        f.write("," + ",".join(CLASSES) + "\n")
        for cname, row in zip(CLASSES, cm_val):
            f.write(cname + "," + ",".join(str(int(v)) for v in row) + "\n")
        f.write(f"\n{eval_label.title()} per-class metrics:\n")
        for m in per_val:
            f.write(
                f"  {m['class']}: precision={m['precision']:.3f}, "
                f"recall={m['recall']:.3f}, f1={m['f1']:.3f}, support={m['support']}\n"
            )
        f.write("\nNotes:\n")
        f.write("- If none vs heavy/fast is separable, Level 2 has enough signal for a demo reminder model.\n")
        f.write("- Cross-session results are the meaningful gate before building real-time reminder logic.\n")

    return {
        "report": report,
        "windows_csv": win_csv,
        "model_json": model_json,
        "confusion_png": png,
        "acc_train": acc_train,
        "acc_val": acc_val,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "eval_label": eval_label,
        "run_id": run_id,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a tiny Level 2 baseline classifier")
    ap.add_argument("--name", default=None, help="single session name, e.g. l2_s03")
    ap.add_argument("--train-names", nargs="+", default=None,
                    help="cross-session mode: one or more training sessions")
    ap.add_argument("--test-names", nargs="+", default=None,
                    help="cross-session mode: one or more held-out test sessions")
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--window-s", type=float, default=1.0)
    ap.add_argument("--stride-s", type=float, default=0.5)
    ap.add_argument("--val-every", type=int, default=3, help="hold out every Nth segment per class")
    ap.add_argument("--include-prep-none", action="store_true",
                    help="include prep_next_trial windows as none; default excludes them because prep can contain early contact")
    ap.add_argument("--model", choices=["softmax", "centroid"], default="softmax")
    ap.add_argument("--label-mode", choices=["5class", "reminder"], default="5class",
                    help="5class = none/light/normal/heavy/fast; reminder = ok vs heavy-or-fast")
    ap.add_argument("--l2", type=float, default=0.02, help="softmax L2 regularization")
    ap.add_argument("--max-iter", type=int, default=500, help="softmax optimizer iterations")
    args = ap.parse_args()
    if not args.name and not args.train_names:
        ap.error("provide --name for single-session mode, or --train-names and --test-names for cross-session mode")
    if bool(args.train_names) != bool(args.test_names):
        ap.error("--train-names and --test-names must be used together")
    set_label_mode(args.label_mode)

    result = run(
        name=args.name or "_cross_session",
        raw_dir=Path(args.raw_dir),
        out_dir=Path(args.out_dir),
        window_s=args.window_s,
        stride_s=args.stride_s,
        val_every=max(2, args.val_every),
        include_prep_none=args.include_prep_none,
        model_kind=args.model,
        l2=args.l2,
        max_iter=args.max_iter,
        train_names=args.train_names,
        test_names=args.test_names,
        label_mode=args.label_mode,
    )
    print(f"\nLevel 2 baseline: {result['run_id']}")
    print(f"  train windows: {result['n_train']}")
    print(f"  {result['eval_label']} windows:   {result['n_val']}")
    print(f"  train acc:     {result['acc_train']:.3f}")
    print(f"  {result['eval_label']} acc:       {result['acc_val']:.3f}")
    print(f"  report      -> {result['report']}")
    print(f"  windows csv -> {result['windows_csv']}")
    print(f"  model       -> {result['model_json']}")
    print(f"  confusion   -> {result['confusion_png']}")


if __name__ == "__main__":
    main()
