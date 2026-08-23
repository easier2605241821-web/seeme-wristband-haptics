#!/usr/bin/env python3
"""Level 2 dataset quality check.

Reads the three files produced by ``collect_l2.py``:

  - 01_采集/data/calibration/{name}_raw.hdf5
  - 01_采集/data/calibration/{name}_force.csv
  - 01_采集/data/calibration/{name}_labels.csv

Unlike ``sync_check.py``, this script is label-aware. It does not assume a
beat/grip protocol; it evaluates each Level 2 segment from the labels table.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "01_采集" / "data" / "calibration"
DEFAULT_OUT_DIR = ROOT / "02_处理" / "data" / "l2_check"


def _read_force_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ts = []
    vals = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ts.append(float(row["host_s"]))
            vals.append([float(row[f"a{i}"]) for i in range(8)])
    return np.asarray(ts, dtype=np.float64), np.asarray(vals, dtype=np.float32)


def _read_labels(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _channels(spec: str) -> list[int]:
    return [int(m.group(1)) for m in re.finditer(r"A([0-4])", spec or "")]


def _trimmed_mask(ts: np.ndarray, start: float, end: float) -> np.ndarray:
    dur = max(0.0, end - start)
    trim = min(0.35, dur * 0.20)
    if dur <= 2 * trim + 0.05:
        trim = 0.0
    return (ts >= start + trim) & (ts < end - trim)


def _safe_pct(x: np.ndarray, q: float) -> float:
    if x.size == 0:
        return float("nan")
    return float(np.percentile(x, q))


def _safe_max(x: np.ndarray) -> float:
    if x.size == 0:
        return float("nan")
    return float(np.max(x))


def analyze(name: str, raw_dir: Path, out_dir: Path) -> dict:
    raw_h5 = raw_dir / f"{name}_raw.hdf5"
    force_csv = raw_dir / f"{name}_force.csv"
    labels_csv = raw_dir / f"{name}_labels.csv"
    if not raw_h5.exists() or not force_csv.exists() or not labels_csv.exists():
        raise FileNotFoundError(
            f"Missing Level 2 files for {name}: {raw_h5.name}, {force_csv.name}, {labels_csv.name}"
        )

    labels = _read_labels(labels_csv)
    with h5py.File(raw_h5, "r") as h5:
        emg_t = h5["weili/emg/ts"][:].astype(np.float64)
        emg = h5["weili/emg/data"][:].astype(np.float32)
        imu_t = h5["weili/imu/ts"][:].astype(np.float64)
        imu = h5["weili/imu/data"][:].astype(np.float32)

    force_t, force = _read_force_csv(force_csv)

    # Labels are relative to collection start; raw timestamps include the 3s
    # countdown offset. Align each stream by its first received sample.
    emg_t = emg_t - emg_t[0]
    imu_t = imu_t - imu_t[0]
    force_t = force_t - force_t[0]

    rest0 = labels[0]
    rest_start = float(rest0["start_s"])
    rest_end = float(rest0["end_s"])
    rest_f = _trimmed_mask(force_t, rest_start, rest_end)
    rest_e = _trimmed_mask(emg_t, rest_start, rest_end)
    rest_i = _trimmed_mask(imu_t, rest_start, rest_end)

    fsr_base = np.percentile(force[rest_f, :8], 5, axis=0)
    emg_base = np.median(emg[rest_e], axis=0)
    emg_rest_centered = emg[rest_e] - emg_base
    emg_rest_rms = np.sqrt(np.mean(emg_rest_centered ** 2, axis=0)) + 1e-3
    acc_mag_rest = np.linalg.norm(imu[rest_i, :3], axis=1)
    g0 = float(np.median(acc_mag_rest)) if acc_mag_rest.size else 9.81

    seg_rows: list[dict] = []
    for idx, lab in enumerate(labels):
        start = float(lab["start_s"])
        end = float(lab["end_s"])
        fmask = _trimmed_mask(force_t, start, end)
        emask = _trimmed_mask(emg_t, start, end)
        imask = _trimmed_mask(imu_t, start, end)

        frel = np.maximum(force[fmask, :8] - fsr_base, 0.0) if fmask.any() else np.empty((0, 8))
        fsr_p90 = np.percentile(frel[:, :5], 90, axis=0) if frel.size else np.full(5, np.nan)
        fsr_peak = np.max(frel[:, :5], axis=0) if frel.size else np.full(5, np.nan)
        expected = _channels(lab.get("expected_fsr", ""))
        if expected:
            target_p90 = float(np.mean(fsr_p90[expected]))
            target_peak = float(np.mean(fsr_peak[expected]))
        else:
            target_p90 = float(np.nanmax(fsr_p90)) if np.isfinite(fsr_p90).any() else float("nan")
            target_peak = float(np.nanmax(fsr_peak)) if np.isfinite(fsr_peak).any() else float("nan")
        total_p90 = float(np.nansum(fsr_p90))
        target_share = target_p90 / total_p90 if total_p90 > 1e-6 and expected else float("nan")

        if emask.any():
            ec = emg[emask] - emg_base
            erms = np.sqrt(np.mean(ec ** 2, axis=0))
            emg_ratio = erms / emg_rest_rms
            emg_ratio_max = float(np.max(emg_ratio))
            emg_rms_max = float(np.max(erms))
        else:
            emg_ratio_max = float("nan")
            emg_rms_max = float("nan")

        if imask.any():
            acc_mag = np.linalg.norm(imu[imask, :3], axis=1)
            adyn = np.abs(acc_mag - g0)
            adyn_p90 = _safe_pct(adyn, 90)
            adyn_peak = _safe_max(adyn)
        else:
            adyn_p90 = float("nan")
            adyn_peak = float("nan")

        seg_rows.append({
            "idx": idx,
            "start_s": start,
            "end_s": end,
            "phase": lab.get("phase", ""),
            "task": lab.get("task", ""),
            "target": lab.get("target", ""),
            "force_level": lab.get("force_level", ""),
            "expected_fsr": lab.get("expected_fsr", ""),
            "active": lab.get("active", ""),
            "fsr_target_p90": target_p90,
            "fsr_target_peak": target_peak,
            "fsr_total_p90": total_p90,
            "fsr_target_share": target_share,
            "emg_ratio_max": emg_ratio_max,
            "emg_rms_max_uv": emg_rms_max,
            "imu_adyn_p90": adyn_p90,
            "imu_adyn_peak": adyn_peak,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    seg_csv = out_dir / f"{name}_segments.csv"
    with open(seg_csv, "w", newline="", encoding="utf-8") as f:
        fields = list(seg_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in seg_rows:
            out = dict(row)
            for k, v in out.items():
                if isinstance(v, float):
                    out[k] = "" if math.isnan(v) else f"{v:.4f}"
            w.writerow(out)

    level_order = {"轻": 0, "正常": 1, "重": 2}
    force_groups: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in seg_rows:
        if row["phase"] not in ("S1_single_finger", "S2_tool_pinch"):
            continue
        lvl = row["force_level"]
        if lvl not in level_order:
            continue
        key = (row["phase"], row["task"], row["target"] or row["expected_fsr"])
        force_groups[key][lvl].append(row["fsr_target_p90"])

    ordering_rows = []
    ordering_pass = 0
    ordering_total = 0
    for key, vals in sorted(force_groups.items()):
        if not all(vals.get(l) for l in ("轻", "正常", "重")):
            continue
        med = {l: float(np.median(vals[l])) for l in ("轻", "正常", "重")}
        passed = med["轻"] < med["正常"] < med["重"]
        ordering_total += 1
        ordering_pass += int(passed)
        ordering_rows.append((key, med, passed))

    negative = [r for r in seg_rows if r["phase"] == "S4_negative"]
    tap = [r for r in seg_rows if r["phase"] == "S3_powder_tap"]
    rest = [r for r in seg_rows if r["active"] == "0"]

    report = out_dir / f"{name}_l2_report.txt"
    with open(report, "w", encoding="utf-8") as f:
        f.write(f"Level 2 quality report: {name}\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Files: {raw_h5.name}, {force_csv.name}, {labels_csv.name}\n")
        f.write(f"Duration(label): {labels[-1]['end_s']}s, segments: {len(labels)}\n")
        f.write(f"Samples: EMG={len(emg_t)}, IMU={len(imu_t)}, FSR={len(force_t)}\n")
        f.write(f"FSR baseline A0..A7 p5: {' '.join(f'{x:.1f}' for x in fsr_base)}\n")
        f.write(f"EMG rest RMS centered: {' '.join(f'{x:.2f}' for x in emg_rest_rms)}\n\n")

        f.write("Force-level ordering (target FSR p90):\n")
        for key, med, passed in ordering_rows:
            phase, task, target = key
            mark = "PASS" if passed else "WARN"
            f.write(
                f"  [{mark}] {phase} | {task} | {target}: "
                f"light={med['轻']:.1f}, normal={med['正常']:.1f}, heavy={med['重']:.1f}\n"
            )
        f.write(f"Ordering pass: {ordering_pass}/{ordering_total}\n\n")

        if tap:
            f.write("Powder tap summary:\n")
            for lvl in ("轻", "正常", "重", "快"):
                rows = [r for r in tap if r["force_level"] == lvl]
                if not rows:
                    continue
                f.write(
                    f"  {lvl}: FSRtotal_p90 median={np.median([r['fsr_total_p90'] for r in rows]):.1f}, "
                    f"IMU_adyn_p90 median={np.median([r['imu_adyn_p90'] for r in rows]):.2f}, "
                    f"IMU_peak median={np.median([r['imu_adyn_peak'] for r in rows]):.2f}\n"
                )
            f.write("\n")

        if negative:
            f.write("Negative/action-confound summary:\n")
            for r in negative:
                f.write(
                    f"  {r['task']}: FSRtotal_p90={r['fsr_total_p90']:.1f}, "
                    f"EMG_ratio={r['emg_ratio_max']:.2f}, IMU_adyn_p90={r['imu_adyn_p90']:.2f}\n"
                )
            f.write("\n")

        if rest:
            f.write(
                "Rest segments median: "
                f"FSRtotal_p90={np.median([r['fsr_total_p90'] for r in rest]):.1f}, "
                f"EMG_ratio={np.median([r['emg_ratio_max'] for r in rest]):.2f}, "
                f"IMU_adyn_p90={np.median([r['imu_adyn_p90'] for r in rest]):.2f}\n"
            )

    return {
        "segment_csv": seg_csv,
        "report": report,
        "ordering_pass": ordering_pass,
        "ordering_total": ordering_total,
        "n_segments": len(seg_rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Level 2 label-aware data quality check")
    ap.add_argument("--name", required=True, help="session name, e.g. l2_s01")
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR), help="directory containing raw/force/labels files")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output directory")
    args = ap.parse_args()

    result = analyze(args.name, Path(args.raw_dir), Path(args.out_dir))
    print(f"\nLevel 2 quality check: {args.name}")
    print(f"  segments: {result['n_segments']}")
    print(f"  force ordering: {result['ordering_pass']}/{result['ordering_total']}")
    print(f"  segment csv -> {result['segment_csv']}")
    print(f"  report      -> {result['report']}")


if __name__ == "__main__":
    main()
