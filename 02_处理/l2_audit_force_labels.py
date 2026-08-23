#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit Level 2 FSR teacher labels for force-state training."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from l2_force_state_common import (
    DEFAULT_OUT_DIR,
    DEFAULT_RAW_DIR,
    build_windows_for_session,
)


def summarize(rows: list[dict]) -> dict:
    by_state = Counter(r["force_state"] for r in rows)
    by_phase = defaultdict(Counter)
    by_protocol = defaultdict(Counter)
    by_source = Counter()
    metrics_by_state = defaultdict(list)
    for r in rows:
        by_phase[r["phase"]][r["force_state"]] += 1
        by_protocol[(r["phase"], r["protocol_level"] or "-")][r["force_state"]] += 1
        by_source[r["label_source"]] += 1
        metrics_by_state[r["force_state"]].append(float(r["force_metric_p90"]))

    metric_summary = {}
    for state, vals in metrics_by_state.items():
        arr = np.asarray(vals, dtype=np.float64)
        metric_summary[state] = {
            "n": int(arr.size),
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "max": float(np.max(arr)),
        }
    return {
        "by_state": dict(by_state),
        "by_phase": {str(k): dict(v) for k, v in by_phase.items()},
        "by_protocol": {str(k): dict(v) for k, v in by_protocol.items()},
        "by_source": dict(by_source),
        "metric_summary": metric_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Level 2 force-state teacher labels")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--window-s", type=float, default=0.5)
    ap.add_argument("--stride-s", type=float, default=0.25)
    ap.add_argument("--trim-s", type=float, default=0.5)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summary = {}
    for name in args.names:
        x, rows, feature_names, meta = build_windows_for_session(
            name=name,
            raw_dir=raw_dir,
            window_s=args.window_s,
            stride_s=args.stride_s,
            trim_s=args.trim_s,
        )
        seg_csv = out_dir / f"{name}_force_state_windows_audit.csv"
        with open(seg_csv, "w", newline="", encoding="utf-8") as f:
            fields = list(rows[0].keys())
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

        summary = summarize(rows)
        summary.update({
            "session": name,
            "windows": len(rows),
            "features": len(feature_names),
            "meta": meta,
            "audit_csv": str(seg_csv),
        })
        all_summary[name] = summary

    out_json = out_dir / "l2_force_state_label_audit.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)

    out_txt = out_dir / "l2_force_state_label_audit.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("Level 2 force-state teacher-label audit\n")
        f.write("=" * 72 + "\n\n")
        for name, summary in all_summary.items():
            f.write(f"[{name}]\n")
            f.write(f"windows={summary['windows']} features={summary['features']}\n")
            f.write(f"state_counts={summary['by_state']}\n")
            f.write(f"label_source={summary['by_source']}\n")
            f.write(f"thresholds={json.dumps(summary['meta']['thresholds'], ensure_ascii=False)}\n")
            f.write("by_phase:\n")
            for phase, counts in summary["by_phase"].items():
                f.write(f"  {phase}: {counts}\n")
            f.write("by_protocol:\n")
            for key, counts in summary["by_protocol"].items():
                f.write(f"  {key}: {counts}\n")
            f.write("\n")

    print("\nLevel 2 force-state label audit")
    print(f"  sessions: {' '.join(args.names)}")
    print(f"  summary -> {out_txt}")
    print(f"  json    -> {out_json}")


if __name__ == "__main__":
    main()
