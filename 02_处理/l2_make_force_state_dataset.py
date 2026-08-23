#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build Level 2 force-state windows from EMG+IMU and FSR teacher labels."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from l2_force_state_common import (
    DEFAULT_OUT_DIR,
    DEFAULT_RAW_DIR,
    build_windows_for_session,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Level 2 force-state dataset")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--out-name", default="l2_force_state_s03_s04_windows.csv")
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
        x, rows, names_i, meta = build_windows_for_session(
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
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row, feat in zip(rows_all, x_all):
            out = dict(row)
            for name, value in zip(feature_names or [], feat):
                out[name] = f"{float(value):.7g}"
            w.writerow(out)

    counts = Counter(r["force_state"] for r in rows_all)
    meta_json = out_csv.with_suffix(".meta.json")
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump({
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source_sessions": args.names,
            "window_s": args.window_s,
            "stride_s": args.stride_s,
            "trim_s": args.trim_s,
            "rows": len(rows_all),
            "feature_count": len(feature_names or []),
            "state_counts": dict(counts),
            "session_meta": metas,
            "notes": [
                "FSR is used as an offline teacher only.",
                "Runtime input remains wristband EMG 8ch + IMU 6d.",
                "force_state is low/normal/high, not a vibration decision.",
            ],
        }, f, ensure_ascii=False, indent=2)

    print("\nLevel 2 force-state dataset built")
    print(f"  sessions: {' '.join(args.names)}")
    print(f"  rows:     {len(rows_all)}")
    print(f"  states:   {dict(counts)}")
    print(f"  csv   -> {out_csv}")
    print(f"  meta  -> {meta_json}")


if __name__ == "__main__":
    main()
