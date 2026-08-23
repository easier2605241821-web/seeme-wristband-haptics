#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Robust launcher for the Level 2 real-time reminder.

Keep this file next to the BAT/PS1 shortcuts so path resolution is done by
Python instead of shell string juggling around Chinese directories.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import serial.tools.list_ports


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REALTIME_SCRIPT = ROOT / "03_推理" / "l2_realtime_reminder.py"
MODEL = ROOT / "03_推理" / "models" / "l2_reminder_s03_s04.json"


def list_ports() -> None:
    print("\nAvailable serial ports:")
    for p in serial.tools.list_ports.comports():
        print(f"  {p.device:>6}  {p.description}")


def check() -> int:
    print("=" * 64)
    print("SeeMe Level 2 launcher check")
    print("=" * 64)
    print(f"Launcher: {Path(__file__).resolve()}")
    print(f"Root:     {ROOT}")
    print(f"Python:   {sys.executable}")
    print(f"Script:   {REALTIME_SCRIPT}  [{'OK' if REALTIME_SCRIPT.exists() else 'MISSING'}]")
    print(f"Model:    {MODEL}  [{'OK' if MODEL.exists() else 'MISSING'}]")
    list_ports()
    if not REALTIME_SCRIPT.exists() or not MODEL.exists():
        return 1
    with open(MODEL, "r", encoding="utf-8") as f:
        model = json.load(f)
    print("\nModel summary:")
    print(f"  classes: {model.get('classes')}")
    print(f"  train_sessions: {model.get('train_sessions')}")
    print(f"  feature_count: {model.get('feature_count')}")
    print(f"  threshold: {model.get('reminder_threshold')}")
    print("\nCheck OK.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch SeeMe Level 2 real-time reminder")
    ap.add_argument("--check", action="store_true", help="verify paths/model/ports without opening EMG/Nano")
    ap.add_argument("--emg-port", default="COM4")
    ap.add_argument("--nano-port", default="COM5")
    ap.add_argument("--threshold", default=None)
    ap.add_argument("--no-vibration", action="store_true")
    args = ap.parse_args()

    if args.check:
        return check()

    if not REALTIME_SCRIPT.exists() or not MODEL.exists():
        return check()

    cmd = [
        sys.executable,
        str(REALTIME_SCRIPT),
        "--model",
        str(MODEL),
        "--emg-port",
        args.emg_port,
        "--nano-port",
        args.nano_port,
    ]
    if args.threshold:
        cmd += ["--threshold", args.threshold]
    if args.no_vibration:
        cmd += ["--no-vibration"]

    print("=" * 64)
    print("SeeMe Level 2 - Real-time Reminder")
    print("=" * 64)
    print(f"Script: {REALTIME_SCRIPT}")
    print(f"Model:  {MODEL}")
    print(f"Ports:  EMG={args.emg_port}, Nano={args.nano_port}")
    print("Press Ctrl+C in this window to stop.")
    print("")
    return subprocess.call(cmd, cwd=str(HERE))


if __name__ == "__main__":
    raise SystemExit(main())
