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

import serial
import serial.tools.list_ports


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REALTIME_SCRIPT = ROOT / "03_推理" / "l2_realtime_reminder.py"
MODEL = ROOT / "03_推理" / "models" / "l2_reminder_s03_s04.json"


def list_ports() -> None:
    print("\nAvailable serial ports:")
    for p in serial.tools.list_ports.comports():
        print(f"  {p.device:>6}  {p.description}")


def try_open_port(label: str, port: str, baud: int) -> bool:
    try:
        ser = serial.Serial(port, baud, timeout=0.05)
        ser.reset_input_buffer()
        ser.close()
        print(f"  {label}: {port} @{baud}  OPEN OK")
        return True
    except serial.SerialException as exc:
        print(f"  {label}: {port} @{baud}  OPEN FAILED")
        print(f"    {exc}")
        return False


def check(emg_port: str, nano_port: str) -> int:
    print("=" * 64)
    print("SeeMe Level 2 launcher check")
    print("=" * 64)
    print(f"Launcher: {Path(__file__).resolve()}")
    print(f"Root:     {ROOT}")
    print(f"Python:   {sys.executable}")
    print(f"Script:   {REALTIME_SCRIPT}  [{'OK' if REALTIME_SCRIPT.exists() else 'MISSING'}]")
    print(f"Model:    {MODEL}  [{'OK' if MODEL.exists() else 'MISSING'}]")
    list_ports()
    print("\nPort open check:")
    ports_ok = True
    ports_ok &= try_open_port("EMG+IMU wristband", emg_port, 921600)
    ports_ok &= try_open_port("Nano vibration", nano_port, 250000)
    if not REALTIME_SCRIPT.exists() or not MODEL.exists():
        return 1
    with open(MODEL, "r", encoding="utf-8") as f:
        model = json.load(f)
    print("\nModel summary:")
    print(f"  classes: {model.get('classes')}")
    print(f"  train_sessions: {model.get('train_sessions')}")
    print(f"  feature_count: {model.get('feature_count')}")
    print(f"  threshold: {model.get('reminder_threshold')}")
    if not ports_ok:
        print("\nCheck failed: close old scripts/Arduino Serial Monitor, then unplug/replug USB devices.")
        return 2
    print("\nCheck OK.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch SeeMe Level 2 real-time reminder")
    ap.add_argument("--check", action="store_true", help="verify paths/model/ports without opening EMG/Nano")
    ap.add_argument("--emg-port", default="COM4")
    ap.add_argument("--nano-port", default="COM5")
    ap.add_argument("--threshold", default=None)
    ap.add_argument("--runtime-stride-s", default=None)
    ap.add_argument("--confirm-windows", default=None)
    ap.add_argument("--release-windows", default=None)
    ap.add_argument("--baseline-s", default=None)
    ap.add_argument("--no-vibration", action="store_true")
    args = ap.parse_args()

    if args.check:
        return check(args.emg_port, args.nano_port)

    if not REALTIME_SCRIPT.exists() or not MODEL.exists():
        return check(args.emg_port, args.nano_port)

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
    if args.runtime_stride_s:
        cmd += ["--runtime-stride-s", args.runtime_stride_s]
    if args.confirm_windows:
        cmd += ["--confirm-windows", args.confirm_windows]
    if args.release_windows:
        cmd += ["--release-windows", args.release_windows]
    if args.baseline_s:
        cmd += ["--baseline-s", args.baseline_s]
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
    try:
        return subprocess.call(cmd, cwd=str(HERE))
    except KeyboardInterrupt:
        print("\n[exit] stopped by Ctrl+C")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
