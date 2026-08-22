#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""calibrate_fsr.py — FSR 砝码标定（ADC → 力值 N）

分三步，逐步执行：
  1) baseline：空载基线，记录各通道悬空 ADC0（约 19，近零读数）
  2) sweep   ：5 传感器 × 5 砝码逐点采样（支持断点续采，中断不丢已采点）
  3) fit     ：拟合/查表，输出 calib_table.npz（5×1024，ADC→力值 N 查表）

用法:
  python calibrate_fsr.py --stage baseline
  python calibrate_fsr.py --stage sweep
  python calibrate_fsr.py --stage fit

砝码：10 / 20 / 50 / 100 / 200 g，压在各圆片 FSR 正中央。
"""
import argparse
import os
import time

import numpy as np
import serial

PORT = "COM5"
BAUD = 250000
CALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib")

# 5 个 FSR 接线：A0=小指, A1=无名指, A2=中指, A3=食指, A4=拇指（右手掌从右往左）
CHANNELS = [("A0", "小指"), ("A1", "无名指"), ("A2", "中指"),
            ("A3", "食指"), ("A4", "拇指")]
MASSES_G = [10, 20, 50, 100, 200]      # 砝码克数
G = 9.80665                            # 重力加速度 m/s^2
POINT_SECONDS = 6.0                    # 每点采样秒数（取后 60% 时间窗中位数）
PREP_SECONDS = 6.0                     # 每点采样前的准备倒计时（放砝码、调整、手离开）


def force_n(g):
    return g * G / 1000.0


def open_serial():
    ser = serial.Serial(PORT, BAUD, timeout=0.2)
    time.sleep(0.6)
    ser.reset_input_buffer()
    return ser


def read_rows(ser, seconds):
    rows = []
    t0 = time.time()
    while time.time() - t0 < seconds:
        line = ser.readline().decode(errors="ignore").strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) != 9:
            continue
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            continue
        rows.append(vals)
    return rows


def countdown(seconds, label):
    for i in range(int(seconds), 0, -1):
        print(f"  ⏳ {label} {i} 秒 ...", end="\r", flush=True)
        time.sleep(1)
    print(" " * 60, end="\r", flush=True)


def sample_median(ser, ch_name, weight_g, seconds=POINT_SECONDS, prep=PREP_SECONDS):
    print(f"\n▶ [{ch_name}] 放 {weight_g}g 砝码（圆片正中央，放稳后手离开）",
          flush=True)
    countdown(prep, "放砝码倒计时")
    print(f"  ▶ 开始采 {int(seconds)} 秒，请保持不动", flush=True)
    rows = read_rows(ser, seconds)
    if len(rows) < 20:
        print("  ⚠️ 采样行数过少（可能串口中断），跳过此点")
        return None
    arr = np.array(rows)
    tail = arr[int(len(arr) * 0.4):, 1:6]   # 后 60% 时间窗，取 A0-A4 五通道
    med = np.median(tail, axis=0)           # (5,)
    print(f"    → 中位数 ADC: {np.round(med).astype(int)}")
    return med


def stage_baseline():
    os.makedirs(CALIB_DIR, exist_ok=True)
    ser = open_serial()
    print("【Step 1/3 空载基线】请勿按压任何传感器，采 8s ...", flush=True)
    rows = read_rows(ser, 8.0)
    ser.close()
    if len(rows) < 20:
        print("❌ 未读到数据，检查 COM5 连接与固件")
        return
    arr = np.array(rows)[:, 1:6]
    adc0 = np.median(arr, axis=0)
    np.savez(os.path.join(CALIB_DIR, "baseline.npz"), adc0=adc0)
    print("\n=== 空载基线 ADC0（悬空读数，应接近 19 左右）===")
    for (name, finger), v in zip(CHANNELS, adc0):
        print(f"  {name} {finger}: {v:.1f}")
    print("\n✅ 基线已存 calib/baseline.npz")
    print("下一步：确认基线正常后，运行 --stage sweep 逐点采砝码")


def stage_sweep(reset=False):
    os.makedirs(CALIB_DIR, exist_ok=True)
    base_path = os.path.join(CALIB_DIR, "baseline.npz")
    if not os.path.exists(base_path):
        print("❌ 请先跑 --stage baseline")
        return
    adc0 = np.load(base_path)["adc0"]       # (5,)

    pts_path = os.path.join(CALIB_DIR, "points.npz")
    if reset and os.path.exists(pts_path):
        os.remove(pts_path)
        print("♻️ 已清空 points.npz，从头重新标定 25 点\n", flush=True)

    adc_pts = np.zeros((5, len(MASSES_G)))
    done = np.zeros((5, len(MASSES_G)), dtype=bool)
    if os.path.exists(pts_path):
        d = np.load(pts_path)
        if "adc" in d:
            adc_pts = d["adc"].copy()
            done = d["done"].copy() if "done" in d else (adc_pts > 0)

    ser = open_serial()
    print("【Step 2/3 逐点标定】每个传感器依次压 10/20/50/100/200g，共 25 点",
          flush=True)
    print("  提示：砝码轻放在圆片正中央，每次接触位置/面积保持一致\n", flush=True)
    for ci, (name, finger) in enumerate(CHANNELS):
        for mi, g in enumerate(MASSES_G):
            if done[ci, mi]:
                print(f"  ↷ [{name} {finger}] {g}g 已采，跳过 (ADC={adc_pts[ci, mi]:.0f})")
                continue
            med = sample_median(ser, f"{name} {finger}", g)
            if med is None:
                print(f"  ⚠️ 点 {name}-{g}g 未采到，先跳过（重跑本命令可续采）")
                continue
            adc_pts[ci, mi] = med[ci]
            done[ci, mi] = True
            np.savez(pts_path, adc=adc_pts, done=done, adc0=adc0,
                     masses_g=np.array(MASSES_G))
            print(f"    [已存] {name} {finger} {g}g → ADC={med[ci]:.0f}")
    ser.close()

    print("\n=== 标定采样汇总 ===")
    for ci, (name, finger) in enumerate(CHANNELS):
        seg = "  ".join(f"{g}g→{adc_pts[ci, mi]:.0f}"
                        for mi, g in enumerate(MASSES_G))
        print(f"  {name} {finger}: {seg}")
    missing = int((~done).sum())
    if missing:
        print(f"\n⚠️ 还有 {missing} 个点未采，重跑 --stage sweep 可续采")
    else:
        print("\n✅ 25 点全部采齐。下一步：--stage fit 拟合曲线")


def stage_fit():
    pts_path = os.path.join(CALIB_DIR, "points.npz")
    if not os.path.exists(pts_path):
        print("❌ 请先跑 --stage sweep")
        return
    d = np.load(pts_path)
    adc_pts = d["adc"]                       # (5,5)
    masses_g = d["masses_g"]                 # (5,)
    adc0 = d["adc0"]                         # (5,)

    table = np.zeros((5, 1024), dtype=np.float32)
    grid = np.arange(1024, dtype=np.float32)

    print("=== 拟合结果（ADC → 力值 N）===")
    for ci, (name, finger) in enumerate(CHANNELS):
        x = np.concatenate([[adc0[ci]], adc_pts[ci, :]])        # 6 点 ADC
        y = np.concatenate([[0.0], [force_n(g) for g in masses_g]])  # 6 点力 N
        order = np.argsort(x)
        x = x[order]
        y = y[order]
        # 去掉 x 非严格递增的重复点
        keep = np.ones(len(x), dtype=bool)
        for i in range(1, len(x)):
            if x[i] <= x[i - 1]:
                keep[i] = False
        x = x[keep]
        y = y[keep]
        t = np.interp(grid, x, y)
        t = np.clip(t, 0.0, float(y.max()))
        table[ci] = t

        print(f"\n  {name} {finger}  基线 ADC={adc0[ci]:.0f}")
        for g, a in zip(masses_g, adc_pts[ci]):
            print(f"    {g:>3}g → ADC {a:6.1f}  = {force_n(g) * 1000:6.1f} mN")
        print(f"    满量程 200g ≈ {force_n(200) * 1000:.0f} mN")

    np.savez(os.path.join(CALIB_DIR, "calib_table.npz"), table=table, adc0=adc0)
    print("\n✅ 查表已存 calib/calib_table.npz（shape 5×1024，ADC→力值 N）")
    print("   采集脚本可 load 此表，把 A0-A4 的 ADC 实时转力值")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["baseline", "sweep", "fit"])
    ap.add_argument("--reset", action="store_true",
                    help="清空已采的砝码点，从头重新标定 25 点")
    args = ap.parse_args()
    if args.stage == "baseline":
        stage_baseline()
    elif args.stage == "sweep":
        stage_sweep(reset=args.reset)
    elif args.stage == "fit":
        stage_fit()
