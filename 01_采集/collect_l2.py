#!/usr/bin/env python3
"""Level 2 小数据采集入口。

这是 collect_sync.py --l2 的薄封装：同步采集唯理腕带 EMG/IMU + Arduino FSR，
同时按屏幕提示完成五指力度、化妆捏持、打粉、负样本动作，并保存标签表：

  data/calibration/{name}_raw.hdf5
  data/calibration/{name}_force.csv
  data/calibration/{name}_labels.csv

用法：
  python collect_l2.py --name l2_s01 --emg-port COM4 --force-port COM5
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
COLLECT_SYNC = SCRIPT_DIR / "collect_sync.py"


def main():
    ap = argparse.ArgumentParser(description="Level 2 小数据采集入口")
    ap.add_argument("--name", default="l2_s01", help="session 名，默认 l2_s01")
    ap.add_argument("--emg-port", default=None, help="腕带串口，如 COM4；不填则自动检测")
    ap.add_argument("--force-port", default=None, help="FSR/Nano 串口，如 COM5；不填则自动检测")
    ap.add_argument("--duration", type=float, default=None,
                    help="采集时长；默认使用 Level 2 协议完整时长")
    args = ap.parse_args()

    cmd = [sys.executable, str(COLLECT_SYNC), "--name", args.name, "--l2"]
    if args.duration is not None:
        cmd += ["--duration", str(args.duration)]
    if args.emg_port:
        cmd += ["--emg-port", args.emg_port]
    if args.force_port:
        cmd += ["--force-port", args.force_port]

    print("\n" + "=" * 60)
    print("  SeeMe Level 2 小数据采集")
    print("=" * 60)
    print("  协议：静息 → 准备/动作交替 → 五指轻/正常/重 → 捏持 → 打粉 → 负样本")
    print("  提示：采集时会显示 A0-A4 的 ΔADC；超过 680 基本就是压饱和了")
    print("  输出：raw.hdf5 + force.csv + labels.csv")
    print("=" * 60)
    input("  准备好腕带和 FSR 后，按回车开始（Ctrl+C 退出）...")

    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
