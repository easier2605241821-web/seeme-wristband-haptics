#!/usr/bin/env python3
"""验证脚本：检查 EMG 数据是否已减直流（零中心化）

用法：
  # 检查转换后的标准 HDF5（减直流后，每通道均值应 ≈0）
  python verify_dc_removal.py --hdf5 data/demos_weili/weili_demo_01.hdf5

  # 检查原始 weili HDF5（减直流前，展示 DC 偏置有多大）
  python verify_dc_removal.py --hdf5 data/calibration/session_01_raw.hdf5 --raw

判定标准：
  减直流后每通道 |mean| 应 < 1.0 μV；
  减直流前（--raw）每通道 |mean| 通常有几 μV 到几十 μV 的 DC 偏置。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

THRESHOLD_UV = 1.0  # 减直流后允许的残余均值上界


def check_standard(hdf5_path: Path) -> None:
    with h5py.File(hdf5_path, "r") as h5:
        emg = h5["forceband/timeseries/emg"][:]
        src = h5.attrs.get("source", "?")
    means = emg.mean(axis=0)
    print(f"文件: {hdf5_path.name}  (source={src})")
    print(f"EMG 形状: {emg.shape}  (帧数 x 8通道)")
    print()
    print("  通道   均值(μV)   标准差(μV)   判定")
    all_ok = True
    for ch in range(8):
        m, s = means[ch], emg[:, ch].std()
        ok = abs(m) < THRESHOLD_UV
        all_ok = all_ok and ok
        mark = "PASS" if ok else "FAIL"
        print(f"  ch{ch}   {m:8.2f}   {s:9.2f}   {mark}")
    print()
    if all_ok:
        print("[PASS] 全部通道均值 ≈0，减直流已生效。")
    else:
        print("[FAIL] 存在通道均值偏离 0，减直流未生效或未执行。")
        print("       请检查 convert_to_forceband.py 是否已包含减直流步骤。")


def check_raw(hdf5_path: Path) -> None:
    with h5py.File(hdf5_path, "r") as h5:
        emg = h5["weili/timeseries/emg"][:]
    means = emg.mean(axis=0)
    print(f"文件: {hdf5_path.name}  (原始 weili 数据，减直流前)")
    print(f"EMG 形状: {emg.shape}")
    print()
    print("  通道   原始DC偏置(μV)   标准差(μV)")
    for ch in range(8):
        print(f"  ch{ch}   {means[ch]:12.2f}   {emg[:, ch].std():9.2f}")
    print()
    print("   这些就是需要被减掉的 DC 偏置。转换后它们应归零。")


def main():
    parser = argparse.ArgumentParser(description="验证 EMG 是否已减直流")
    parser.add_argument("--hdf5", type=str, required=True, help="HDF5 文件路径")
    parser.add_argument("--raw", action="store_true", help="检查原始 weili HDF5（减直流前）")
    args = parser.parse_args()

    path = Path(args.hdf5)
    if not path.exists():
        print(f"[FAIL] 文件不存在: {path}")
        sys.exit(1)

    if args.raw:
        check_raw(path)
    else:
        check_standard(path)


if __name__ == "__main__":
    main()
