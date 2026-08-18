"""L2 数据链路验证：打开 demo_00.hdf5，核对结构/形状/值域/滑窗/标签对齐"""
import sys
from pathlib import Path

import h5py
import numpy as np

DATA_DIR = Path(r"F:/aidev/Desktop/深创/ForceBand/data/demos")
demo = DATA_DIR / "demo_00.hdf5"
SPLITS = Path(r"F:/aidev/Desktop/深创/ForceBand/data/splits/demo_val.txt")

print("=" * 60)
print("① HDF5 文件结构")
print("=" * 60)
with h5py.File(demo, "r") as f:
    print("顶层 group:", list(f.keys()))
    grp = f["forceband"]["timeseries"]
    if isinstance(grp, h5py.Group):
        print("timeseries 是 Group，含以下数据集：")
        for k in grp.keys():
            ds = grp[k]
            print(f"   {k:12s} shape={str(ds.shape):18s} dtype={ds.dtype}")
        n = len(grp["timestamps"])
        ts = grp["timestamps"][:]
        emg = grp["emg"][:]
        imu = grp["imu"][:]
        force = grp["force"][:]
    else:
        print("timeseries 是 legacy compound dataset，fields:", grp.dtype.names)
        n = len(grp)
        ts = grp["time"][:]
        emg = grp["emg"][:]
        imu = grp["imu"][:]
        force = grp["force"][:]

print(f"\n样本总数 N = {n}")
dur = ts[-1] - ts[0]
print(f"时间跨度 = {dur:.2f} 秒 → 平均采样率 = {n / dur:.0f} Hz")

print("\n" + "=" * 60)
print("② 各信号值域（验证单位与量纲）")
print("=" * 60)
print(f"timestamps[0:3]  = {ts[:3]}")
print(f"timestamps[-3:]  = {ts[-3:]}")
print(f"EMG   shape={emg.shape}  min={emg.min():.3f} max={emg.max():.3f} mean={emg.mean():.4f} (μV级,肌肉电)")
print(f"IMU   shape={imu.shape}  min={imu.min():.3f} max={imu.max():.3f}")
print(f"  IMU 列含义: quat[4]={imu[0,:4].round(3)} gyro[3]={imu[0,4:7].round(3)} acc[3]={imu[0,7:10].round(3)}")
print(f"FORCE shape={force.shape}  min={force.min():.2f} max={force.max():.2f} mean={force.mean():.2f}")
print(f"  → 原始单位(任意刻度) ÷ 18 = 牛顿: 峰值 {force.max()/18:.2f} N, 均值 {force.mean()/18:.2f} N (指尖力合理范围)")

print("\n" + "=" * 60)
print("③ 滑窗逻辑（window=10000, stride=2500, 与训练一致）")
print("=" * 60)
sys.path.insert(0, str(Path(r"F:/aidev/Desktop/深创/ForceBand")))
from emg2force.data import Emg2ForceDataset  # noqa: E402

ds = Emg2ForceDataset(hdf5_path=demo, window_length=10000, stride=2500)
print(f"demo_00 窗口总数 = {len(ds)}  (理论: {(n-10000)//2500 + 1})")
print(f"前 5 个窗口索引: {ds.windows[:5]}")
print(f"最后 3 个窗口索引: {ds.windows[-3:]}")

print("\n" + "=" * 60)
print("④ 单个样本内容（验证输入/标签/锚点对齐）")
print("=" * 60)
s = ds[0]
print(f"input      shape = {tuple(s['input'].shape)}   [18通道=8EMG+10IMU, 10000时间点]")
print(f"target     shape = {tuple(s['target'].shape)}  [5指力标签: 拇食中环小]")
print(f"prev_force shape = {tuple(s['prev_force'].shape)}  [窗口前一刻5指力, 锚点]")
print(f"window     idx   = {s['window_start_idx']} → {s['window_end_idx']}")
tgt = s['target'][:, :3].numpy()
print(f"target 前3时刻(原始): {tgt.round(2)}")
print(f"target 前3时刻(÷18N): {(tgt/18).round(2)} N")
print(f"prev_force (窗口前一刻5指力, 原始): {s['prev_force'].numpy().round(2)}")
print(f"prev_force (÷18N): {(s['prev_force'].numpy()/18).round(2)} N")

# 关键: EMG 存了24列, data.py 取 1:9 列 → 确认实际进模型的8通道
raw_emg_24 = emg  # (N,24)
used = raw_emg_24[:, 1:9]
print(f"\n⚠️ EMG 原始列数=24, 代码取 1:9 → 实际进模型 {used.shape[1]} 通道")
print(f"   取用列均值: {used.mean(axis=0).round(2)}")
print(f"   未用列均值(第0列/其余): 第0列={raw_emg_24[:,0].mean():.2f}  第9-23列={raw_emg_24[:,9:].mean(axis=0).round(2)}")
print(f"   24列整体 var: {raw_emg_24.var(axis=0).round(2)}")

print("\n" + "=" * 60)
print("⑤ 数据划分（splits/demo_val.txt）")
print("=" * 60)
import re
raw_lines = [x.strip() for x in SPLITS.read_text().strip().splitlines() if x.strip()]
val_ids = sorted(int(m.group(1)) for x in raw_lines if (m := re.search(r"demo_(\d+)\.hdf5", x)))
print(f"demo_val.txt 共 {len(raw_lines)} 行, 提取 {len(val_ids)} 个验证 demo 编号: {val_ids}")
train_ids = [i for i in range(94) if i not in set(val_ids)]
print(f"训练 demo 共 {len(train_ids)} 个: {train_ids}")
print(f"94 总数核对: {len(val_ids) + len(train_ids)} = 94 ✅")

print("\n✅ L2 数据链路验证完成")
