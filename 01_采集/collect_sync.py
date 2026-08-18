#!/usr/bin/env python3
"""
双串口同步采集：唯理 EMG 腕带 + Arduino FSR 力传感器

同时读取两个串口：
  - CP2102（唯理腕带）：921600 波特率，二进制协议，EMG 8ch + IMU 6 轴
  - Arduino Nano（FSR 力传感器）：115200 波特率，文本 CSV，5 通道 ADC 原始值

输出（保存在 data/calibration/ 下）：
  session_01_raw.hdf5  → 唯理原始数据（EMG 8ch μV, IMU raw acc+gyro, timestamps）
  session_01_force.csv → Arduino 力传感器读数（timestamps, 5ch ADC raw）

用法：
  python collect_sync.py --name session_01 --duration 25
  python collect_sync.py --name session_01 --duration 25 --emg-port COM5 --force-port COM6

依赖（pip install 即可）：
  pip install pyserial numpy h5py
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import serial
import serial.tools.list_ports

# ═══════════════════════════════════════════════════════════════════
# 配置区
# ═══════════════════════════════════════════════════════════════════

EMG_BAUD = 921600
FORCE_BAUD = 115200
FRAME_HEADER = b"\xD2\xD2\xD2"
EMG_MARKER = b"\xAA"
IMU_MARKER = b"\xBB"
EMG_FRAME_LEN = 29
IMU_FRAME_LEN = 29
EMG_SCALE = 0.001      # 24-bit raw → μV
GYRO_SCALE = 0.0012    # 16-bit raw → rad/s
ACC_SCALE = 0.0005978  # 16-bit raw → m/s²


def parse_emg_frame(data: bytes) -> list[float]:
    """解析 AA 帧：8 通道 24-bit 有符号 → μV"""
    vals = []
    for ch in range(8):
        offset = 5 + ch * 3
        raw = int.from_bytes(data[offset:offset + 3], "big", signed=True)
        vals.append(raw * EMG_SCALE)
    return vals


def parse_imu_frame(data: bytes) -> tuple[list[float], list[float]]:
    """解析 BB 帧：前3ch 陀螺仪 rad/s, 后3ch 加速度 m/s²"""
    vals = []
    for ch in range(6):
        offset = 5 + ch * 2
        raw = int.from_bytes(data[offset:offset + 2], "big", signed=True)
        vals.append(raw)
    gyro = [v * GYRO_SCALE for v in vals[:3]]
    acc = [v * ACC_SCALE for v in vals[3:]]
    return gyro, acc


def list_ports():
    """列出所有可用串口"""
    print("可用串口：")
    for p in serial.tools.list_ports.comports():
        print(f"  {p.device} — {p.description} [{p.manufacturer or '未知'}]")


def auto_detect_cp2102() -> str | None:
    """自动检测 CP2102"""
    for p in serial.tools.list_ports.comports():
        if "CP210" in p.description or "Silicon Labs" in (p.manufacturer or ""):
            return p.device
    return None


def auto_detect_arduino() -> str | None:
    """自动检测 Arduino"""
    for p in serial.tools.list_ports.comports():
        desc = p.description.lower()
        manu = (p.manufacturer or "").lower()
        if "arduino" in desc or "ch340" in desc or "ch340" in manu or "arduino" in manu:
            return p.device
    return None


# ═══════════════════════════════════════════════════════════════════
# 主采集
# ═══════════════════════════════════════════════════════════════════

def collect(emg_port: str, force_port: str, duration: float, name: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 打开串口 ──
    print(f"腕带串口: {emg_port} @ {EMG_BAUD}")
    ser_emg = serial.Serial(emg_port, EMG_BAUD, timeout=0.1)
    time.sleep(0.3)
    ser_emg.reset_input_buffer()

    print(f"力传感器: {force_port} @ {FORCE_BAUD}")
    ser_force = serial.Serial(force_port, FORCE_BAUD, timeout=0.1)
    time.sleep(0.3)
    ser_force.reset_input_buffer()

    # ── 缓冲区 ──
    emg_buf = bytearray()
    force_line_buf = ""

    emg_frames: list[tuple[float, np.ndarray]] = []    # (timestamp, emg_8ch_uV)
    imu_frames: list[tuple[float, np.ndarray]] = []    # (timestamp, imu_6d: acc3+gyro3)
    force_rows: list[tuple[float, np.ndarray]] = []    # (timestamp, force_5ch_adc_raw)

    t0 = time.time()
    last_status = t0
    emg_count = imu_count = force_count = 0

    # ── 倒计时提示 ──
    print(f"\n{'='*55}")
    print(f"  采集: {name}  |  时长: {duration}s")
    print(f"  请在倒计时结束后开始动作！")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)
    print(f"  ▶ 开始！")
    print(f"{'='*55}\n")

    t_start = time.time()

    try:
        while time.time() - t_start < duration:
            # ── 读腕带串口 ──
            chunk = ser_emg.read(ser_emg.in_waiting or 1)
            if chunk:
                emg_buf.extend(chunk)

            # 解析腕带帧
            while True:
                idx = emg_buf.find(FRAME_HEADER)
                if idx == -1:
                    break
                if idx > 0:
                    emg_buf = emg_buf[idx:]
                if len(emg_buf) < 4:
                    break
                marker = emg_buf[3:4]
                frame_len = EMG_FRAME_LEN if marker == EMG_MARKER else IMU_FRAME_LEN
                if len(emg_buf) < frame_len:
                    break

                frame = bytes(emg_buf[:frame_len])
                emg_buf = emg_buf[frame_len:]
                now = time.time() - t0

                if marker == EMG_MARKER:
                    emg_frames.append((now, np.array(parse_emg_frame(frame), dtype=np.float32)))
                    emg_count += 1
                elif marker == IMU_MARKER:
                    gyro, acc = parse_imu_frame(frame)
                    imu_frames.append((now, np.array(acc + gyro, dtype=np.float32)))
                    imu_count += 1
                else:
                    emg_buf = emg_buf[1:]

            # ── 读 Arduino 串口 ──
            fchunk = ser_force.read(ser_force.in_waiting or 1)
            if fchunk:
                force_line_buf += fchunk.decode("utf-8", errors="replace")
                while "\n" in force_line_buf:
                    line, force_line_buf = force_line_buf.split("\n", 1)
                    line = line.strip()
                    parts = line.split(",")
                    if len(parts) == 5:
                        try:
                            vals = [float(p) for p in parts]
                            force_rows.append((time.time() - t0, np.array(vals, dtype=np.float32)))
                            force_count += 1
                        except ValueError:
                            pass  # 跳过格式错误的行

            # ── 每秒状态 ──
            if time.time() - last_status >= 1.0:
                elapsed = time.time() - t_start
                print(f"  [{elapsed:.0f}s/{duration}s]  "
                      f"EMG:{emg_count}  IMU:{imu_count}  Force:{force_count}")
                last_status = time.time()

    except KeyboardInterrupt:
        print("\n⚠️  手动中断")

    finally:
        ser_emg.close()
        ser_force.close()

    elapsed = time.time() - t_start
    print(f"\n✅ 采集结束  |  {elapsed:.1f}s  |  "
          f"EMG={emg_count}帧  IMU={imu_count}帧  Force={force_count}行")

    # ── 错误检查 ──
    if emg_count < 100:
        print("\n❌ EMG 数据量太少（<100 帧），请检查：")
        print("   1. 腕带是否已开机？指示灯是否长亮？")
        print("   2. COM 口是否正确？运行 python collect_sync.py --list-ports 查看")
        print("   3. 8.9秒截断问题是否已解决？")
        return
    if force_count < 5:
        print("\n⚠️  力传感器数据量太少（<5 行），请检查：")
        print("   1. Arduino 是否已连接？COM 口是否正确？")
        print("   2. Arduino 是否已烧录 arduino_fsr_reader.ino？")
        print("   3. 可在 Arduino IDE 的串口监视器中查看是否有数据输出")

    # ── 保存 HDF5（唯理原始数据） ──
    raw_hdf5 = out_dir / f"{name}_raw.hdf5"
    print(f"\n💾 保存 → {raw_hdf5}")
    with h5py.File(raw_hdf5, "w") as h5:
        g = h5.create_group("weili/timeseries")
        ts_emg = np.array([f[0] for f in emg_frames], dtype=np.float64)
        emg_arr = np.stack([f[1] for f in emg_frames]).astype(np.float32)
        g.create_dataset("timestamps", data=ts_emg)
        g.create_dataset("emg", data=emg_arr)
        # IMU 按时间戳对齐（取最近的 IMU 帧）
        if imu_frames:
            ts_imu = np.array([f[0] for f in imu_frames])
            imu_arr = np.stack([f[1] for f in imu_frames]).astype(np.float32)
            # 对齐到 EMG 时间戳
            imu_aligned = np.zeros((len(ts_emg), 6), dtype=np.float32)
            for i, t in enumerate(ts_emg):
                j = np.argmin(np.abs(ts_imu - t))
                imu_aligned[i] = imu_arr[j]
            g.create_dataset("imu_raw", data=imu_aligned)
        else:
            g.create_dataset("imu_raw", data=np.zeros((len(ts_emg), 6), dtype=np.float32))

    print(f"   timestamps: {ts_emg.shape}, emg: {emg_arr.shape}, imu_raw: ({len(ts_emg)}, 6)")

    # ── 保存 Force CSV ──
    force_csv = out_dir / f"{name}_force.csv"
    print(f"💾 保存 → {force_csv}")
    with open(force_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "thumb_raw", "index_raw", "middle_raw", "ring_raw", "pinky_raw"])
        for ts, vals in force_rows:
            w.writerow([f"{ts:.6f}"] + [f"{v:.0f}" for v in vals])

    print(f"   {force_count} 行力传感器数据")

    # ── 快速统计 ──
    print(f"\n{'─'*50}")
    print(f"  快速统计:")
    print(f"  EMG  范围: [{emg_arr.min():.0f}, {emg_arr.max():.0f}] μV")
    print(f"  EMG  均值: {emg_arr.mean():.1f} μV")
    if force_count >= 5:
        f_arr = np.stack([f[1] for f in force_rows])
        print(f"  Force 范围: [{f_arr.min():.0f}, {f_arr.max():.0f}] ADC raw")
        print(f"  Force 均值: {f_arr.mean():.1f} ADC raw")
    print(f"{'─'*50}")
    print(f"\n✅ {name} 采集完成！")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="双串口同步采集：唯理 EMG 腕带 + Arduino FSR 力传感器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python collect_sync.py --name session_01 --duration 25
  python collect_sync.py --name session_01 --duration 25 --emg-port COM5 --force-port COM6
  python collect_sync.py --list-ports
        """,
    )
    parser.add_argument("--name", type=str, default="session_01", help="输出文件名前缀")
    parser.add_argument("--duration", type=float, default=25.0, help="采集时长（秒），默认 25")
    parser.add_argument("--emg-port", type=str, default=None, help="腕带 CP2102 串口（如 COM5），不指定则自动检测")
    parser.add_argument("--force-port", type=str, default=None, help="Arduino 串口（如 COM6），不指定则自动检测")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录，默认 ./data/calibration/")
    parser.add_argument("--list-ports", action="store_true", help="列出所有可用串口后退出")
    args = parser.parse_args()

    if args.list_ports:
        list_ports()
        return

    # 自动检测串口
    emg_port = args.emg_port or auto_detect_cp2102()
    force_port = args.force_port or auto_detect_arduino()

    if emg_port is None:
        print("❌ 未检测到 CP2102（唯理腕带）！")
        print("   请确认：1) 腕带已开机  2) USB 蓝牙接收器已插入")
        print("   运行 --list-ports 查看所有串口，然后用 --emg-port 手动指定")
        sys.exit(1)

    if force_port is None:
        print("❌ 未检测到 Arduino！")
        print("   请确认：1) Arduino 已连接  2) 驱动已安装")
        print("   运行 --list-ports 查看所有串口，然后用 --force-port 手动指定")
        sys.exit(1)

    if emg_port == force_port:
        print(f"⚠️  腕带和 Arduino 检测到了同一个串口 ({emg_port})，这通常不对。")
        print("   请用 --emg-port 和 --force-port 分别指定。")
        sys.exit(1)

    # 输出目录
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = Path(__file__).resolve().parent / "data" / "calibration"

    print(f"腕带: {emg_port}  |  力传感器: {force_port}")
    print(f"时长: {args.duration}s  |  输出: {out_dir / args.name}_*.*\n")

    collect(
        emg_port=emg_port,
        force_port=force_port,
        duration=args.duration,
        name=args.name,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
