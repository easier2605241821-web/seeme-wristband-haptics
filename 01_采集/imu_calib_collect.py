# -*- coding: utf-8 -*-
"""Phase -1：仅腕带 IMU 静息标定采集（默认 30s 静置）

为什么单独写这个脚本：collect_sync.py 是「腕带 + Arduino FSR」双串口同步采集，
而 Phase -1 静息标定只需要腕带 IMU（测 gyro 零偏 + acc 模长），不需要 FSR，
且此时 Arduino 通常未连接（collect_sync.py 会因找不到 Arduino 直接退出）。
本脚本只读腕带串口（CP2102），输出与 collect_sync.py 完全相同的 weili/imu（+ weili/emg）
schema，可直接被 02_处理/imu_static_check.py 读取。

复用 collect_sync.py 的帧协议常量与解析函数，保证换算系数、帧格式单一来源。

用法：
  cd 01_采集
  python imu_calib_collect.py --name imu_calib_001 --duration 30
  python imu_calib_collect.py --name imu_calib_001 --duration 30 --port COM4
  python imu_calib_collect.py --list-ports
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import serial
import serial.tools.list_ports

from collect_sync import (
    EMG_BAUD,
    FRAME_HEADER,
    EMG_MARKER,
    IMU_MARKER,
    EMG_FRAME_LEN,
    IMU_FRAME_LEN,
    parse_emg_frame,
    parse_imu_frame,
    auto_detect_cp2102,
    list_ports,
    _rate_and_quality,
)


def collect_imu_only(port: str, duration: float, name: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"腕带串口: {port} @ {EMG_BAUD}")
    ser = serial.Serial(port, EMG_BAUD, timeout=0.1)
    time.sleep(0.3)
    ser.reset_input_buffer()

    buf = bytearray()
    emg_frames: list[tuple[float, int, int, np.ndarray]] = []
    imu_frames: list[tuple[float, int, int, np.ndarray]] = []

    t0 = time.perf_counter()
    last_status = time.perf_counter()
    emg_count = imu_count = 0
    emg_rx_idx = imu_rx_idx = 0

    print(f"\n{'='*55}")
    print(f"  IMU 静息标定采集: {name}  |  时长: {duration}s")
    print(f"  ⚠️ 请确保腕带【完全静置】平放桌面，采集期间不要碰、不要移动！")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)
    print(f"  ▶ 开始！腕带保持静止…")
    print(f"{'='*55}\n")

    ser.reset_input_buffer()
    t_start = time.perf_counter()

    try:
        while time.perf_counter() - t_start < duration:
            chunk = ser.read(ser.in_waiting or 1)
            if chunk:
                buf.extend(chunk)

            while True:
                idx = buf.find(FRAME_HEADER)
                if idx == -1:
                    break
                if idx > 0:
                    buf = buf[idx:]
                if len(buf) < 4:
                    break
                marker = buf[3:4]
                frame_len = EMG_FRAME_LEN if marker == EMG_MARKER else IMU_FRAME_LEN
                if len(buf) < frame_len:
                    break

                frame = bytes(buf[:frame_len])
                buf = buf[frame_len:]
                now = time.perf_counter() - t0

                if marker == EMG_MARKER:
                    emg_frames.append((now, emg_rx_idx, frame[4],
                                       np.array(parse_emg_frame(frame), dtype=np.float32)))
                    emg_rx_idx += 1
                    emg_count += 1
                elif marker == IMU_MARKER:
                    gyro, acc = parse_imu_frame(frame)
                    # 存原始 6 维 [ax, ay, az, gx, gy, gz]（与 collect_sync.py 一致）
                    imu_raw = np.array(
                        [acc[0], acc[1], acc[2], gyro[0], gyro[1], gyro[2]],
                        dtype=np.float32,
                    )
                    imu_frames.append((now, imu_rx_idx, frame[4], imu_raw))
                    imu_rx_idx += 1
                    imu_count += 1
                else:
                    buf = buf[1:]

            if time.perf_counter() - last_status >= 1.0:
                elapsed = time.perf_counter() - t_start
                print(f"  [{elapsed:.0f}s/{duration}s]  EMG:{emg_count}  IMU:{imu_count}")
                last_status = time.perf_counter()

    except KeyboardInterrupt:
        print("\n⚠️  手动中断")
    finally:
        ser.close()

    elapsed = time.perf_counter() - t_start
    print(f"\n✅ 采集结束  |  {elapsed:.1f}s  |  EMG={emg_count}帧  IMU={imu_count}帧")

    if imu_count < 200:
        print("\n❌ IMU 数据量太少（<200 帧），请检查腕带是否开机、COM 口是否正确")
        sys.exit(1)

    # ── 落盘（与 collect_sync.py 相同 schema，零处理）──
    ts_emg = np.array([f[0] for f in emg_frames], dtype=np.float64)
    rxidx_emg = np.array([f[1] for f in emg_frames], dtype=np.uint32)
    sn_emg = np.array([f[2] for f in emg_frames], dtype=np.uint8)
    emg_arr = (np.stack([f[3] for f in emg_frames]).astype(np.float32)
               if emg_frames else np.zeros((0, 8), dtype=np.float32))

    ts_imu = np.array([f[0] for f in imu_frames], dtype=np.float64)
    rxidx_imu = np.array([f[1] for f in imu_frames], dtype=np.uint32)
    sn_imu = np.array([f[2] for f in imu_frames], dtype=np.uint8)
    imu_arr = np.stack([f[3] for f in imu_frames]).astype(np.float32)

    hdf5_path = out_dir / f"{name}_raw.hdf5"
    print(f"\n💾 保存原始数据 → {hdf5_path}")
    with h5py.File(hdf5_path, "w") as h5:
        g_emg = h5.create_group("weili/emg")
        g_emg.create_dataset("ts", data=ts_emg, dtype="float64")
        g_emg.create_dataset("rx_idx", data=rxidx_emg, dtype="uint32")
        g_emg.create_dataset("sn", data=sn_emg, dtype="uint8")
        g_emg.create_dataset("data", data=emg_arr, dtype="float32")

        g_imu = h5.create_group("weili/imu")
        g_imu.create_dataset("ts", data=ts_imu, dtype="float64")
        g_imu.create_dataset("rx_idx", data=rxidx_imu, dtype="uint32")
        g_imu.create_dataset("sn", data=sn_imu, dtype="uint8")
        g_imu.create_dataset("data", data=imu_arr, dtype="float32")

        h5.attrs["source"] = "唯理EMG腕带 IMU-only（Phase -1 静息标定，零处理）"
        h5.attrs["host_clock"] = "time.perf_counter() 单调时钟（相对 t0），单位秒"
        h5.attrs["imu_count"] = imu_count
        h5.attrs["emg_count"] = emg_count

    print(f"   weili/imu: ts={ts_imu.shape}, data={imu_arr.shape}")

    # ── 数据质量报告 ──
    print(f"\n{'─'*50}")
    print(f"  数据质量报告")
    print(f"{'─'*50}")
    _rate_and_quality(ts_imu, "腕带 IMU (host 接收时间)")

    # 合并 SN 真丢包检测（EMG+IMU 共享全局 SN，合并后应严格 +1 mod 256）
    if emg_count >= 1 and imu_count >= 1:
        merged = [(ts_emg[i], sn_emg[i]) for i in range(emg_count)]
        merged += [(ts_imu[i], sn_imu[i]) for i in range(imu_count)]
        merged.sort()
        msn = np.array([s for _, s in merged], dtype=np.int16)
        dmsn = np.diff(msn) % 256
        n_drop = int(np.sum(dmsn > 1))
        print(f"  合并 SN 丢包检测: 总帧={len(msn)}，SN 跳变>1 帧数={n_drop}（0=零丢包）")

    print(f"\n  下一步：cd ../02_处理 && python imu_static_check.py --name {name}")


def main():
    parser = argparse.ArgumentParser(description="Phase -1 仅腕带 IMU 静息标定采集")
    parser.add_argument("--name", type=str, default="imu_calib_001", help="输出文件名前缀")
    parser.add_argument("--duration", type=float, default=30.0, help="采集时长（秒），默认 30")
    parser.add_argument("--port", type=str, default=None, help="腕带串口（如 COM4），不指定则自动检测")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录，默认 ./data/calibration/")
    parser.add_argument("--list-ports", action="store_true", help="列出所有可用串口后退出")
    args = parser.parse_args()

    if args.list_ports:
        list_ports()
        return

    port = args.port or auto_detect_cp2102()
    if port is None:
        print("❌ 未检测到 CP2102（唯理腕带）！")
        print("   请确认：1) 腕带已开机  2) 接收器已插入")
        print("   运行 --list-ports 查看，用 --port 手动指定")
        sys.exit(1)

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = Path(__file__).resolve().parent / "data" / "calibration"

    print(f"腕带: {port}  |  时长: {args.duration}s  |  输出: {out_dir / (args.name + '_raw.hdf5')}\n")
    collect_imu_only(port=port, duration=args.duration, name=args.name, out_dir=out_dir)


if __name__ == "__main__":
    main()
