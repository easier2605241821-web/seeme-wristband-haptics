#!/usr/bin/env python3
"""单串口采集：唯理 EMG 腕带（EMG 8ch + IMU 6 轴）→ 原始 HDF5 + 波形 PNG

【数据流原则】本脚本只做一件事——把硬件原生数据**原封不动**落盘，
不做任何信号处理（不减直流、不做四元数、不重采样、不标定、不做 baseline）。
所有处理（减直流 + Madgwick + baseline + 对齐 + 上采样 1000Hz）交给
02_处理/convert_to_forceband.py。

本脚本与 collect_sync.py --no-force 等价（仅腕带、无 FSR），是单串口快捷入口。

【时间戳三要素】设备协议帧里没有设备侧时钟（仅 header+marker+SN+载荷），
  因此「EMG 时间戳」「IMU 时间戳」均为 host 逐帧接收时间（weili/emg/ts、weili/imu/ts），
  「host 时间戳」= 同帧墙上时钟 host_ts（Unix epoch）。二者在同一刻采样，可互相换算。

【IMU 解析修正】BB 帧载荷前 2 字节（byte5-6）是未标注字段，不属于 gyro_x。
  真实数据从 byte7 开始：gyro_x=7-8, gyro_y=9-10, gyro_z=11-12, acc_x=13-14,
  acc_y=15-16, acc_z=17-18（大端有符号 int16）。输出 6 维 [ax, ay, az, gx, gy, gz]。

用法：
  python collect_emg_imu.py --port COM4 --duration 20
  python collect_emg_imu.py --port COM4 --duration 60 --name static_test --protocol rest
  python collect_emg_imu.py --list-ports

输出（默认在 01_采集/data/calibration/ 下）：
  {name}_raw.hdf5
    weili/emg/
      ts        (N,) float64   host perf_counter 接收时间（相对 t0，秒）——EMG 帧时间戳
      host_ts   (N,) float64   host 墙上时钟 time.time()（Unix epoch 秒）——绝对时间戳
      rx_idx    (N,) uint32    host 侧接收序号
      sn        (N,) uint8     硬件 device packet SN
      data      (N,8) float32  原始 μV（不减直流）
      raw       (N,29) uint8   原始 29 字节帧（可随时重新解析）
    weili/imu/
      ts        (M,) float64   host 接收时间（相对 t0，秒）——IMU 帧时间戳
      host_ts   (M,) float64   host 墙上时钟（Unix epoch 秒）——绝对时间戳
      rx_idx    (M,) uint32
      sn        (M,) uint8
      data      (M,6) float32  [ax,ay,az,gx,gy,gz] 原始（acc 前 3、gyro 后 3）
      raw       (M,29) uint8   原始 29 字节帧（可随时重新解析）
  {name}_emg.png → 8 通道 EMG 原始波形
  {name}_imu.png → IMU 加速度 + 角速度原始波形
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

try:
    import winsound  # Windows 音频提示（倒计时/开始/结束 beep）
except ImportError:  # 非 Windows 平台
    winsound = None

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import serial
import serial.tools.list_ports

# ═══════════════════════════════════════════════════════════════════
# 硬件协议常量（来源：唯理-EMG腕带-纯硬件版说明书 + emg_imu_server.py）
# ═══════════════════════════════════════════════════════════════════
BAUD_RATE = 921600
FRAME_HEADER = b"\xD2\xD2\xD2"
EMG_MARKER = b"\xAA"
IMU_MARKER = b"\xBB"
EMG_FRAME_LEN = 29  # 4(header) + 1(marker) + 8ch×3bytes
IMU_FRAME_LEN = 29  # 4(header) + 1(marker) + 6ch×2bytes + padding
EMG_SCALE = 0.001       # 24-bit raw → μV
GYRO_SCALE = 0.0012     # 16-bit raw → rad/s
ACC_SCALE = 0.0005978   # 16-bit raw → m/s²


def parse_emg_frame(data: bytes) -> list[float]:
    """解析 AA 帧：8 通道 24-bit 有符号 → μV"""
    vals = []
    for ch in range(8):
        offset = 5 + ch * 3
        raw = int.from_bytes(data[offset : offset + 3], "big", signed=True)
        vals.append(raw * EMG_SCALE)
    return vals


def parse_imu_frame(data: bytes) -> tuple[list[float], list[float]]:
    """解析 BB 帧：前3ch 陀螺仪 rad/s, 后3ch 加速度 m/s²

    注意：BB 帧载荷前 2 字节（byte5-6，即说明书第6页字节图「数字1-2」）是未标注字段，
    不属于 gyro_x。gr_x 从 byte7-8（数字3-4）才开始，故偏移为 7 + ch*2（不是 5 + ch*2）。
    """
    vals = []
    for ch in range(6):
        offset = 7 + ch * 2
        raw = int.from_bytes(data[offset : offset + 2], "big", signed=True)
        vals.append(raw)
    gyro = [v * GYRO_SCALE for v in vals[:3]]
    acc = [v * ACC_SCALE for v in vals[3:6]]
    return gyro, acc


def auto_detect_port() -> str | None:
    """自动检测 CP2102 串口"""
    for port in serial.tools.list_ports.comports():
        if "CP210" in port.description or "Silicon Labs" in (port.manufacturer or ""):
            return port.device
    return None


def _estimate_rate(ts: np.ndarray) -> float:
    """实测采样率（Hz）= 线性拟合斜率倒数（抗串口成块到达）。"""
    ts = np.asarray(ts, dtype=np.float64)
    if len(ts) < 2:
        return float("nan")
    k = np.arange(len(ts), dtype=np.float64)
    slope = np.polyfit(k, ts, 1)[0]
    return 1.0 / slope if slope > 0 else float("nan")


def _rate_and_quality(ts: np.ndarray, label: str):
    """从 host 时间戳实测采样率 + gap/jitter 统计（不假设任何固定 Hz）。"""
    ts = np.asarray(ts, dtype=np.float64)
    n = len(ts)
    if n < 2:
        print(f"  {label}: 样本不足（n={n}）")
        return
    dt = np.diff(ts)
    dt_pos = dt[dt > 0]
    n_dup = n - 1 - len(dt_pos)
    if len(dt_pos) == 0:
        print(f"  {label}: 无有效正间隔（所有时间戳相同）")
        return
    mean = dt_pos.mean() * 1000
    med = np.median(dt_pos) * 1000
    std = dt_pos.std() * 1000
    rate_fit = _estimate_rate(ts)
    n_gap = int(np.sum(dt_pos > 2.2 * med)) if med > 0 else 0
    print(f"  {label}:")
    print(f"    帧数={n}  实测采样率={rate_fit:.1f}Hz (线性拟合)")
    print(f"    间隔 mean={mean:.2f}ms  median={med:.2f}ms  std={std:.2f}ms")
    print(f"    相邻重复时间戳={n_dup}  疑似丢帧/成块(>2.2×中位)={n_gap}")


# ═══════════════════════════════════════════════════════════════════
# 动作提示音（音频引导：让用户听着声音做动作，无需看屏幕掐秒）
# ═══════════════════════════════════════════════════════════════════
# 音调约定：
#   低音(440Hz 长音)   = 放松、静止
#   双高音(1760Hz×2)   = 用力握拳 / 做下一个动作
#   N 声短哔(2093Hz)   = 第 N 根手指用力捏（1=拇指 … 5=小指）

_beep_lock = threading.Lock()


def _play_action_cue(action: str) -> None:
    """后台线程播放动作提示音，不阻塞串口读取（避免阻塞导致丢帧）"""
    if not winsound:
        return

    def _play() -> None:
        with _beep_lock:
            if action in ("rest", "stop", "放松"):
                winsound.Beep(440, 350)
            elif action in ("grip", "go", "握拳", "张手", "拇指捏", "抬腕", "旋转", "旋腕"):
                winsound.Beep(1760, 170)
                time.sleep(0.10)
                winsound.Beep(1760, 170)
            elif action.startswith("finger"):
                n = int(action[len("finger"):])
                for _ in range(n):
                    winsound.Beep(2093, 80)
                    time.sleep(0.09)

    threading.Thread(target=_play, daemon=True).start()


def _build_cue_schedule(duration: float) -> list[tuple[float, str]]:
    """根据采集时长生成动作提示音时刻表（相对采集开始，单位秒）。

    以 30 秒标准版为基准等比缩放：前 30% 放松基线 → 握拳 → 放松 →
    五指逐个捏 → 放松余量。落在时长外的提示自动裁掉。
    """
    base = duration / 30.0 if duration > 0 else 1.0
    cues = [
        (9.0 * base, "grip"),
        (13.0 * base, "rest"),
        (15.0 * base, "finger1"),
        (16.0 * base, "finger2"),
        (17.0 * base, "finger3"),
        (18.0 * base, "finger4"),
        (19.0 * base, "finger5"),
        (20.0 * base, "rest"),
    ]
    return [(t, a) for t, a in cues if t < duration]


def _build_gross_schedule() -> list[tuple[float, str]]:
    """整手大动作时刻表（固定 48 秒）。动作顺序：握拳 → 张手 → 拇指捏 → 抬腕。"""
    actions = ["握拳", "张手", "拇指捏", "抬腕"]
    cues = []
    for i, a in enumerate(actions):
        t0 = 8 + i * 10
        cues.append((t0, a))
        cues.append((t0 + 5, "放松"))
    return cues


def collect(
    port: str,
    duration: float,
    output_dir: Path,
    name: str,
    delay: float = 3.0,
    protocol: str = "standard",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 串口
    print(f"🔌 打开串口 {port} @ {BAUD_RATE}…")
    ser = serial.Serial(port, BAUD_RATE, timeout=0.5)
    time.sleep(0.5)  # 等待串口稳定
    ser.reset_input_buffer()

    # 缓冲区（纯原始帧，不做任何在线处理）
    buf = bytearray()
    # 帧元组：(ts_perf, host_ts_wall, rx_idx, sn, data, raw29)
    emg_frames: list[tuple[float, float, int, int, np.ndarray, bytes]] = []
    imu_frames: list[tuple[float, float, int, int, np.ndarray, bytes]] = []

    # ── 准备倒计时（音频引导，让用户知道何时开始动作）──
    if delay > 0:
        print(f"⏱️  {delay:.0f} 秒后开始采集，请摆好姿势、完全放松、保持静止…")
        for i in range(int(delay), 0, -1):
            print(f"   {i}…")
            if winsound:
                winsound.Beep(880, 150)
            time.sleep(1)
        if winsound:
            winsound.Beep(1320, 500)  # 开始长哔
        print("   ▶ 开始！")

    start_time = time.time()
    last_print = start_time
    emg_count = 0
    imu_count = 0
    emg_rx_idx = imu_rx_idx = 0

    # ── 动作提示音时刻表 ──
    if protocol == "gross":
        cues = _build_gross_schedule()
        cue_desc = "「哔哔」=做下一动作(最大力) | 「嘟」=放松\n   动作顺序：①握拳 ②张手 ③拇指捏 ④抬腕（每个用最大力 5 秒）"
    elif protocol == "rest":
        cues = []
        cue_desc = "静息版：全程完全放松静止，不发出动作提示音"
    else:
        cues = _build_cue_schedule(duration)
        cue_desc = "低音=放松 | 双高音=握拳 | N声短哔=第N根手指捏"
    cue_idx = 0
    if cues:
        print(f"🔔 动作提示音已就绪（{len(cues)} 个节点）：")
        print(f"   {cue_desc}")
    elif protocol == "rest":
        print(f"😌 {cue_desc}")

    print(f"🎯 开始采集，时长 {duration}s，按 Ctrl+C 提前结束…\n")

    try:
        while time.time() - start_time < duration:
            # 读串口
            chunk = ser.read(ser.in_waiting or 1)
            if chunk:
                buf.extend(chunk)

            # 解析帧
            while True:
                idx = buf.find(FRAME_HEADER)
                if idx == -1:
                    break
                if idx > 0:
                    buf = buf[idx:]  # 丢弃帧头前的垃圾字节

                if len(buf) < 4:
                    break  # 帧头不完整，等更多字节

                marker = buf[3:4]
                frame_len = EMG_FRAME_LEN if marker == EMG_MARKER else IMU_FRAME_LEN

                if len(buf) < frame_len:
                    break

                frame = bytes(buf[:frame_len])
                buf = buf[frame_len:]
                now = time.time() - start_time
                wall = time.time()

                if marker == EMG_MARKER:
                    emg_raw = np.array(parse_emg_frame(frame), dtype=np.float32)
                    emg_frames.append((now, wall, emg_rx_idx, frame[4], emg_raw, frame))
                    emg_rx_idx += 1
                    emg_count += 1

                elif marker == IMU_MARKER:
                    gyro, acc = parse_imu_frame(frame)
                    # 存原始 6 维 [ax, ay, az, gx, gy, gz]（acc 前 3，gyro 后 3）
                    imu_raw = np.array(
                        [acc[0], acc[1], acc[2], gyro[0], gyro[1], gyro[2]],
                        dtype=np.float32,
                    )
                    imu_frames.append((now, wall, imu_rx_idx, frame[4], imu_raw, frame))
                    imu_rx_idx += 1
                    imu_count += 1
                else:
                    buf = buf[1:]

            # 到点触发动作提示音（每轮都检查，保证到点即响）
            now_elapsed = time.time() - start_time
            while cue_idx < len(cues) and now_elapsed >= cues[cue_idx][0]:
                cue_time, action = cues[cue_idx]
                _play_action_cue(action)
                print(f"  🔔 [{cue_time:.0f}s] {action}")
                cue_idx += 1

            # 每秒打印一次状态
            if time.time() - last_print >= 1.0:
                elapsed = time.time() - start_time
                print(f"  [{elapsed:.0f}s / {duration}s]  EMG: {emg_count}帧  IMU: {imu_count}帧")
                last_print = time.time()

    except KeyboardInterrupt:
        print("\n⚠️  手动中断采集")

    ser.close()
    elapsed = time.time() - start_time
    if winsound:
        winsound.Beep(1320, 400)  # 结束长哔
    print(f"\n✅ 采集结束，{elapsed:.1f}s，EMG={emg_count}帧，IMU={imu_count}帧")

    if emg_count < 100:
        print("⚠️  EMG 数据量太少 (<100帧)，可能串口没数据，请检查设备")
        return

    # ── 组装落盘数组（帧元组：(ts_perf, host_ts_wall, rx_idx, sn, data, raw29)）──
    ts_emg = np.array([f[0] for f in emg_frames], dtype=np.float64)
    host_ts_emg = np.array([f[1] for f in emg_frames], dtype=np.float64)
    rxidx_emg = np.array([f[2] for f in emg_frames], dtype=np.uint32)
    sn_emg = np.array([f[3] for f in emg_frames], dtype=np.uint8)
    emg_arr = np.stack([f[4] for f in emg_frames]).astype(np.float32)
    raw_emg = np.stack([np.frombuffer(f[5], dtype=np.uint8) for f in emg_frames])

    ts_imu = np.array([f[0] for f in imu_frames], dtype=np.float64)
    host_ts_imu = np.array([f[1] for f in imu_frames], dtype=np.float64)
    rxidx_imu = np.array([f[2] for f in imu_frames], dtype=np.uint32)
    sn_imu = np.array([f[3] for f in imu_frames], dtype=np.uint8)
    imu_arr = np.stack([f[4] for f in imu_frames]).astype(np.float32)
    raw_imu = np.stack([np.frombuffer(f[5], dtype=np.uint8) for f in imu_frames])

    # ── 保存原始 HDF5（零处理，保留原始字节 + 三时间戳）──
    hdf5_path = output_dir / f"{name}_raw.hdf5"
    print(f"💾 保存原始 HDF5 → {hdf5_path}")
    with h5py.File(hdf5_path, "w") as h5:
        g_emg = h5.create_group("weili/emg")
        g_emg.create_dataset("ts", data=ts_emg, dtype="float64")
        g_emg.create_dataset("host_ts", data=host_ts_emg, dtype="float64")
        g_emg.create_dataset("rx_idx", data=rxidx_emg, dtype="uint32")
        g_emg.create_dataset("sn", data=sn_emg, dtype="uint8")
        g_emg.create_dataset("data", data=emg_arr, dtype="float32")
        g_emg.create_dataset("raw", data=raw_emg, dtype="uint8")

        g_imu = h5.create_group("weili/imu")
        g_imu.create_dataset("ts", data=ts_imu, dtype="float64")
        g_imu.create_dataset("host_ts", data=host_ts_imu, dtype="float64")
        g_imu.create_dataset("rx_idx", data=rxidx_imu, dtype="uint32")
        g_imu.create_dataset("sn", data=sn_imu, dtype="uint8")
        g_imu.create_dataset("data", data=imu_arr, dtype="float32")
        g_imu.create_dataset("raw", data=raw_imu, dtype="uint8")

        h5.attrs["source"] = "唯理EMG神经腕带硬件版（零处理，无固定采样率假设）"
        h5.attrs["host_clock"] = "time.time() 墙上时钟（相对采集起始），host_ts = time.time() epoch 秒"
        h5.attrs["timeline_note"] = (
            "emg/ts、imu/ts = host 逐包接收时间（相对采集起始），即各流唯一时间轴；"
            "host_ts = 同帧墙上时钟（Unix epoch 秒），与 ts 同一时刻采样可互相换算；"
            "rx_idx = host 侧接收序号；sn = 硬件 device packet SN（第5字节，供丢包检测）；"
            "raw = N×29 uint8 原始帧（含 D2D2D2+marker+SN+载荷），可随时按新协议重新解析；"
            "imu/data 为 6 维 [ax,ay,az,gx,gy,gz]"
        )
        h5.attrs["emg_count"] = emg_count
        h5.attrs["imu_count"] = imu_count
    print(f"   weili/emg: ts={ts_emg.shape}, host_ts={host_ts_emg.shape}, raw={raw_emg.shape}, data={emg_arr.shape}")
    print(f"   weili/imu: ts={ts_imu.shape}, host_ts={host_ts_imu.shape}, raw={raw_imu.shape}, data={imu_arr.shape}")

    # ── 数据质量报告（实测采样率，不假设固定 Hz）──
    print(f"\n{'─'*50}")
    print(f"  数据质量报告（实测采样率 + 丢包，不假设固定 Hz）")
    print(f"{'─'*50}")
    _rate_and_quality(ts_emg, "腕带 EMG (host 接收时间)")
    _rate_and_quality(ts_imu, "腕带 IMU (host 接收时间)")

    # 合并 SN 真丢包检测：EMG+IMU 按 host 接收时间排序后，SN 应严格 +1（mod 256）
    if emg_count >= 1 and imu_count >= 1:
        merged = [(ts_emg[i], sn_emg[i]) for i in range(emg_count)]
        merged += [(ts_imu[i], sn_imu[i]) for i in range(imu_count)]
        merged.sort()
        msn = np.array([s for _, s in merged], dtype=np.int16)
        dmsn = np.diff(msn) % 256
        n_drop = int(np.sum(dmsn > 1))
        print(f"  合并 SN 丢包检测: 总帧={len(msn)}，SN 跳变>1 的帧数={n_drop}"
              f"（0=零丢包，>0 表示存在真实丢包/串口溢流）")

    print(f"\n  EMG 范围: [{emg_arr.min():.0f}, {emg_arr.max():.0f}] μV")
    print(f"  EMG DC偏置(每通道均值): {[f'{v:.1f}' for v in emg_arr.mean(axis=0)]} μV")
    if imu_count >= 2:
        acc_mag = np.sqrt((imu_arr[:, :3] ** 2).sum(axis=1))
        print(f"  IMU acc 三轴合成: mean={acc_mag.mean():.3f} m/s²（静止应≈9.81）")
        print(f"  IMU gyro 三轴均值: {[f'{v:.4f}' for v in imu_arr[:, 3:].mean(axis=0)]} rad/s（静止应≈0）")
    print(f"{'─'*50}")

    # ── 画 EMG 波形图（原始 μV，不做任何处理）──
    emg_png = output_dir / f"{name}_emg.png"
    print(f"📊 生成 EMG 波形图 → {emg_png}")
    fig, axes = plt.subplots(4, 2, figsize=(18, 10), sharex=True)
    fig.suptitle(f"EMG 8-Channel Raw ({name}) — {emg_count} frames, {elapsed:.1f}s", fontsize=14)
    y_max = np.percentile(np.abs(emg_arr), 99) * 1.2 or 100
    for ch in range(8):
        ax = axes[ch // 2][ch % 2]
        ax.plot(ts_emg, emg_arr[:, ch], linewidth=0.3, color=f"C{ch}")
        ax.set_ylabel(f"Ch{ch} (μV)")
        ax.set_ylim(-y_max, y_max)
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[-1][0].set_xlabel("Time (s)")
    axes[-1][1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(emg_png, dpi=150)
    plt.close(fig)

    # ── 画 IMU 图（原始 acc + gyro，6 维）──
    imu_png = output_dir / f"{name}_imu.png"
    print(f"📊 生成 IMU 波形图 → {imu_png}")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 8), sharex=True)
    fig.suptitle(f"IMU ({name}) — [ax,ay,az,gx,gy,gz]", fontsize=14)
    for i, label in enumerate(["X", "Y", "Z"]):
        ax1.plot(ts_imu, imu_arr[:, i], linewidth=0.5, label=f"Acc{label}")
    ax1.set_ylabel("Acceleration (m/s²)")
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.3)
    for i, label in enumerate(["X", "Y", "Z"]):
        ax2.plot(ts_imu, imu_arr[:, 3 + i], linewidth=0.5, label=f"Gyro{label}")
    ax2.set_ylabel("Angular Velocity (rad/s)")
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(imu_png, dpi=150)
    plt.close(fig)

    print(f"\n{'─'*50}")
    print(f"✅ 全部完成！")
    print(f"   HDF5 : {hdf5_path}")
    print(f"   EMG图: {emg_png}")
    print(f"   IMU图: {imu_png}")
    print(f"{'─'*50}")
    print(f"   下一步：cd ../02_处理 && python convert_to_forceband.py --name {name}")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="唯理 EMG 腕带数据采集 → 原始 HDF5 + 波形 PNG（零处理）")
    parser.add_argument("--port", type=str, default=None, help="串口号 (如 COM4)，不指定则自动检测")
    parser.add_argument("--duration", type=float, default=None,
                        help="采集时长(秒)。standard 默认 20；gross 固定 48；rest 默认 30")
    parser.add_argument("--delay", type=float, default=3.0, help="开始前倒计时(秒)，默认 3")
    parser.add_argument("--name", type=str, default="trial_001", help="输出文件名前缀")
    parser.add_argument("--protocol", type=str, default="standard", choices=["standard", "gross", "rest"],
                        help="采集协议: standard=通用动作(握拳/逐指) / gross=整手大动作(握拳/张手/捏/抬腕) / rest=静息基线(全程放松不动)")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录，默认 01_采集/data/calibration/")
    parser.add_argument("--list-ports", action="store_true", help="列出所有可用串口后退出")
    args = parser.parse_args()

    if args.list_ports:
        print("可用串口：")
        for p in serial.tools.list_ports.comports():
            print(f"  {p.device} — {p.description} [{p.manufacturer}]")
        return

    # 确定串口号
    port = args.port
    if port is None:
        port = auto_detect_port()
        if port is None:
            print("❌ 未检测到 CP2102 设备！请用 --port 指定或检查驱动安装")
            print("   运行 --list-ports 查看所有可用串口")
            sys.exit(1)
        print(f"🔍 自动检测到: {port}")

    # 输出目录
    if args.output_dir is None:
        script_dir = Path(__file__).resolve().parent
        output_dir = script_dir / "data" / "calibration"
    else:
        output_dir = Path(args.output_dir)

    # 确定采集时长
    if args.protocol == "gross":
        duration = 48.0
    elif args.protocol == "rest":
        duration = args.duration if args.duration is not None else 30.0
    else:
        duration = args.duration if args.duration is not None else 20.0

    collect(port=port, duration=duration, output_dir=output_dir, name=args.name, delay=args.delay, protocol=args.protocol)


if __name__ == "__main__":
    main()
