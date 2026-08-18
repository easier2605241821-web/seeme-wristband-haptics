#!/usr/bin/env python3
"""桥接脚本：唯理 EMG 腕带 → HDF5 (ForceBand格式) + CSV (人看) + PNG 波形图

用法：
  python collect_emg_imu.py --port COM3 --duration 20
  python collect_emg_imu.py --port COM3 --duration 20 --name trial_01

输出（默认在 01_采集/data/ 下）：
  trial_001.hdf5   → ForceBand emg2force 训练/推理直接可用
  trial_001.csv     → Excel 打开看原始数据 & 处理后的手指归一化值
  trial_001_emg.png → 8 通道 EMG 波形图
  trial_001_imu.png → IMU 加速度 + 角速度波形图
"""

from __future__ import annotations

import argparse
import csv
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
EXPECTED_HZ = 250  # 唯理固件实测采样率约 250Hz（此前误标为 1000，已修正）


def parse_emg_frame(data: bytes) -> list[float]:
    """解析 AA 帧：8 通道(3字节/通道) 24-bit 有符号 → μV"""
    vals = []
    for ch in range(8):
        offset = 5 + ch * 3
        raw = int.from_bytes(data[offset : offset + 3], "big", signed=True)
        vals.append(raw * EMG_SCALE)
    return vals


def parse_imu_frame(data: bytes) -> tuple[list[float], list[float]]:
    """解析 BB 帧：前3通道陀螺仪→rad/s, 后3通道加速度→m/s²"""
    vals = []
    for ch in range(6):
        offset = 5 + ch * 2
        raw = int.from_bytes(data[offset : offset + 2], "big", signed=True)
        vals.append(raw)
    gyro = [v * GYRO_SCALE for v in vals[:3]]
    acc = [v * ACC_SCALE for v in vals[3:6]]
    return gyro, acc


# ═══════════════════════════════════════════════════════════════════
# 四元数估计（陀螺仪积分 + 加速度 gravity 修正）
# ═══════════════════════════════════════════════════════════════════


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """四元数乘法 q1 ⊗ q2"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def madgwick_update(
    q: np.ndarray, gx: float, gy: float, gz: float, ax: float, ay: float, az: float, dt: float
) -> np.ndarray:
    """Madgwick AHRS 简化版：陀螺仪积分 + 加速度梯度下降修正"""
    beta = 0.1  # 增益（越大越信加速度）

    # 归一化加速度
    norm = np.sqrt(ax * ax + ay * ay + az * az) + 1e-10
    ax_n, ay_n, az_n = ax / norm, ay / norm, az / norm

    # 从当前四元数估计的重力方向
    qw, qx, qy, qz = q
    vx = 2.0 * (qx * qz - qw * qy)
    vy = 2.0 * (qw * qx + qy * qz)
    vz = qw * qw - qx * qx - qy * qy + qz * qz

    # Jacobian-based 梯度
    # ∂f/∂q for f = [2(qx*qz - qw*qy) - ax, 2(qw*qx + qy*qz) - ay, qw²-... - az]
    J = np.array(
        [
            [-2.0 * qy, 2.0 * qz, -2.0 * qw, 2.0 * qx],
            [2.0 * qx, 2.0 * qw, 2.0 * qz, 2.0 * qy],
            [2.0 * qw, -2.0 * qx, -2.0 * qy, 2.0 * qz],
        ]
    )
    f = np.array([vx - ax_n, vy - ay_n, vz - az_n])
    grad = J.T @ f  # 4-vector gradient
    grad_norm = np.linalg.norm(grad) + 1e-10
    grad = grad / grad_norm

    # 陀螺仪项
    omega = np.array([0.0, gx, gy, gz])
    q_dot_gyro = 0.5 * quat_multiply(q, omega)

    # 融合
    q_dot = q_dot_gyro - beta * grad
    q_new = q + q_dot * dt
    return q_new / np.linalg.norm(q_new)


# ═══════════════════════════════════════════════════════════════════
# 信号处理（包络滤波 + 归一化，用于 CSV 给人看）
# ═══════════════════════════════════════════════════════════════════


class EmgProcessor:
    """在线 EMG 包络滤波 + 动态归一化（非因果，适合实时显示）"""

    def __init__(self, n_channels: int = 8, alpha: float = 0.82):
        self.n_ch = n_channels
        self.alpha = alpha
        self.envelope = np.zeros(n_channels)
        self.dynamic_max = np.full(n_channels, 50.0)  # 初始动态范围
        self.baseline = np.zeros(n_channels)
        self.baseline_count = 0
        self.calibrated = False

    def calibrate(self, emg_buffer: np.ndarray) -> None:
        """用已采集的 EMG 数据做基线校准"""
        if len(emg_buffer) < 50:
            return
        self.baseline = np.mean(np.abs(emg_buffer), axis=0)
        self.threshold = self.baseline * 1.5 + 5.0
        self.calibrated = True
        print(f"  基线校准完成: {np.round(self.baseline, 1)} μV")
        print(f"  阈值: {np.round(self.threshold, 1)} μV")

    def process(self, emg_raw: np.ndarray) -> np.ndarray:
        """处理一帧 EMG：绝对值包络 → 归一化"""
        abs_emg = np.abs(emg_raw)
        self.envelope = self.envelope * self.alpha + abs_emg * (1 - self.alpha)

        # 动态范围追踪
        self.dynamic_max = np.maximum(
            self.dynamic_max * 0.995, np.maximum(self.envelope + 10, 5.0)
        )

        if self.calibrated:
            norm = np.clip(
                (self.envelope - self.threshold) / (self.dynamic_max - self.threshold + 1e-6),
                0.0,
                1.0,
            )
        else:
            norm = np.clip(self.envelope / (self.dynamic_max + 1e-6), 0.0, 1.0)
        return norm


# ═══════════════════════════════════════════════════════════════════
# 主采集循环
# ═══════════════════════════════════════════════════════════════════


def auto_detect_port() -> str | None:
    """自动检测 CP2102 串口"""
    for port in serial.tools.list_ports.comports():
        if "CP210" in port.description or "Silicon Labs" in port.manufacturer:
            return port.device
    return None


# ═══════════════════════════════════════════════════════════════════
# 动作提示音（音频引导：让用户听着声音做动作，无需看屏幕掐秒）
# ═══════════════════════════════════════════════════════════════════
# 音调约定：
#   低音(440Hz 长音)   = 放松、静止
#   双高音(1760Hz×2)   = 用力握拳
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
            elif action in ("grip", "go", "握拳", "张手", "拇指捏", "抬腕"):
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


def _build_calibration_schedule() -> list[tuple[float, str]]:
    """逐通道标定时刻表（固定 45 秒，不随 duration 缩放）。

    音调只有两种（比标准版简单，去掉了「数 N 声」）：
      「哔哔」两连高音 = 动下一根手指（拇指→食指→中指→无名→小指，顺序自动顺延，不用数）
      「嘟」低音     = 停、完全放松
    固定节奏：5s 基线放松 + 5 轮 × (5s 动 + 3s 停) = 45s。
    """
    cues = []
    for i in range(5):
        cues.append((5 + i * 8, "go"))        # 动下一根手指
        cues.append((5 + i * 8 + 5, "stop"))  # 停、放松
    return cues


def _build_gross_schedule() -> list[tuple[float, str]]:
    """整手大动作时刻表（固定 48 秒，不随 duration 缩放）。

    目的：替代逐指标定——用 4 个整手参与的自然大动作，一次性验证 8 通道是否全部
    有响应（尤其「握拳」会同时激活全部指屈肌，相当于一次通道存活检查）。

    动作顺序固定：握拳 → 张手 → 拇指捏 → 抬腕。
    音调与标定版一致（只有两种，无需数数）：
      「哔哔」两连高音 = 做下一个动作（用最大力，咬牙用吃奶的劲）
      「嘟」低音     = 完全放松
    固定节奏：8s 静息基线（等启动瞬态过去）+ 4 轮 × (5s 动 + 5s 停) = 48s。
    """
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

    # 缓冲区
    buf = bytearray()
    emg_list: list[np.ndarray] = []
    imu_list: list[np.ndarray] = []       # 10维: [qw,qx,qy,qz, gx,gy,gz, ax,ay,az]
    timestamp_list: list[float] = []      # EMG 帧时间戳
    imu_timestamp_list: list[float] = []  # IMU 帧时间戳（用于对齐到 EMG 时间轴）
    emg_norm_list: list[np.ndarray] = []  # 归一化后的 EMG (给 CSV 人看)

    # 四元数初始值
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # EMG 处理器
    emg_proc = EmgProcessor(n_channels=8)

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
    frame_count = 0
    emg_count = 0
    imu_count = 0

    # ── 动作提示音时刻表 ──
    if protocol == "calibration":
        cues = _build_calibration_schedule()
        cue_desc = "「哔哔」=动下一根手指 | 「嘟」=停放松"
    elif protocol == "gross":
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

    print(f"🎯 开始采集，时长 {duration}s，按 Ctrl+C 提前结束…")
    print(f"   采集中的 EMG 数据先缓存，{duration * 0.3:.0f}s 后用前 30% 做基线校准\n")

    try:
        while time.time() - start_time < duration:
            # 读串口
            chunk = ser.read(ser.in_waiting or 1)
            if chunk:
                buf.extend(chunk)

            # 解析帧
            while True:
                # 找帧头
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

                if marker == EMG_MARKER:
                    emg_raw = parse_emg_frame(frame)
                    emg_list.append(np.array(emg_raw, dtype=np.float32))
                    timestamp_list.append(now)
                    emg_count += 1
                    frame_count += 1

                    # 处理 + 存归一化值
                    emg_arr = np.array(emg_raw, dtype=np.float64)
                    emg_norm = emg_proc.process(emg_arr)
                    emg_norm_list.append(np.array(emg_norm, dtype=np.float32))

                elif marker == IMU_MARKER:
                    gyro, acc = parse_imu_frame(frame)
                    dt = 1.0 / EXPECTED_HZ  # ~4ms @250Hz
                    quat = madgwick_update(quat, gyro[0], gyro[1], gyro[2], acc[0], acc[1], acc[2], dt)
                    imu_data = np.array(
                        [quat[0], quat[1], quat[2], quat[3], gyro[0], gyro[1], gyro[2], acc[0], acc[1], acc[2]],
                        dtype=np.float32,
                    )
                    imu_list.append(imu_data)
                    imu_timestamp_list.append(now)
                    imu_count += 1
                else:
                    # Unknown marker, discard 1 byte and retry
                    buf = buf[1:]

                # 30% 进度时自动校准
                if not emg_proc.calibrated and len(emg_list) >= max(duration * EXPECTED_HZ * 0.3, 100):
                    emg_proc.calibrate(np.array(emg_list))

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
                fps = frame_count / elapsed if elapsed > 0 else 0
                print(
                    f"  [{elapsed:.0f}s / {duration}s] "
                    f"EMG: {emg_count}帧  IMU: {imu_count}帧  FPS: {fps:.0f}"
                )
                last_print = time.time()

    except KeyboardInterrupt:
        print("\n⚠️  手动中断采集")

    ser.close()
    elapsed = time.time() - start_time
    if winsound:
        winsound.Beep(1320, 400)  # 结束长哔
    print(f"\n✅ 采集结束，{elapsed:.1f}s，EMG={emg_count}帧，IMU={imu_count}帧")

    # ── 对齐 EMG 和 IMU 时间轴 ──
    # EMG 是主线，完整保留；IMU 帧率(~111Hz)低于 EMG(~250Hz)，用最近邻对齐到 EMG 时间戳
    n = len(emg_list)
    if n < 100:
        print("⚠️  数据量太少 (<100帧)，可能串口没数据，请检查设备")
        return

    emg_array = np.array(emg_list, dtype=np.float32)
    ts_array = np.array(timestamp_list, dtype=np.float64)
    emg_norm_array = np.array(emg_norm_list, dtype=np.float32)

    if imu_list:
        imu_array_raw = np.array(imu_list, dtype=np.float32)
        imu_ts = np.array(imu_timestamp_list, dtype=np.float64)
        imu_array = np.zeros((n, imu_array_raw.shape[1]), dtype=np.float32)
        for i, t in enumerate(ts_array):
            j = int(np.argmin(np.abs(imu_ts - t)))
            imu_array[i] = imu_array_raw[j]
    else:
        imu_array = np.zeros((n, 10), dtype=np.float32)

    # ── 保存 HDF5 (ForceBand 格式) ──
    hdf5_path = output_dir / f"{name}.hdf5"
    print(f"💾 保存 HDF5 → {hdf5_path}")
    # 实测采样率用「均值(总时长/总帧数)」而非中位数：唯理固件经 USB 突发发送，
    # 时间戳间隔中位数会系统性偏小(约2ms)，均值(约4ms)才是真实有效帧率(250Hz)
    dt_mean = float(np.mean(np.diff(ts_array))) if n > 1 else 1.0 / EXPECTED_HZ
    actual_hz = 1.0 / dt_mean if dt_mean > 0 else EXPECTED_HZ
    print(f"   实测采样率: {actual_hz:.1f} Hz")

    with h5py.File(hdf5_path, "w") as h5:
        ts_grp = h5.create_group("forceband/timeseries")
        ts_grp.create_dataset("timestamps", data=ts_array, dtype="float64")
        ts_grp.create_dataset("emg", data=emg_array, dtype="float32")
        ts_grp.create_dataset("imu", data=imu_array, dtype="float32")
        # force 留空（我们没力传感器），推理时不需要
        ts_grp.create_dataset("force", data=np.zeros((n, 5), dtype=np.float32), dtype="float32")
        h5.attrs["source"] = "唯理EMG神经腕带硬件版"
        h5.attrs["baud_rate"] = BAUD_RATE
        h5.attrs["sample_rate_hz"] = actual_hz
    print(f"   timestamps: {ts_array.shape}, emg: {emg_array.shape}, imu: {imu_array.shape}")

    # ── 保存 CSV ──
    csv_path = output_dir / f"{name}.csv"
    col_names = (
        ["timestamp"]
        + [f"emg_raw_{i}" for i in range(8)]
        + [f"emg_norm_{i}" for i in range(8)]
        + ["quat_w", "quat_x", "quat_y", "quat_z", "gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z"]
    )
    print(f"💾 保存 CSV → {csv_path}")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(col_names)
        for i in range(n):
            row = (
                [ts_array[i]]
                + list(emg_array[i])
                + list(emg_norm_array[i])
                + list(imu_array[i])
            )
            writer.writerow(row)

    # ── 画 EMG 波形图 ──
    emg_png = output_dir / f"{name}_emg.png"
    print(f"📊 生成 EMG 波形图 → {emg_png}")
    fig, axes = plt.subplots(4, 2, figsize=(18, 10), sharex=True)
    fig.suptitle(f"EMG 8-Channel Raw ({name}) — {n} frames, {elapsed:.1f}s", fontsize=14)
    y_max = np.percentile(np.abs(emg_array), 99) * 1.2 or 100
    for ch in range(8):
        ax = axes[ch // 2][ch % 2]
        ax.plot(ts_array, emg_array[:, ch], linewidth=0.3, color=f"C{ch}")
        ax.set_ylabel(f"Ch{ch} (μV)")
        ax.set_ylim(-y_max, y_max)
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[-1][0].set_xlabel("Time (s)")
    axes[-1][1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(emg_png, dpi=150)
    plt.close(fig)

    # ── 画 IMU 图 ──
    imu_png = output_dir / f"{name}_imu.png"
    print(f"📊 生成 IMU 波形图 → {imu_png}")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 8), sharex=True)
    fig.suptitle(f"IMU ({name})", fontsize=14)
    # 加速度
    for i, label in enumerate(["X", "Y", "Z"]):
        ax1.plot(ts_array, imu_array[:, 7 + i], linewidth=0.5, label=f"Acc{label}")
    ax1.set_ylabel("Acceleration (m/s²)")
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.3)
    # 陀螺仪
    for i, label in enumerate(["X", "Y", "Z"]):
        ax2.plot(ts_array, imu_array[:, 4 + i], linewidth=0.5, label=f"Gyro{label}")
    ax2.set_ylabel("Angular Velocity (rad/s)")
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(imu_png, dpi=150)
    plt.close(fig)

    # ── 画归一化 EMG ──
    norm_png = output_dir / f"{name}_emg_norm.png"
    print(f"📊 生成归一化 EMG 图 → {norm_png}")
    fig, axes = plt.subplots(4, 2, figsize=(18, 10), sharex=True)
    fig.suptitle(f"EMG Normalized ({name}) — 0=rest, 1=max activation", fontsize=14)
    for ch in range(8):
        ax = axes[ch // 2][ch % 2]
        ax.plot(ts_array, emg_norm_array[:, ch], linewidth=0.5, color=f"C{ch}")
        ax.set_ylabel(f"Ch{ch} norm")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[-1][0].set_xlabel("Time (s)")
    axes[-1][1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(norm_png, dpi=150)
    plt.close(fig)

    print(f"\n{'─'*50}")
    print(f"✅ 全部完成！")
    print(f"   HDF5 : {hdf5_path}")
    print(f"   CSV  : {csv_path}")
    print(f"   EMG图: {emg_png}")
    print(f"   IMU图: {imu_png}")
    print(f"   归一化: {norm_png}")
    print(f"{'─'*50}")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="唯理 EMG 腕带数据采集 → HDF5 + CSV + PNG")
    parser.add_argument("--port", type=str, default=None, help="串口号 (如 COM3)，不指定则自动检测")
    parser.add_argument("--duration", type=float, default=None,
                        help="采集时长(秒)。standard 默认 20；calibration 固定 45，忽略此参数")
    parser.add_argument("--delay", type=float, default=3.0, help="开始前倒计时(秒)，默认 3")
    parser.add_argument("--name", type=str, default="trial_001", help="输出文件名前缀")
    parser.add_argument("--protocol", type=str, default="standard", choices=["standard", "calibration", "gross", "rest"],
                        help="采集协议: standard=通用动作 / calibration=逐通道标定 / gross=整手大动作(握拳/张手/捏/抬腕) / rest=静息基线(全程放松不动)")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录，默认 01_采集/data/")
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
        output_dir = script_dir / "data"
    else:
        output_dir = Path(args.output_dir)

    # 确定采集时长：标定固定 45s、大动作固定 48s、静息固定 30s，均忽略 --duration
    if args.protocol == "calibration":
        duration = 45.0
    elif args.protocol == "gross":
        duration = 48.0
    elif args.protocol == "rest":
        duration = 30.0
    else:
        duration = args.duration if args.duration is not None else 20.0

    collect(port=port, duration=duration, output_dir=output_dir, name=args.name, delay=args.delay, protocol=args.protocol)


if __name__ == "__main__":
    main()
