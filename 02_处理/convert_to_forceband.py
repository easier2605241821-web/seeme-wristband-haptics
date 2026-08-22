#!/usr/bin/env python3
"""数据处理脚本：唯理原生数据 → ForceBand 标准 1000Hz HDF5

【数据流】采集层 collect_sync.py 只做「零处理落盘」，本脚本负责全部
预处理，产出官方 ForceBand released checkpoint 所需的 1000Hz 模型输入。

  输入（collect_sync.py 产出，默认 01_采集/data/calibration/）：
    {name}_raw.hdf5
        weili/emg/ts       (N_emg,) float64  host 接收时间戳（相对 t0，秒）——EMG 时间轴
        weili/emg/data     (N_emg,8) float32 原始 μV（未减直流）
        weili/imu/ts       (N_imu,) float64  host 接收时间戳——IMU 时间轴
        weili/imu/data     (N_imu,6) float32 [ax,ay,az,gx,gy,gz]
    {name}_force.csv
        device_ms, host_s, a0..a7
        ← device_ms 固件 t_ms（仅 drift 分析用）；host_s 用于对齐

  处理步骤（250→1000Hz aligned preprocessing，采样率不假设固定值）：
    1. EMG 减直流：每通道减自身均值，对齐 ForceBand 硬件前端的天生隔直
    2. IMU [ax,ay,az,gx,gy,gz] → Madgwick 四元数（dt = IMU host 时间戳的中位间隔，实测）
    3. FSR：丢 A5-A7，通道重排 [A4,A3,A2,A1,A0] → thumb..pinky
       （第一波不做牛顿标定）
    4. FSR baseline correction：ADC_rel = ADC - ADC_baseline
       baseline 默认取每通道前 baseline_sec 秒（静息段）的均值，
       使静息时读数归零，得到「Relative FSR Response」。
       注意：本脚本只做 baseline（→ ADC_rel），不做归一化；归一化
       （÷ 全局 max → ~0~1）在训练侧 emg2force/data.py 的 dataset 层完成。
    5. 三流用各自 host 时间戳（同一 perf_counter 时钟）线性插值，
       对齐到统一 1000Hz 均匀网格 → 这就是「共同时间基准」。
       EMG / IMU / FSR 各自独立重采样，采样率由时间戳实测，不写死固定 Hz。
    6. 写出 ForceBand 标准 HDF5

  输出（默认 02_处理/data/demos_weili/）：
    {name}.hdf5 → forceband/timeseries/{timestamps, emg(8), imu(10), force(5)}

关键决策：
  - 原始数据由采集层完整保留，本脚本只读不改 → 供后续 Native 模型适配与重训使用
  - 1000Hz 是「额外生成的模型输入版本」，与原始数据并存
  - 腕带 EMG/IMU 用「host 接收时间戳」（同一 perf_counter 时钟，非重建时间轴），
    FSR 用 host_s；两者同一 host 时钟基准，可直接对齐。
    FSR 的 device_ms 仅用于 drift 诊断，不参与对齐。

用法：
  python convert_to_forceband.py --all                 # 转换 data/calibration 下所有配对文件
  python convert_to_forceband.py --one session_01      # 只转换单个 session
  python convert_to_forceband.py --all --baseline-sec 3.0   # 自定义静息基线时长
  python convert_to_forceband.py --all --no-baseline   # 保留 ADC 原值（不做 baseline）
  python convert_to_forceband.py --all --no-force      # 无 FSR 模式（仅 EMG+IMU 双流重采样验证）
  python convert_to_forceband.py --raw-dir <目录> --out-dir <目录>

依赖：
  pip install numpy scipy h5py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import interp1d

# ═══════════════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════════════

TARGET_HZ = 1000          # ForceBand 官方 checkpoint 采样率（1kHz, upsampled）
FSR_CH_ORDER = [4, 3, 2, 1, 0]  # A0=小指..A4=拇指 → ForceBand (thumb,index,middle,ring,pinky)
DEFAULT_BASELINE_SEC = 2.0  # 默认取前 2 秒作为静息段求 FSR baseline

SCRIPT_DIR = Path(__file__).resolve().parent          # 02_处理/
WORKFLOW_ROOT = SCRIPT_DIR.parent                      # 工作流根目录
DEFAULT_RAW_DIR = WORKFLOW_ROOT / "01_采集" / "data" / "calibration"
DEFAULT_OUT_DIR = SCRIPT_DIR / "data" / "demos_weili"


# ═══════════════════════════════════════════════════════════════════
# Madgwick AHRS（加速度 + 陀螺仪 → 四元数）
# ═══════════════════════════════════════════════════════════════════

def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def madgwick_ahrs(acc: np.ndarray, gyro: np.ndarray, dt: float, beta: float = 0.1) -> np.ndarray:
    """
    Madgwick AHRS 滤波：原始加速度(m/s²) + 角速度(rad/s) → 四元数序列

    Parameters
    ----------
    acc  : (N, 3)  加速度 [ax, ay, az] in m/s²
    gyro : (N, 3)  角速度 [gx, gy, gz] in rad/s
    dt   : float   采样间隔（秒），实测中位间隔
    beta : float   增益（越大越信加速度，默认 0.1）

    Returns
    -------
    quats : (N, 4)  四元数 [w, x, y, z]
    """
    n = len(acc)
    quats = np.zeros((n, 4), dtype=np.float64)
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for i in range(n):
        gx, gy, gz = gyro[i]
        ax, ay, az = acc[i]

        # 归一化加速度
        norm = np.sqrt(ax * ax + ay * ay + az * az) + 1e-10
        ax_n, ay_n, az_n = ax / norm, ay / norm, az / norm

        # 从当前四元数估计重力方向
        qw, qx, qy, qz = q
        vx = 2.0 * (qx * qz - qw * qy)
        vy = 2.0 * (qw * qx + qy * qz)
        vz = qw * qw - qx * qx - qy * qy + qz * qz

        # Jacobian 梯度
        f = np.array([vx - ax_n, vy - ay_n, vz - az_n])
        J = np.array([
            [-2.0 * qy,  2.0 * qz, -2.0 * qw,  2.0 * qx],
            [ 2.0 * qx,  2.0 * qw,  2.0 * qz,  2.0 * qy],
            [ 2.0 * qw, -2.0 * qx, -2.0 * qy,  2.0 * qz],
        ])
        grad = J.T @ f
        grad = grad / (np.linalg.norm(grad) + 1e-10)

        # 陀螺仪项
        q_dot_gyro = 0.5 * quat_multiply(q, np.array([0.0, gx, gy, gz]))
        q_new = q + (q_dot_gyro - beta * grad) * dt
        q = q_new / np.linalg.norm(q_new)
        quats[i] = q

    return quats.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════
# 时间戳稳健化 + 数据对齐
# ═══════════════════════════════════════════════════════════════════

def _monotonic(ts: np.ndarray) -> np.ndarray:
    """把时间戳序列修正为严格单调递增（消除串口成块到达造成的相邻相等/回退）。

    对相邻相等或回退处累加纳秒级增量，不改变有效时间语义，仅供 interp1d 使用。
    """
    ts = np.asarray(ts, dtype=np.float64)
    ts = np.maximum.accumulate(ts)  # 单调不减
    eps = 1e-9  # 1 纳秒
    inc = np.cumsum(np.concatenate([[0.0], (np.diff(ts) <= 0).astype(np.float64)])) * eps
    return ts + inc


def align_to_grid(
    ts_emg: np.ndarray,
    emg: np.ndarray,
    ts_imu: np.ndarray,
    imu: np.ndarray,
    ts_force: np.ndarray,
    force: np.ndarray,
    target_hz: int = TARGET_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    把 EMG / IMU / Force 三个各自带独立 host 时间戳的数据流，
    各自线性插值重采样到统一 target_hz 均匀网格（取三者时间交集）。

    返回: (timestamps, emg, imu, force)，timestamps 从 0 开始。
    """
    # 稳健化：确保各流时间戳严格递增
    ts_emg = _monotonic(ts_emg)
    ts_imu = _monotonic(ts_imu)
    ts_force = _monotonic(ts_force)

    t_start = max(ts_emg[0], ts_imu[0], ts_force[0])
    t_end = min(ts_emg[-1], ts_imu[-1], ts_force[-1])
    duration = t_end - t_start

    if duration <= 0:
        raise ValueError(
            f"三流时间戳无交集！EMG=[{ts_emg[0]:.2f}, {ts_emg[-1]:.2f}], "
            f"IMU=[{ts_imu[0]:.2f}, {ts_imu[-1]:.2f}], "
            f"Force=[{ts_force[0]:.2f}, {ts_force[-1]:.2f}]"
        )

    n = max(1, int(round(duration * target_hz)))
    t_new = t_start + np.arange(n) / target_hz  # 严格 target_hz 间距

    emg_new = interp1d(ts_emg, emg, axis=0, kind="linear",
                       bounds_error=False, fill_value="extrapolate")(t_new)
    imu_new = interp1d(ts_imu, imu, axis=0, kind="linear",
                       bounds_error=False, fill_value="extrapolate")(t_new)
    force_new = interp1d(ts_force, force, axis=0, kind="linear",
                         bounds_error=False, fill_value="extrapolate")(t_new)

    ts_out = t_new - t_start  # 从 0 开始

    return (ts_out.astype(np.float64), emg_new.astype(np.float32),
            imu_new.astype(np.float32), force_new.astype(np.float32))


# ═══════════════════════════════════════════════════════════════════
# 单段转换
# ═══════════════════════════════════════════════════════════════════

def convert_one(
    raw_hdf5: Path,
    force_csv: Path | None,
    output_path: Path,
    baseline_sec: float = DEFAULT_BASELINE_SEC,
    do_baseline: bool = True,
) -> None:
    has_force = force_csv is not None
    print(f"  读取: {raw_hdf5.name}" + (f" + {force_csv.name}" if has_force else "（无 FSR）"))

    # ── 1. 读取唯理原生数据（EMG / IMU 各自独立 host 时间戳）──
    #     新 schema：weili/emg/{ts,data} + weili/imu/{ts,data}
    #     兼容旧 schema：weili/timeseries/{emg_host_rx_s, emg, imu_host_rx_s, imu_raw}
    with h5py.File(raw_hdf5, "r") as h5:
        if "weili/emg" in h5:
            ts_emg = h5["weili/emg/ts"][:]
            emg = h5["weili/emg/data"][:]
            ts_imu = h5["weili/imu/ts"][:]
            imu_raw = h5["weili/imu/data"][:]
        else:
            ts_emg = h5["weili/timeseries/emg_host_rx_s"][:]
            emg = h5["weili/timeseries/emg"][:]
            ts_imu = h5["weili/timeseries/imu_host_rx_s"][:]
            imu_raw = h5["weili/timeseries/imu_raw"][:]

    # ── 1.5 EMG 减直流（逐段独立，每通道减自身均值）──
    #      唯理固件未隔直，输出带 DC 偏置，会在 STFT DC bin 堆尖峰，
    #      导致静止时伪力响应。减直流对齐 ForceBand 硬件前端的天生隔直。
    emg_dc = emg.mean(axis=0)
    print(f"  EMG DC 偏置(每通道 μV): {np.round(emg_dc, 1)}")
    emg = emg - emg_dc

    # ── 2. 读取 FSR CSV（device_ms + host_s + 8 通道 ADC 原始值）──
    if has_force:
        force_rows: list[tuple[float, np.ndarray]] = []
        device_ms: list[int] = []
        with open(force_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                host_s = float(row["host_s"])          # 对齐用 host 时间戳
                device_ms.append(int(row["device_ms"]))  # 仅诊断用
                adc8 = np.array([float(row[f"a{i}"]) for i in range(8)], dtype=np.float32)
                force_rows.append((host_s, adc8))

        if not force_rows:
            print(f"  ⚠️  {force_csv.name} 为空，跳过")
            return

        ts_force = np.array([r[0] for r in force_rows], dtype=np.float64)
        adc8 = np.stack([r[1] for r in force_rows])
        device_ms = np.array(device_ms, dtype=np.int64)

        # 丢弃 A5-A7，通道重排 [A4,A3,A2,A1,A0] → (thumb,index,middle,ring,pinky)
        # 第一波不做牛顿标定（标定推迟到第二波）
        force = adc8[:, FSR_CH_ORDER].astype(np.float32)

        # ── 2.5 FSR baseline correction（文档第八节：ADC_rel = ADC - ADC_baseline）──
        if do_baseline:
            # baseline = 每通道前 baseline_sec 秒（静息段）的均值
            mask = ts_force <= (ts_force[0] + baseline_sec)
            if mask.sum() < 2:
                # 静息段样本太少时退化为全段低分位（5%）
                baseline = np.percentile(force, 5, axis=0)
                print(f"  ⚠️  前 {baseline_sec}s 静息段样本不足(<2)，改用全段 5% 分位作 baseline")
            else:
                baseline = force[mask].mean(axis=0)
            print(f"  FSR baseline(thumb..pinky ADC): {np.round(baseline, 0)}")
            force = force - baseline
        else:
            baseline = None
            print(f"  FSR 未做 baseline（保留 ADC 原值）")
    else:
        # 无 FSR 模式（--no-force 采集）：force 通道置零，时间轴借用 EMG，
        # 仅用于 EMG + IMU 双流重采样到 1000Hz 的验证（任务四：保持时间同步）。
        print("  ℹ️  无 FSR（--no-force），force 通道置零，仅 EMG+IMU 双流重采样验证")
        ts_force = ts_emg.copy()
        force = np.zeros((len(ts_emg), 5), dtype=np.float32)
        baseline = None

    # ── 3. IMU → 四元数（Madgwick，dt = IMU host 时间戳中位间隔，实测）──
    acc = imu_raw[:, :3]     # (N,3) [ax,ay,az] m/s²
    gyro = imu_raw[:, 3:]    # (N,3) [gx,gy,gz] rad/s
    # dt 用 IMU 时间戳中位间隔实测（不写死固定 Hz）；样本不足时的极端兜底用 1ms
    dt = float(np.median(np.diff(_monotonic(ts_imu)))) if len(ts_imu) > 1 else 1.0 / TARGET_HZ
    quats = madgwick_ahrs(acc, gyro, dt)

    # 拼成标准 IMU 10 维：[qw,qx,qy,qz, gx,gy,gz, ax,ay,az]
    imu_full = np.concatenate([quats, gyro.astype(np.float32), acc.astype(np.float32)], axis=1)

    # ── 4. 三流各自重采样 + 上采样到 1000Hz（统一用 host 时间戳 = 共同时间基准）──
    ts, emg_a, imu_a, force_a = align_to_grid(
        ts_emg, emg, ts_imu, imu_full, ts_force, force, target_hz=TARGET_HZ
    )

    # ── 5. 写出标准 ForceBand HDF5 ──
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as h5:
        g = h5.create_group("forceband/timeseries")
        g.create_dataset("timestamps", data=ts)
        g.create_dataset("emg", data=emg_a)
        g.create_dataset("imu", data=imu_a)
        g.create_dataset("force", data=force_a)
        if has_force:
            h5.attrs["source"] = "唯理EMG腕带 + Arduino FSR 8ch（原生→1000Hz模型输入，采样率实测）"
            h5.attrs["force_unit"] = ("Relative FSR Response（ADC - baseline，未标定牛顿）"
                                      if do_baseline else "ADC raw（未 baseline，未标定牛顿）")
            h5.attrs["baseline_sec"] = baseline_sec if do_baseline else 0.0
            h5.attrs["align_clock"] = ("腕带 host 接收时间戳 + FSR host_s（同一 perf_counter 时钟基准），"
                                      "各自独立重采样到 1000Hz")
        else:
            h5.attrs["source"] = "唯理EMG腕带（无 FSR，仅 EMG+IMU 重采样验证）"
            h5.attrs["force_unit"] = "全零（无 FSR）"
            h5.attrs["baseline_sec"] = 0.0
            h5.attrs["align_clock"] = ("腕带 host 接收时间戳（EMG/IMU 同一 perf_counter 时钟），"
                                      "EMG+IMU 双流各自独立重采样到 1000Hz")
        h5.attrs["sample_rate_hz"] = TARGET_HZ

    if has_force:
        print(f"  → {output_path.name}: {len(ts)} frames @{TARGET_HZ}Hz ({ts[-1]:.1f}s)  "
              f"EMG范围=[{emg_a.min():.0f}, {emg_a.max():.0f}] μV  "
              f"Force范围=[{force_a.min():.0f}, {force_a.max():.0f}] ADC")
    else:
        print(f"  → {output_path.name}: {len(ts)} frames @{TARGET_HZ}Hz ({ts[-1]:.1f}s)  "
              f"EMG范围=[{emg_a.min():.0f}, {emg_a.max():.0f}] μV  force 全零（无 FSR）")


# ═══════════════════════════════════════════════════════════════════
# 批量转换
# ═══════════════════════════════════════════════════════════════════

def find_pairs(raw_dir: Path, no_force: bool = False) -> list[tuple[Path, Path | None]]:
    """扫描 raw_dir 中所有 {name}_raw.hdf5，配对同名 {name}_force.csv。
    no_force=True 时不要求 force.csv（force_csv 置 None）。"""
    raw_dir = Path(raw_dir)
    pairs: list[tuple[Path, Path | None]] = []
    for raw_hdf5 in sorted(raw_dir.glob("*_raw.hdf5")):
        base = raw_hdf5.name[:-len("_raw.hdf5")]
        force_csv = raw_hdf5.with_name(f"{base}_force.csv")
        if no_force:
            pairs.append((raw_hdf5, None))
        else:
            pairs.append((raw_hdf5, force_csv))
    return pairs


def convert_all(raw_dir: Path, out_dir: Path, baseline_sec: float, do_baseline: bool,
                no_force: bool = False) -> None:
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"原始数据目录: {raw_dir}")
    print(f"输出目录:     {out_dir}\n")

    pairs = find_pairs(raw_dir, no_force)
    if not pairs:
        print("❌ 未找到任何 *_raw.hdf5 文件")
        print(f"   请确认采集输出在: {raw_dir}")
        return

    converted = 0
    for raw_hdf5, force_csv in pairs:
        base = raw_hdf5.name[:-len("_raw.hdf5")]
        if force_csv is not None and not force_csv.exists():
            print(f"  ⚠️  {raw_hdf5.name} 缺少配对 {force_csv.name}，跳过")
            continue
        out_path = out_dir / f"{base}.hdf5"
        try:
            convert_one(raw_hdf5, force_csv, out_path, baseline_sec, do_baseline)
            converted += 1
        except Exception as e:
            print(f"  ❌ 转换失败 {base}: {e}")

    print(f"\n✅ 共转换 {converted} 段数据 → {out_dir}")
    if converted == 0:
        print("   请确认 raw_dir 下有 {name}_raw.hdf5 文件（无 FSR 时加 --no-force）")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="唯理原生 → ForceBand 标准 1000Hz HDF5（减直流 + Madgwick + baseline + 三流各自重采样 + 上采样）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python convert_to_forceband.py --all                 # 转换 data/calibration 下所有配对文件
  python convert_to_forceband.py --one session_01      # 只转换单个 session
  python convert_to_forceband.py --all --baseline-sec 3.0
  python convert_to_forceband.py --all --no-baseline   # 保留 ADC 原值
  python convert_to_forceband.py --all --no-force      # 无 FSR 模式（仅 EMG+IMU 双流重采样验证）
  python convert_to_forceband.py --raw-dir <目录> --out-dir <目录>

注意：第一波不标定牛顿，force 字段 = ADC - 静息基线（Relative FSR Response）。
      --no-force 模式下 force 通道全零，仅用于验证 EMG(250Hz)+IMU(实测)→1000Hz 的重采样与时间同步。
        """,
    )
    parser.add_argument("--all", action="store_true", help="批量转换所有配对文件")
    parser.add_argument("--one", type=str, default=None,
                        help="只转换单个 session（如 session_01，省略 _raw/_force 后缀）")
    parser.add_argument("--raw-dir", type=str, default=None,
                        help=f"原始数据目录（默认 {DEFAULT_RAW_DIR}）")
    parser.add_argument("--out-dir", type=str, default=None,
                        help=f"输出目录（默认 {DEFAULT_OUT_DIR}）")
    parser.add_argument("--baseline-sec", type=float, default=DEFAULT_BASELINE_SEC,
                        help=f"FSR baseline 静息段时长（秒），默认 {DEFAULT_BASELINE_SEC}")
    parser.add_argument("--no-baseline", action="store_true",
                        help="不做 baseline correction，保留 ADC 原值")
    parser.add_argument("--no-force", action="store_true",
                        help="无 FSR 模式（不要求 _force.csv，force 通道全零）")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir) if args.raw_dir else DEFAULT_RAW_DIR
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR
    do_baseline = not args.no_baseline
    no_force = args.no_force

    if args.one:
        raw_hdf5 = raw_dir / f"{args.one}_raw.hdf5"
        if not raw_hdf5.exists():
            print(f"❌ 找不到 {raw_hdf5}")
            sys.exit(1)
        if no_force:
            force_csv = None
        else:
            force_csv = raw_dir / f"{args.one}_force.csv"
            if not force_csv.exists():
                print(f"❌ 找不到 {force_csv}（无 FSR 时加 --no-force）")
                sys.exit(1)
        convert_one(raw_hdf5, force_csv, out_dir / f"{args.one}.hdf5",
                    args.baseline_sec, do_baseline)
        return

    if args.all:
        convert_all(raw_dir, out_dir, args.baseline_sec, do_baseline, no_force)
        return

    # 无参数时显示帮助
    parser.print_help()


if __name__ == "__main__":
    main()
