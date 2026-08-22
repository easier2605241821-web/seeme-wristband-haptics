#!/usr/bin/env python3
"""推理脚本：HDF5 → ForceBand 预训练模型 → 五指力预测

用法：
  python infer_force.py --hdf5 data/trial_001.hdf5
  python infer_force.py --hdf5 data/trial_001.hdf5 --output-dir results/trial_001

需要先运行 collect_emg_imu.py 生成 HDF5 文件。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体（Windows），否则五指名「拇指/食指…」会显示为方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

import numpy as np
import torch
from math import gcd

from scipy.signal import resample_poly

# 把 emg2force 加入 sys.path
# emg2force 模块与 checkpoint 都放在 04_微调/ 下（整个工作流只此一份），
# 这里把 04_微调 目录加进 sys.path，让 `from emg2force...` 能跨目录解析。
_SCRIPT_DIR = Path(__file__).resolve().parent          # 03_推理/
_FINETUNE_DIR = _SCRIPT_DIR.parent / "04_微调"          # 工作流根/04_微调
for _p in (_SCRIPT_DIR, _FINETUNE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from emg2force.model import build_force_model
from emg2force.lightning import Emg2ForceModule

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

FINGER_NAMES = ["拇指 Thumb", "食指 Index", "中指 Middle", "无名 Ring", "小指 Pinky"]
DEFAULT_CHECKPOINT = _FINETUNE_DIR / "checkpoints" / "emg2force_prevforce_dinov2.ckpt"
WINDOW_LENGTH = 10000  # ForceBand 标准窗口
STRIDE = 1000  # 推理步长（重叠以平滑输出）


def load_hdf5(hdf5_path: Path) -> dict[str, np.ndarray]:
    """读取 HDF5，返回 emg/imu/timestamps"""
    with h5py.File(hdf5_path, "r") as h5:
        ts_grp = h5["forceband"]["timeseries"]
        emg = ts_grp["emg"][:]  # (N, 8) float32
        imu = ts_grp["imu"][:]  # (N, 10) float32
        timestamps = ts_grp["timestamps"][:]  # (N,) float64
    return {"emg": emg, "imu": imu, "timestamps": timestamps}


def preprocess(
    emg: np.ndarray, imu: np.ndarray, timestamps: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """预处理：减直流 + 重采样到 1000Hz，对齐 ForceBand 模型 STFT 的 sample_rate=1000。

    为什么需要：
      1. 唯理固件未隔直，μV 数据带 DC 偏置，STFT 的 DC bin 会堆出尖峰，
         导致静止时输出伪力。ForceBand 硬件前端是交流耦合（天生隔直），
         这里补上缺失的隔直。
      2. 模型 STFT 硬编码 sample_rate=1000（窗口 10000 帧 = 10 秒 @1000Hz），
         唯理约 250Hz，必须重采样到 1000Hz 对齐维度。
    """
    # 1. 减直流（逐段独立，每通道减自身均值）
    emg_dc = emg.mean(axis=0)
    log.info("   DC 偏置(每通道 μV): %s", np.round(emg_dc, 1))
    emg = emg - emg_dc

    # 2. 从时间戳估算实际采样率（比元数据更可信）
    #    用均值(总时长/总帧数)而非中位数：唯理固件经 USB 突发发送，
    #    中位数会系统性偏小(约2ms)，均值(约4ms)才是真实有效帧率(250Hz)
    dt = float(np.mean(np.diff(timestamps))) if len(timestamps) > 1 else 1.0 / 1000
    src_hz = 1.0 / dt if dt > 0 else 1000.0

    # 3. 重采样到 1000Hz（up/down 整数比，上采样和降采样通用）
    target_hz = 1000
    if abs(src_hz - target_hz) > 1:
        n_old = len(emg)
        up, down = target_hz, max(1, int(round(src_hz)))
        g = gcd(up, down)
        up, down = up // g, down // g
        emg = resample_poly(emg, up, down, axis=0)
        imu = resample_poly(imu, up, down, axis=0)
        n_new = len(emg)
        timestamps = np.linspace(timestamps[0], timestamps[-1], n_new)
        log.info("   重采样 %.1fHz → %dHz（%d → %d 帧）", src_hz, target_hz, n_old, n_new)

    return emg.astype(np.float32), imu.astype(np.float32), timestamps


def window_data(
    emg: np.ndarray, imu: np.ndarray, window_length: int, stride: int
) -> list[np.ndarray]:
    """将 EMG+IMU 切分成 (18, window_length) 窗口"""
    n = min(len(emg), len(imu))
    inp = np.concatenate([emg[:n], imu[:n]], axis=1)  # (N, 18)
    windows = []
    for start in range(0, n - window_length + 1, stride):
        win = inp[start : start + window_length]  # (W, 18)
        windows.append(win.T.astype(np.float32))  # (18, W)
    return windows


def run_inference(
    hdf5_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    device: torch.device,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. 加载数据 ──
    log.info("📂 加载 HDF5: %s", hdf5_path)
    data = load_hdf5(hdf5_path)
    emg, imu, timestamps = data["emg"], data["imu"], data["timestamps"]
    n_total = min(len(emg), len(imu))
    log.info("   EMG: %s, IMU: %s, timestamps: %s", emg.shape, imu.shape, timestamps.shape)

    # ── 1.5 预处理：减直流 + 重采样到 1000Hz ──
    emg, imu, timestamps = preprocess(emg, imu, timestamps)
    n_total = min(len(emg), len(imu))

    # ── 2. 切窗口 ──
    log.info("🪟 切分窗口 (长度=%d, 步长=%d)", WINDOW_LENGTH, STRIDE)
    windows = window_data(emg, imu, WINDOW_LENGTH, STRIDE)
    log.info("   共 %d 个窗口", len(windows))

    if len(windows) == 0:
        log.error("❌ 数据太少，不足一个窗口 (%d < %d)", n_total, WINDOW_LENGTH)
        log.error("   请采集至少 10 秒的数据（约 10000 帧）")
        sys.exit(1)

    # ── 3. 加载模型 ──
    log.info("🧠 加载模型: %s", checkpoint_path)
    if not checkpoint_path.exists():
        log.error("❌ 找不到 checkpoint: %s", checkpoint_path)
        log.error("   请确认 04_微调/checkpoints/ 下有 .ckpt 文件")
        sys.exit(1)

    net = build_force_model(use_prev_force=True, backbone="vit_small_patch14_reg4_dinov2.lvd142m")
    model = Emg2ForceModule(net)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        log.warning("   Missing keys: %d (ignored)", len(missing))
    if unexpected:
        log.warning("   Unexpected keys: %d (ignored)", len(unexpected))
    model.eval().to(device)
    log.info("   模型加载完成 (use_prev_force=True)")

    # ── 4. 推理 ──
    log.info("🚀 开始推理…")
    all_preds = []
    prev_force = torch.zeros(1, 5, device=device)

    with torch.no_grad():
        for i, win in enumerate(windows):
            inp = torch.from_numpy(win).unsqueeze(0).to(device)  # (1, 18, W)
            batch = {
                "input": inp,
                "target": None,  # 无 ground truth
                "prev_force": prev_force,
            }
            pred, _, _ = model(batch)  # (1, 5, 2000) or (1, 5, W)
            # 重采样到输入长度
            if pred.shape[-1] != inp.shape[-1]:
                pred = torch.nn.functional.interpolate(
                    pred, size=inp.shape[-1], mode="linear", align_corners=False
                )
            # 取下个窗口的 prev_force
            prev_force = pred[:, :, -1].detach()

            # 取前 stride 帧（避免重叠部分重复）
            chunk = pred[0, :, :STRIDE].cpu().numpy()  # (5, stride)
            all_preds.append(chunk.T)  # (stride, 5)

            if (i + 1) % max(1, len(windows) // 10) == 0:
                log.info("   进度: %d/%d 窗口", i + 1, len(windows))

    # 拼接 + 截断到原始长度
    force_pred = np.concatenate(all_preds, axis=0)  # (M, 5)
    force_pred = force_pred[:n_total]  # 截断到原始帧数

    log.info("   预测完成: %s", force_pred.shape)

    # ── 5. 保存预测结果 ──
    # 保存为 numpy
    np.save(output_dir / "force_prediction.npy", force_pred)

    # 保存为 CSV
    csv_lines = ["timestamp"] + FINGER_NAMES
    csv_data = np.column_stack([timestamps[: len(force_pred)], force_pred])
    np.savetxt(
        output_dir / "force_prediction.csv",
        csv_data,
        delimiter=",",
        header=",".join(csv_lines),
        comments="",
        fmt=["%.4f"] + ["%.2f"] * 5,
    )
    log.info("💾 CSV 已保存: %s", output_dir / "force_prediction.csv")

    # ── 6. 画图 ──
    log.info("📊 生成五指力预测图…")
    n_plot = min(len(force_pred), 200000)  # 最多画 20 万点
    t_plot = timestamps[:n_plot]
    f_plot = force_pred[:n_plot]

    fig, axes = plt.subplots(5, 1, figsize=(24, 14), sharex=True)
    fig.suptitle(
        f"ForceBand 五指力预测\n"
        f"输入: {hdf5_path.name} ({n_total} 帧, {timestamps[-1]:.1f}s)\n"
        f"⚠️ 无地面真值(无力传感器)，仅展示模型预测趋势",
        fontsize=12,
    )
    for c in range(5):
        ax = axes[c]
        ax.plot(t_plot, f_plot[:, c], linewidth=0.5, color=f"C{c}")
        ax.set_ylabel(FINGER_NAMES[c])
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.set_ylim(
            max(-10, np.percentile(f_plot[:, c], 0.5) - 20),
            np.percentile(f_plot[:, c], 99.5) + 20,
        )
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    png_path = output_dir / "force_prediction.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    log.info("   图片已保存: %s", png_path)

    # ── 7. 统计摘要 ──
    log.info("\n%s", "=" * 50)
    log.info("📋 五指力预测统计")
    log.info("%s", "=" * 50)
    log.info("%-12s %10s %10s %10s %10s", "手指", "均值", "标准差", "最大值", "最小值")
    for c in range(5):
        vals = force_pred[:, c]
        log.info(
            "%-12s %10.2f %10.2f %10.2f %10.2f",
            FINGER_NAMES[c],
            vals.mean(),
            vals.std(),
            vals.max(),
            vals.min(),
        )
    log.info("%s", "=" * 50)

    # ── 8. 判断提示 ──
    # 如果所有手指的变化幅度都很小 (< 5 std)，可能模型不适用
    overall_std = force_pred.std()
    log.info("\n💡 判断:")
    if overall_std < 5:
        log.info("   预测值变化很小 (std=%.1f)，可能原因：", overall_std)
        log.info("   1) 采集时手指没有明显动作")
        log.info("   2) 腕带信号分布与训练数据差异大，模型未能迁移")
        log.info("   3) 通道映射不对（可尝试调整 EMG 通道顺序）")
    elif overall_std < 20:
        log.info("   预测有一定波动 (std=%.1f)，可初步认为数据通道打通", overall_std)
        log.info("   建议：录制视频 + 同步采集，对比手指动作与预测曲线")
    else:
        log.info("   预测波动较大 (std=%.1f)，检查采集过程中是否有电极松动", overall_std)

    log.info("\n✅ 全部完成 → %s", output_dir)


def main():
    parser = argparse.ArgumentParser(description="ForceBand 五指力推理")
    parser.add_argument(
        "--hdf5", type=str, required=True, help="HDF5 文件路径 (由 collect_emg_imu.py 生成)"
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint 路径")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = parser.parse_args()

    hdf5_path = Path(args.hdf5)
    if not hdf5_path.exists():
        log.error("❌ HDF5 文件不存在: %s", hdf5_path)
        sys.exit(1)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else DEFAULT_CHECKPOINT

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = hdf5_path.parent / f"{hdf5_path.stem}_results"

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    log.info("🖥️  设备: %s", device)

    run_inference(hdf5_path, checkpoint_path, output_dir, device)


if __name__ == "__main__":
    main()
