#!/usr/bin/env python3
"""Zero-shot 推理：唯理腕带（已转换 1000Hz HDF5）→ ForceBand 官方预训练 checkpoint

【目的】验证唯理腕带在【无微调】情况下能否迁移 ForceBand 官方预训练模型。

【输入】convert_to_forceband.py 已产出的 1000Hz 标准 HDF5：
    forceband/timeseries/{timestamps, emg(8), imu(10), force(5)}
    其中 emg 已减直流、imu 已是 [quat4, gyro3, acc3]、三流已各自重采样到 1000Hz。

【本脚本不再做任何预处理】——减直流 / Madgwick / 重采样已在上游完成，
这里只做「窗口化 + prev_force 自回归 rollout + 前向」，避免二次预处理。

【rollout 口径】对齐官方 emg2force/eval.py 的 collect_predictions_per_session_rollout：
    - 非重叠窗口（window_length=10000，stride=10000）
    - session 起始 prev_force = zeros(5)
    - 每窗口取预测末帧作为下一窗口 prev_force（自回归）

【FSR 相关性】若 force 数据集非全零（有 FSR 同步），按通道计算 Pearson r；
否则跳过并在结果中显式说明（当前新数据均无 FSR）。

用法:
  python zero_shot_infer.py --hdf5 <path.hdf5>
  python zero_shot_infer.py --hdf5 <path.hdf5> --output-dir <dir> --cpu
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体（Windows），否则「拇指/食指…」显示为方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

import torch

# 把 emg2force 加入 sys.path（模块与 checkpoint 都在 04_微调/ 下，工作流只此一份）
_SCRIPT_DIR = Path(__file__).resolve().parent          # 03_推理/
_FINETUNE_DIR = _SCRIPT_DIR.parent / "04_微调"          # 工作流根/04_微调
for _p in (_SCRIPT_DIR, _FINETUNE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from emg2force.model import build_force_model          # noqa: E402
from emg2force.lightning import Emg2ForceModule        # noqa: E402

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

FINGER_NAMES = ["拇指 Thumb", "食指 Index", "中指 Middle", "无名 Ring", "小指 Pinky"]
DEFAULT_CHECKPOINT = _FINETUNE_DIR / "checkpoints" / "emg2force_prevforce_dinov2.ckpt"
WINDOW_LENGTH = 10000  # ForceBand 标准窗口（10 秒 @1000Hz）


# ───────────────────────────────────────────────────────────────────────
# 数据读取（零预处理）
# ───────────────────────────────────────────────────────────────────────

def load_converted(hdf5_path: Path, emg_24col: bool = False) -> dict[str, np.ndarray]:
    """读取已转换的 1000Hz HDF5，返回 emg/imu/timestamps/force（原样，不预处理）。

    emg_24col=True 时按官方 demo 布局取 emg[:, 1:9]（col0 是 0-255 时间字节，非生理信号）。
    官方 data.py 的等价逻辑：`emg[:, 1:9] if emg.shape[1] > 8 else emg`。
    """
    with h5py.File(hdf5_path, "r") as h5:
        ts = h5["forceband"]["timeseries"]
        emg = ts["emg"][:]            # (N, 8) 或 (N, 24)
        if emg_24col:
            emg = emg[:, 1:9]         # 官方 demo 24 列布局 → 取真实 8 通道
        imu = ts["imu"][:]            # (N, 10) float32
        timestamps = ts["timestamps"][:]  # (N,) float64
        force = ts["force"][:] if "force" in ts else np.zeros((len(emg), 5), dtype=np.float32)
    return {"emg": emg, "imu": imu, "timestamps": timestamps, "force": force}


# ───────────────────────────────────────────────────────────────────────
# 模型加载
# ───────────────────────────────────────────────────────────────────────

def load_checkpoint_module(checkpoint_path: Path, device: torch.device,
                           use_prev_force: bool | None = None) -> Emg2ForceModule:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    backbone = cfg.get("backbone_timm_id") or "vit_small_patch14_reg4_dinov2.lvd142m"
    # 默认沿用 checkpoint 自身配置；显式传入 use_prev_force 时覆盖（审计：禁用 prev_force）
    if use_prev_force is None:
        use_prev_force = bool(cfg.get("use_prev_force", True))

    log.info("  checkpoint config: %s", cfg)
    log.info("  use_prev_force=%s", use_prev_force)
    net = build_force_model(use_prev_force=use_prev_force, backbone=backbone)
    model = Emg2ForceModule(net)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        log.warning("  Missing keys: %d (e.g. %s)", len(missing), missing[:3])
    if unexpected:
        log.warning("  Unexpected keys: %d (e.g. %s)", len(unexpected), unexpected[:3])
    model.eval().to(device)
    return model


# ───────────────────────────────────────────────────────────────────────
# 窗口化 + 自回归 rollout
# ───────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_rollout(model: Emg2ForceModule, emg: np.ndarray, imu: np.ndarray,
                device: torch.device, window_length: int = WINDOW_LENGTH) -> np.ndarray:
    """非重叠窗口 + prev_force 自回归 rollout，返回 (N, 5) 预测力序列（长度 = 输入帧数）。"""
    n = min(len(emg), len(imu))
    inp = np.concatenate([emg[:n], imu[:n]], axis=1)  # (N, 18)

    preds: list[np.ndarray] = []
    prev_force = torch.zeros(1, 5, device=device)     # session 起始静息

    for start in range(0, n, window_length):
        end = min(start + window_length, n)
        win = inp[start:end]                          # (L, 18), L <= window_length
        L = end - start
        if L < window_length:                         # 最后一个不足窗 → 零填充
            win = np.pad(win, ((0, window_length - L), (0, 0)))
        x = torch.from_numpy(win.astype(np.float32)).T.unsqueeze(0).to(device)  # (1, 18, W)

        batch = {"input": x, "target": None, "prev_force": prev_force}
        pred, _, _ = model(batch)                      # pred: (1, 5, W)（wrapper 已插值回输入长度）
        prev_force = pred[:, :, -1].detach()           # 取【末时间帧】作下一窗 prev_force (1,5)

        preds.append(pred[0, :, :L].cpu().numpy().T)   # (L, 5)，截掉填充

    out = np.concatenate(preds, axis=0)                # (n, 5)
    return out.astype(np.float32)


# ───────────────────────────────────────────────────────────────────────
# EMG RMS 包络（用于动作对应关系检查）
# ───────────────────────────────────────────────────────────────────────

def emg_rms_envelope(emg: np.ndarray, win: int = 200) -> np.ndarray:
    """滑动 RMS 包络，返回 (N, 8)，win=采样点（默认 200ms @1000Hz）。"""
    emg2 = emg.astype(np.float64) ** 2
    k = np.ones(win, dtype=np.float64) / win
    # 用累积和实现滑动均值，避免 scipy 依赖
    csum = np.cumsum(np.concatenate([np.zeros((1, emg2.shape[1])), emg2], axis=0), axis=0)
    rms = np.sqrt((csum[win:] - csum[:-win]) / win)
    rms = np.concatenate([rms[:1].repeat(win // 2, axis=0), rms,
                          rms[-1:].repeat(win - win // 2 - 1, axis=0)], axis=0)
    return rms.astype(np.float32)


# ───────────────────────────────────────────────────────────────────────
# 可视化
# ───────────────────────────────────────────────────────────────────────

def plot_force(pred: np.ndarray, timestamps: np.ndarray, out_path: Path, title: str) -> None:
    n_plot = min(len(pred), 200_000)
    t = timestamps[:n_plot]
    f = pred[:n_plot]
    fig, axes = plt.subplots(5, 1, figsize=(22, 13), sharex=True)
    fig.suptitle(title, fontsize=12)
    for c in range(5):
        axes[c].plot(t, f[:, c], linewidth=0.6, color=f"C{c}")
        axes[c].set_ylabel(FINGER_NAMES[c])
        axes[c].grid(True, linestyle="--", alpha=0.3)
        axes[c].set_ylim(
            max(-10, np.percentile(f[:, c], 0.5) - 20),
            np.percentile(f[:, c], 99.5) + 20,
        )
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_emg_vs_force(emg: np.ndarray, pred: np.ndarray, timestamps: np.ndarray,
                      out_path: Path, title: str) -> None:
    """上：8 通道 EMG RMS 包络；下：5 指预测力。用于检查动作对应关系。"""
    rms = emg_rms_envelope(emg)
    t = timestamps[: len(pred)]
    fig, axes = plt.subplots(2, 1, figsize=(22, 10), sharex=True)
    fig.suptitle(title, fontsize=12)
    ax0 = axes[0]
    for c in range(8):
        ax0.plot(t, rms[: len(t), c], linewidth=0.5, alpha=0.75, label=f"EMG{c+1}")
    ax0.set_ylabel("EMG RMS (μV)")
    ax0.legend(loc="upper right", ncol=4, fontsize=7)
    ax0.grid(True, linestyle="--", alpha=0.3)

    ax1 = axes[1]
    for c in range(5):
        ax1.plot(t, pred[: len(t), c], linewidth=0.6, color=f"C{c}", label=FINGER_NAMES[c])
    ax1.set_ylabel("Predicted force")
    ax1.legend(loc="upper right", ncol=5, fontsize=7)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────
# 主流程
# ───────────────────────────────────────────────────────────────────────

def run(hdf5_path: Path, checkpoint_path: Path, output_dir: Path, device: torch.device,
        emg_24col: bool = False, use_prev_force: bool | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("📂 读取已转换 HDF5（零预处理）: %s", hdf5_path.name)
    data = load_converted(hdf5_path, emg_24col=emg_24col)
    emg, imu, timestamps, force = data["emg"], data["imu"], data["timestamps"], data["force"]
    n = min(len(emg), len(imu))
    log.info("   emg=%s imu=%s force=%s 时长=%.1fs", emg.shape, imu.shape, force.shape, timestamps[-1])

    if n < WINDOW_LENGTH:
        log.error("❌ 数据不足一个窗口 (%d < %d)，请采集至少 10 秒", n, WINDOW_LENGTH)
        sys.exit(1)

    log.info("🧠 加载官方预训练 checkpoint（zero-shot，不微调）")
    model = load_checkpoint_module(checkpoint_path, device, use_prev_force=use_prev_force)

    log.info("🚀 开始 rollout 推理（非重叠窗口=%d）", WINDOW_LENGTH)
    pred = run_rollout(model, emg, imu, device)
    log.info("   预测完成: %s", pred.shape)

    # ── 保存 ──
    np.save(output_dir / "force_prediction.npy", pred)
    csv_data = np.column_stack([timestamps[: len(pred)], pred])
    np.savetxt(output_dir / "force_prediction.csv", csv_data, delimiter=",",
               header="timestamp," + ",".join(FINGER_NAMES), comments="",
               fmt=["%.4f"] + ["%.4f"] * 5)

    title = (f"ForceBand zero-shot 五指力预测（未微调）\n输入: {hdf5_path.name} "
             f"({len(pred)} 帧, {timestamps[-1]:.1f}s)")
    plot_force(pred, timestamps, output_dir / "force_prediction.png", title)
    plot_emg_vs_force(emg, pred, timestamps, output_dir / "emg_envelope_vs_force.png", title)
    log.info("💾 已保存 npy / csv / 两张 png")

    # ── 统计 ──
    stats = {}
    log.info("\n%s", "=" * 62)
    log.info("📋 五指力预测统计（zero-shot）")
    log.info("%s", "=" * 62)
    log.info("%-12s %10s %10s %10s %10s", "手指", "均值", "标准差", "最大值", "最小值")
    for c in range(5):
        v = pred[:, c]
        stats[FINGER_NAMES[c]] = dict(mean=float(v.mean()), std=float(v.std()),
                                      max=float(v.max()), min=float(v.min()))
        log.info("%-12s %10.2f %10.2f %10.2f %10.2f", FINGER_NAMES[c], v.mean(), v.std(), v.max(), v.min())
    log.info("%s", "=" * 62)
    overall_std = float(pred.std())
    stats["overall_std"] = overall_std

    # ── FSR 相关性（仅当 force 非全零）──
    force_max = float(np.abs(force).max())
    has_fsr = force_max > 0
    if has_fsr:
        log.info("\n🔗 检测到 FSR 同步数据，计算 Pearson 相关性")
        from scipy import stats as sp_stats
        corr = {}
        for c in range(5):
            if pred[:, c].std() > 1e-6 and force[: len(pred), c].std() > 1e-6:
                r, p = sp_stats.pearsonr(force[: len(pred), c], pred[:, c])
                corr[FINGER_NAMES[c]] = dict(r=float(r), p=float(p))
                log.info("   %-12s r=%+.3f (p=%.2e)", FINGER_NAMES[c], r, p)
            else:
                corr[FINGER_NAMES[c]] = dict(r=None, p=None)
                log.info("   %-12s 无方差，跳过", FINGER_NAMES[c])
        stats["pearson_r"] = corr
    else:
        log.info("\nℹ️  force 数据集全零（无 FSR 同步数据）→ 跳过相关性计算")
        log.info("   （唯一带 FSR 的 sync_test_v3 是旧 IMU 解析，已按要求排除）")
        stats["pearson_r"] = None

    stats["has_fsr"] = has_fsr
    stats["input"] = str(hdf5_path)
    stats["checkpoint"] = str(checkpoint_path)
    stats["n_frames"] = int(len(pred))
    stats["duration_s"] = float(timestamps[-1])
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    log.info("\n✅ 全部完成 → %s", output_dir)


def main():
    parser = argparse.ArgumentParser(description="ForceBand zero-shot 推理（不微调）")
    parser.add_argument("--hdf5", type=str, required=True, help="已转换的 1000Hz HDF5 路径")
    parser.add_argument("--checkpoint", type=str, default=None, help="checkpoint 路径（默认官方预训练）")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录")
    parser.add_argument("--cpu", action="store_true", help="强制 CPU")
    parser.add_argument("--no-prev-force", action="store_true",
                        help="禁用 prev_force 条件（审计：验证 prev_force 机制的影响）")
    parser.add_argument("--emg-24col", action="store_true",
                        help="输入 emg 为官方 24 列布局，取 [:,1:9]（官方 demo 数据）")
    args = parser.parse_args()

    hdf5_path = Path(args.hdf5)
    if not hdf5_path.exists():
        log.error("❌ HDF5 不存在: %s", hdf5_path)
        sys.exit(1)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else DEFAULT_CHECKPOINT
    output_dir = Path(args.output_dir) if args.output_dir else \
        _SCRIPT_DIR / "results" / hdf5_path.stem

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    log.info("🖥️  设备: %s", device)
    use_prev_force = False if args.no_prev_force else None
    run(hdf5_path, checkpoint_path, output_dir, device,
        emg_24col=args.emg_24col, use_prev_force=use_prev_force)


if __name__ == "__main__":
    main()
