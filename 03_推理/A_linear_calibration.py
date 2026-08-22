#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
A 阶段：线性标定证伪实验
========================
问题：唯理腕带 zero-shot 迁移失败（driven r≈0.087），到底是「输出尺度/标定」问题，
      还是「EMG 域偏移 / 手指映射」问题？

方法：对每个手指拟合 FSR = W * prediction + b（最小二乘线性回归），
      在训练段拟合、在留出段（时间顺序）检验，比较标定前后的 Pearson r / RMSE / MAE / R²。

判定：
  - 若 Pearson r 基本不变（线性变换不改变 r，理论上严格不变）→ 问题不是 scale/calibration，
    而是 EMG 域偏移 / 形状 / 映射。
  - 若 r 明显提升 → 主要问题是输出尺度。

约束：不修改模型、不做 fine-tune，只做线性后处理。

数据：
  - prediction_force.csv : timestamp + 5 指预测力（thumb..pinky，模型输出单位）
  - FSR_ADC.csv          : timestamp + a0..a7 原始 FSR ADC
  - FSR 通道映射（convert_to_forceband.py 约定）：
        thumb=a4, index=a3, middle=a2, ring=a1, pinky=a0  （丢弃 a5,a6,a7）
"""
import csv
import json
import os
import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results", "pilot_001")
OUT = os.path.join(BASE, "results", "A_linear_calibration")
os.makedirs(OUT, exist_ok=True)

PRED_CSV = os.path.join(RES, "prediction_force.csv")
FSR_CSV = os.path.join(RES, "FSR_ADC.csv")

FINGER_NAMES = ["拇指 Thumb", "食指 Index", "中指 Middle", "无名 Ring", "小指 Pinky"]
FINGER_CN = ["拇指", "食指", "中指", "无名指", "小指"]
# prediction 列顺序 = thumb..pinky（见 zero_shot_infer 输出），
# FSR a 通道列序：a4,a3,a2,a1,a0 -> thumb..pinky
FSR_CH_FOR_FINGER = [4, 3, 2, 1, 0]   # 对应 thumb,index,middle,ring,pinky 的 a 通道号
DRIVEN = [0, 1, 2]                     # 拇/食/中 三个主驱动手指


def load_csv(path):
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        rows = [[float(x) for x in row] for row in r]
    return header, np.asarray(rows, dtype=np.float64)


def pearson(a, b):
    return float(stats.pearsonr(a, b)[0])


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def r2(y, yhat):
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot < 1e-12:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def zrmse(a, b):
    """两侧各自 z-score 后的 RMSE，完全不相关基线 = sqrt(2)≈1.414。"""
    za = (a - a.mean()) / (a.std() + 1e-12)
    zb = (b - b.mean()) / (b.std() + 1e-12)
    return float(np.sqrt(np.mean((za - zb) ** 2)))


def main():
    ph, P = load_csv(PRED_CSV)
    fh, F = load_csv(FSR_CSV)
    n = len(P)
    assert len(P) == len(F), "两 CSV 行数不一致"
    assert np.allclose(P[:, 0], F[:, 0]), "timestamp 未对齐"

    # 预测力 (N,5)，FSR 真值 (N,5) 按映射取 a 通道
    pred = P[:, 1:6]                        # thumb..pinky
    fsr = F[:, 1 + np.array(FSR_CH_FOR_FINGER)]  # a4,a3,a2,a1,a0 -> thumb..pinky

    print("=" * 78)
    print("A 阶段：线性标定证伪实验  ——  FSR = W * prediction + b")
    print("=" * 78)
    print(f"帧数 N={n}  时长={n/1000:.1f}s  (1000 Hz)")
    print(f"FSR 通道映射: thumb=a4, index=a3, middle=a2, ring=a1, pinky=a0")
    print()

    # ------------------------------------------------------------------
    # 主实验：时间顺序 80/20 留出（train=前80%时间，test=后20%时间）
    # ------------------------------------------------------------------
    SPLIT = 0.80
    cut = int(n * SPLIT)
    tr = slice(0, cut)
    te = slice(cut, n)
    print(f"时间顺序留出：train=前 {cut/1000:.1f}s ({SPLIT:.0%})，test=后 {(n-cut)/1000:.1f}s ({1-SPLIT:.0%})")
    print()

    results = {"n_frames": n, "split_ratio": SPLIT, "split_frame": cut,
               "finger_names": FINGER_NAMES, "fingers": {}}

    header = (f"{'手指':<8}{'阶段':<6}"
              f"{'W':>10}{'b':>10} | "
              f"{'Pearson r':>11}{'zRMSE':>8}{'RMSE':>10}{'MAE':>10}{'R²':>10}")
    print(header)
    print("-" * len(header))

    for i in range(5):
        y_tr, x_tr = fsr[tr, i], pred[tr, i]
        y_te, x_te = fsr[te, i], pred[te, i]

        # 最小二乘线性拟合（仅在训练段）
        W, b = np.polyfit(x_tr, y_tr, 1)

        # 标定后预测
        cal_tr = W * x_tr + b
        cal_te = W * x_te + b

        row = {
            "W": float(W), "b": float(b),
            "train": {}, "test": {},
        }
        for name, y, x, cal in [("train", y_tr, x_tr, cal_tr), ("test", y_te, x_te, cal_te)]:
            row[name] = {
                "before": {
                    "r": pearson(y, x), "zrmse": zrmse(y, x),
                    "rmse": rmse(y, x), "mae": mae(y, x), "r2": r2(y, x),
                },
                "after": {
                    "r": pearson(y, cal), "zrmse": zrmse(y, cal),
                    "rmse": rmse(y, cal), "mae": mae(y, cal), "r2": r2(y, cal),
                },
            }
        results["fingers"][FINGER_NAMES[i]] = row

        for name, seg in [("train", row["train"]), ("test", row["test"])]:
            bf, af = seg["before"], seg["after"]
            tag = f"{FINGER_CN[i]}-{name}"
            print(f"{tag:<12}"
                  f"{W:>10.3f}{b:>10.1f} | "
                  f"{bf['r']:>+11.3f}{bf['zrmse']:>8.3f}{bf['rmse']:>10.1f}{bf['mae']:>10.1f}{bf['r2']:>+10.3f}  (before)")
            print(f"{'':<12}{'':>10}{'':>10} | "
                  f"{af['r']:>+11.3f}{af['zrmse']:>8.3f}{af['rmse']:>10.1f}{af['mae']:>10.1f}{af['r2']:>+10.3f}  (after)")

    # ------------------------------------------------------------------
    # 汇总：driven-finger（拇/食/中）均值
    # ------------------------------------------------------------------
    print()
    print("=" * 78)
    print("汇总（driven-finger = 拇/食/中 均值）")
    print("=" * 78)

    def driven_mean(key_stage, key_bf_af, metric):
        vals = [results["fingers"][FINGER_NAMES[i]][key_stage][key_bf_af][metric] for i in DRIVEN]
        return float(np.mean(vals))

    for stage in ["train", "test"]:
        r_b = driven_mean(stage, "before", "r")
        r_a = driven_mean(stage, "after", "r")
        z_b = driven_mean(stage, "before", "zrmse")
        z_a = driven_mean(stage, "after", "zrmse")
        rmse_b = driven_mean(stage, "before", "rmse")
        rmse_a = driven_mean(stage, "after", "rmse")
        mae_b = driven_mean(stage, "before", "mae")
        mae_a = driven_mean(stage, "after", "mae")
        r2_b = driven_mean(stage, "before", "r2")
        r2_a = driven_mean(stage, "after", "r2")
        print(f"[{stage:>5}] driven均值  "
              f"r: {r_b:+.4f} → {r_a:+.4f}   "
              f"zRMSE: {z_b:.4f} → {z_a:.4f}   "
              f"RMSE: {rmse_b:8.1f} → {rmse_a:8.1f}   "
              f"MAE: {mae_b:8.1f} → {mae_a:8.1f}   "
              f"R²: {r2_b:+.4f} → {r2_a:+.4f}")
        results.setdefault("driven_mean", {})[stage] = {
            "r": {"before": r_b, "after": r_a},
            "zrmse": {"before": z_b, "after": z_a},
            "rmse": {"before": rmse_b, "after": rmse_a},
            "mae": {"before": mae_b, "after": mae_a},
            "r2": {"before": r2_b, "after": r2_a},
        }

    # ------------------------------------------------------------------
    # 判定
    # ------------------------------------------------------------------
    print()
    print("=" * 78)
    print("判定")
    print("=" * 78)
    r_before = driven_mean("test", "before", "r")
    r_after = driven_mean("test", "after", "r")
    delta_r = abs(r_after - r_before)
    print(f"test 段 driven-finger 均值 r：标定前 {r_before:+.4f} → 标定后 {r_after:+.4f}（Δr={delta_r:.4f}）")
    if delta_r < 1e-4:
        verdict = ("r 完全不变（线性变换不改变 Pearson r，属数学必然）。"
                   "→ 结论：问题【不是】scale/calibration，而是 EMG 域偏移 / 手指映射 / 形状不匹配。")
    elif delta_r < 0.05:
        verdict = "r 变化极小（<0.05），尺度/标定贡献可忽略。→ 主因仍是 EMG 域偏移，非尺度问题。"
    else:
        verdict = "r 明显提升 → 主要问题可能是输出尺度。"
    print()
    print("★ 判定结论：", verdict)
    print()
    print(f"  佐证：标定后 R²（test）driven 均值 = {driven_mean('test','after','r2'):+.4f}，"
          f"即线性标定仅解释 {driven_mean('test','after','r2')*100:.1f}% 的方差；")
    print(f"        标定后 zRMSE（test）driven 均值 = {driven_mean('test','after','zrmse'):.4f}，"
          f"仍逼近不相关基线 √2≈1.414。")

    results["verdict"] = {
        "r_before": r_before, "r_after": r_after, "delta_r": delta_r,
        "r2_after_driven_test": driven_mean("test", "after", "r2"),
        "zrmse_after_driven_test": driven_mean("test", "after", "zrmse"),
        "conclusion": verdict,
    }

    with open(os.path.join(OUT, "A_linear_calibration_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print()
    print(f"结果已写入: {os.path.join(OUT, 'A_linear_calibration_results.json')}")

    # ------------------------------------------------------------------
    # 图：driven 三指 标定前后叠加（test 段前 8s 放大）
    # ------------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
        t = P[:, 0]
        te_t = t[cut:cut + 8000]
        for k, i in enumerate(DRIVEN):
            ax = axes[k]
            W, b = np.polyfit(pred[tr, i], fsr[tr, i], 1)
            cal = W * pred[:, i] + b
            ax.plot(te_t, fsr[cut:cut + 8000, i], color="#c0392b", lw=1.0, alpha=0.9, label="FSR 真值(ADC)")
            ax.plot(te_t, cal[cut:cut + 8000], color="#2471a3", lw=1.0, alpha=0.9, label="标定后 W·pred+b")
            ax.set_ylabel(FINGER_CN[i], fontsize=11)
            ax.legend(loc="upper right", fontsize=8, ncol=2)
            ax.grid(alpha=0.3)
            r_v = pearson(fsr[te, i], cal[te])
            ax.set_title(f"{FINGER_NAMES[i]}  （test 段，标定后 Pearson r = {r_v:+.3f}）", fontsize=10)
        axes[-1].set_xlabel("时间 (s)")
        fig.suptitle("A 阶段标定证伪：线性标定只对齐尺度，不改变形状相关性（test 段放大 8s）", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(os.path.join(OUT, "A_calibration_before_after_overlay.png"), dpi=110)
        plt.close(fig)
        print(f"图已写入: {os.path.join(OUT, 'A_calibration_before_after_overlay.png')}")
    except Exception as e:
        print(f"[warn] 绘图失败（不影响结论）: {e}")


if __name__ == "__main__":
    main()
