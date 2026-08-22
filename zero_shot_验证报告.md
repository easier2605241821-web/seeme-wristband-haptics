# 唯理腕带 → ForceBand Zero-Shot 迁移验证报告

> 目的：验证唯理腕带数据在**不微调**情况下，能否直接用官方预训练 checkpoint 做力估计迁移。
> 结论先行：**不能直接用于力估计**。预测曲线存在 10 秒窗口边界伪影、静息态下食指有巨大非零偏置（mean≈248）、且与 EMG 活动数值呈弱/负相关。由于修正后新数据均无 FSR 同步真值，无法定量计算预测误差与相关性。
> 本结论与官方 README 声明的「shape transfers, scale does not」一致。

---

## 1. 数据口径与新旧判别

| 数据段 | 状态 | acc 三轴模长 (≈9.81 为正确) | gyro 均值 (≈0 为正确) | 是否采用 |
|---|---|---|---|---|
| `action_test_150s` | 新（offset=7 修正） | 9.958 | [-0.004, 0.015, 0.031] | ✅ 采用 |
| `static_test_060s` | 新（offset=7 修正） | 9.722 | ≈0 | ✅ 采用 |
| `imu_verify_001` | 新（offset=7 修正） | 9.722 | ≈0 | ⚠️ 仅 9.98s，不足 1 个窗口，跳过推理 |
| `sync_test_v3` | 旧（offset=5 错位） | 7.011 | gyro_x=0.89 | ❌ 排除 |

- **物理判据**：静止时加速度计三轴合成模长应等于重力 ≈9.81 m/s²，陀螺仪均值应≈0。
- `sync_test_v3` 实测 acc 模长=7.011、gyro_x=0.89，为旧 offset=5 错位解析产物，按「不使用旧 hdf5」要求排除。
- 三段修正后新数据均通过物理验证，为本次推理的唯一输入。

---

## 2. Zero-Shot 推理设置（零预处理 + 不微调）

| 项目 | 设置 |
|---|---|
| Checkpoint | `emg2force_prevforce_dinov2.ckpt`（官方预训练，未做任何微调） |
| 模型结构 | BasicTransformer + DINOv2 ViT-S/14 backbone，`use_prev_force=True` |
| 输入 | `[B, 18, T]`（EMG 8ch + IMU 10ch），T=10000 @ 1000Hz |
| 预处理 | **零预处理**——直接读 02_处理 已转换的 1000Hz HDF5（上游已完成减直流/插值/四元数） |
| 窗口策略 | 非重叠 10s 窗口（stride=10000），末窗零填充 |
| 自回归 | `prev_force` 取上一窗末时间帧，作为下一窗先验（官方 `eval.py` rollout 口径） |
| 输出 | 5 指力 `[B, 5, T]`，保存 npy/csv/png/summary.json |

---

## 3. 预测结果统计

### 3.1 `action_test_150s`（动作采集，149.98s，149984 帧）

| 手指 | mean | std | max | min |
|---|---|---|---|---|
| 拇指 Thumb | 60.65 | 32.28 | 241.93 | -1.12 |
| 食指 Index | 126.34 | 85.74 | 548.43 | -0.73 |
| 中指 Middle | 5.53 | 6.00 | 88.74 | -4.08 |
| 无名 Ring | 0.70 | 1.07 | 9.79 | -1.60 |
| 小指 Pinky | 2.22 | 2.92 | 26.70 | -1.89 |

整体 std = 63.99，`has_fsr=false`，`pearson_r=null`。

### 3.2 `static_test_060s`（静息采集，59.98s，59985 帧）

| 手指 | mean | std | max | min |
|---|---|---|---|---|
| 拇指 Thumb | 78.07 | 20.93 | 142.02 | -0.49 |
| 食指 Index | **248.09** | 67.39 | 521.25 | 0.63 |
| 中指 Middle | 4.76 | 2.24 | 33.47 | -0.12 |
| 无名 Ring | 0.31 | 0.53 | 2.34 | -1.57 |
| 小指 Pinky | 1.88 | 1.89 | 8.71 | -0.38 |

整体 std = 100.47，`has_fsr=false`，`pearson_r=null`。

> ⚠️ **关键异常**：静息状态下食指预测 mean=248.09、max=521.25——完全放松仍输出巨大非零「力」，且伴随 10s 周期振荡（见 §4）。这是模型在分布外（唯理腕带）数据上暴露偏差（exposure bias）的直接证据。

---

## 4. 发现的问题

1. **窗口边界伪影（10s 周期锯齿）**
   - 非重叠 10s 窗口 + `prev_force` 自回归，在分布外数据上放大预测误差。
   - 量化：食指在 10s 整倍数边界跳变 +46~+412；动作数据食指自相关 @lag=10s = +0.631、@lag=20s = +0.578，证实存在强 10s 周期锯齿。

2. **静息非零偏置**
   - 静息段食指 mean=248、拇指 mean=78，远非接近 0 的静息力。

3. **预测与 EMG 活动数值弱/负相关**
   - EMG RMS 总包络：动作 mean=101.3 μV（std=166.6，max=1858.5），静息 mean=35.1 μV（std=0.9）——动作数据 EMG 活动确实显著高于静息，方向正确。
   - 但数值上，动作数据预测力与 EMG 总包络约 **-0.10 ~ -0.32**（弱负相关）。
   - VL 读图（qwen-vl-max）认为 110–140s 动作段预测力与 EMG 尖峰视觉同步，但数值相关不支持。

---

## 5. FSR 相关性：无法计算（原因）

- 唯一带 FSR 真值的 `sync_test_v3` 是**旧 IMU 解析**（acc=7.011、gyro_x=0.89），已按「不使用旧 hdf5」排除。
- 修正后新数据（`action_test_150s` / `static_test_060s` / `imu_verify_001`）均为 `--no-force` 采集，`force` 通道全零。
- 因此 `has_fsr=false`、`pearson_r=null`，**当前无法定量计算预测力与 FSR 的相关性/误差**。

> 后续要真正定量验证迁移效果，必须用修正后的采集 pipeline **带 FSR 同步重采**，再计算预测力 vs FSR 的 Pearson r / MAE / R²。

---

## 6. 与官方 README 结论对照

官方 README 明确指出：

> "The checkpoint transfers in *shape* but not absolute *scale* to a new setup."

官方 zero-shot 在自有 demo 上的基线：MAE=46.0、R²=−4.94、Pearson r=0.59；**校准后**才可用（MAE=9.5、R²=+0.58、r=0.78）。

本实验现象与官方结论完全一致：
- **形状/趋势**部分可迁移（动作段 EMG 活动与预测力趋势大致同步）；
- **绝对尺度**不可迁移（静息食指偏置 248、窗口锯齿、弱/负相关）。

即：**跨设备、跨传感器布局的 zero-shot 迁移，形状可参考，但绝对力值不可信**，必须经校准（per-subject scaling/offset）或微调才能用于力估计。

---

## 7. 结论与下一步

**结论**：唯理腕带在无微调情况下**不能**直接迁移 ForceBand 官方 checkpoint 做力估计——存在窗口边界伪影、静息非零偏置、与 EMG 数值弱/负相关三大问题，且官方已声明零样本跨设备尺度不可迁移。这与本实验观察一致。

**下一步（不在本次范围）**：
1. 用修正后 pipeline 带 FSR 同步重采一段数据，定量计算预测力 vs FSR 的 Pearson r / MAE / R²。
2. 若仅需「形状/趋势」，可做 per-session 线性校准（scale + offset）后再评估。
3. 若需绝对力值，回到微调路线（freeze DINO，train conv+transformer+head，FSR ADC 归一化 label）。

---

## 附：产物清单

| 路径 | 说明 |
|---|---|
| `03_推理/zero_shot_infer.py` | zero-shot 推理脚本（零预处理 + rollout） |
| `03_推理/_read_plots_qwen.py` | 用 qwen-vl-max 读结果图辅助分析 |
| `03_推理/results/action_test_150s/` | `force_prediction.npy/.csv/.png`、`emg_envelope_vs_force.png`、`summary.json` |
| `03_推理/results/static_test_060s/` | 同上 |
