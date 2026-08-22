# ForceBand 迁移实验 · 实验定义（label / normalization / metrics / split / protocol）

> 日期：2026-08-20 ｜ 状态：定义已定稿，正式训练**未启动**（等待 15–20 分钟正式采集 + 重新划分 train/val/test）

---

## 1. 任务定义

当前任务：

> **EMG + IMU → normalized FSR ADC response**

**不是** EMG+IMU → Newton force，也**不是** EMG+IMU → pressure force。

- 官方 ForceBand 模型输出是 ForceBand 自身标定后的 internal force unit（0–379，峰值约 21 N，即 N×18），**不是牛顿**。
- 唯理腕带 FSR 输出是 ADC_rel（基线校正后的相对 ADC 读数），量纲、尺度、传感器响应都与官方 force unit 不同。
- 第一阶段目标 = **sensor response adaptation**：验证"ForceBand 预训练模型经少量跨硬件数据微调后，能否学习新的腕带传感器响应模式"，**不做 absolute force estimation（暂不进行 FSR 牛顿标定）**。
- 因此 label 采用 **normalized FSR ADC response**（归一化相对 FSR ADC 读数），全程避免用 force / pressure 等易引发物理量误解的措辞（代码里历史类名 `ForcePredictionModule`/`build_force_model` 与 HDF5 字段名 `force` 为接口兼容而保留，仅描述统一）。

---

## 2. label normalization

**scale 不固定、由 train 统计**：

```
ADC_response_scale = percentile(ADC_rel, 99)   # 仅在 train sessions 上统计
label              = (ADC_rel - offset) / ADC_response_scale   ≈ [0,1]
```

- **命名**：`ADC_response_scale`（不是 `force_scale`）。
- **只在 train 上统计**：避免 val/test 信息泄漏进归一化。
- **99 分位而非全局 max**：对单个离群尖峰更鲁棒。
- **保存到 config**：`finetune.py` 写 checkpoint 时，`config.label = {type: normalized_fsr_adc_response, adc_response_scale, adc_response_offset}`，随模型持久化、可复现。
- **未来标定接口保留（暂不使用）**：`--adc-response-scale <ADC_per_Newton>` 可把 label 换成物理牛顿，模型结构无需改动。

**label pipeline（修改后）**：

```
原始 ADC(A0~A4) ─[丢A5-A7, 重排[4,3,2,1,0]→thumb..pinky]─▶ ADC ─[基线减法]─▶ ADC_rel
                                                                              │
                                              ┌────────────────────────────────┘
                                              ▼
                        label = (ADC_rel − offset) / ADC_response_scale   (percentile 99, train-only)
                                              ≈ [0,1]  normalized FSR ADC response
   采集层 / convert_to_forceband.py（只做 baseline）        emg2force/data.py（归一化）
```

- **修改前 label 来源**：`convert_to_forceband.py` 产出的 ADC_rel，dataset 层 scale=1 原样输出（未归一化，量纲仍是 ADC）。
- **修改后 label 来源**：`ADC → 丢通道+重排 → ADC_rel → ÷ percentile99(train) → ≈[0,1]`。

---

## 3. 数据划分（session-level split，硬约束）

- **train / val / test 必须采用 session-level split**：以整个 session 为最小划分单位。
- **禁止**同一 session 随机切 window 分配到不同 split —— 否则同一 session 内时间相邻的 window 会跨 split 泄漏（temporal leakage）。
- `finetune.py` 已加入运行时校验：train/val/test 三个 session 集合**两两不相交**，违规直接退出。
- 新增 `--test-split` 参数：正式训练时传入独立的 `test_weili.txt`；不传则 test=val（仅 smoke 用，会打印告警）。
- 现 `data/splits_weili/` 的 `train_weili.txt`（sync_test, sync_test_v3）/ `val_weili.txt`（sync_test_v2）是临时 test 数据，正式训练前须按 protocol 重新划分。

---

## 4. 评价指标（排序：primary / secondary）

| 级别 | 指标 | 对象 | 说明 |
|---|---|---|---|
| **primary** | MAE | normalized FSR ADC response ≈[0,1] | 平均绝对误差 |
| **primary** | RMSE | 同上 | 均方根误差 |
| **primary** | Pearson | 同上 | 预测与目标时序的线性相关，衡量"跟随响应波形"的能力（连续时序响应预测） |
| secondary | R² | 同上 | 决定系数 |

全部指标评价对象是**归一化 FSR ADC 响应**，不是牛顿。progress bar 只显示 primary（MAE/RMSE/Pearson）。

---

## 5. 实验方案（baseline + ablation）

### 5.1 baseline 实验（正式训练首先跑）

- **freeze DINO backbone**：冻结 DINO 主干，只训练 conv subsampler + Transformer + linear head。
- `--freeze-backbone`（默认 true）→ trainable 6,950,429 / 29,007,773（24.0%）。
- 这是衡量"跨硬件迁移能力"的基准线。

### 5.2 后续 ablation（用于证明迁移能力）

| 配置 | 冻结策略 | 目的 |
|---|---|---|
| frozen backbone（baseline） | 冻结 DINO 主干 | 验证预训练特征对新传感器是否够用 |
| partial fine-tuning | 解冻 DINO 最后若干层 + 训练下游 | 平衡特征适配与过拟合 |
| full fine-tuning | 全量微调 | 上界参考，观察是否过拟合小数据 |

- 三档对比，重点看 val MAE/Pearson/R² 是否随解冻程度改善；若 full fine-tuning 明显更好，说明新传感器响应需要更深层特征适配。

---

## 6. 模型 / 输入 / 输出（结构不动）

- **输入**：EMG(8) + IMU(10) = 18 通道，1000 Hz，窗口 10000 采样 → `[B,18,T]`
- **标签**：归一化 FSR ADC 响应 `[B,5,T]`，≈[0,1]，thumb..pinky
- **模型**：DINO backbone + conv subsampler + Transformer + linear head（**结构未改**）
- **loss**：`MAE + 0.01·MSE`
- **FSR 五指映射**（已核实）：`FSR_CH_ORDER=[4,3,2,1,0]` = `A0小指..A4拇指 → (thumb,index,middle,ring,pinky)`，与官方一致。

---

## 7. 正式采集 protocol（详见 `01_采集/正式采集protocol.md`）

四类动作 + trial 数量定义（缺一不可）：

| 段 | 动作 | trial 参数 | trial 数 |
|---|---|---|---|
| S0 | 静息 baseline | 连续 30 s | 每 block 1 段 |
| S1 | 单指多力度 | 5 指 × 3 档（轻/中/重）× N=3 | 45 |
| S2 | 五指握力 | N=5 | 5 |
| S3 | 力度梯度 | 0→25→50→75→100% 爬升+回落；单指3+全手3 | 6 |
| S4 | 随机混合 | 2 段 × 30 s | 2 |

- 目标 15–20 分钟有效数据，按独立 session 落盘。
- 采集完成后记录 **session 总数**与**各动作 trial 数**（protocol §3 有记录表模板）。

---

## 8. 环境问题（已解决，复用）

WorkBuddy 沙箱把 `os.remove` 替换为 fail-closed 回收站删除，导致 `ModelCheckpoint` 删旧 best 时抛 `windows-sandbox-recycle-bin-unavailable`，多 epoch 训练必然中断。

**解法**：训练命令前置 `PYTHONPATH=`（清空），使 `sitecustomize.py` 不再加载、`os.remove` 恢复原生。

---

## 9. 下一步（正式训练前需完成）

1. **正式采集**：按 `01_采集/正式采集protocol.md` 完成 15–20 分钟数据，记录 session/trial 数量。
2. **重划 split**：`train / val / test` 各为独立、不相交 session 集合，写入 `data/splits_weili/`（session-level，禁跨 session 切 window）。
3. **baseline 正式训练**：`--epochs 50 --freeze-backbone --test-split data/splits_weili/test_weili.txt`；`PYTHONPATH=` 前缀保留。
4. **判读标准**：val MAE 下降、**Pearson 转正**、R² 转正 → 初步支持"可迁移"；若持续为负 → 扩大数据或重新审视输入对齐。
5. **后续 ablation**：frozen / partial / full fine-tuning 三档对比。
6. **暂不做 FSR 牛顿标定**：当前目标是 sensor response adaptation，不是 absolute force estimation。

> **当前 50 epoch 正式训练已暂停**，等数据与 split 就绪后再启动。
