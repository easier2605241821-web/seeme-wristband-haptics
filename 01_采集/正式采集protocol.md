# 正式采集 Protocol（唯理腕带 → ForceBand 迁移）

> 目的：为第一阶段"跨硬件微调验证"提供**足量、多样**的正式数据，替代之前只含静态按压/静息占多的临时 test 数据。
> 状态：正式训练前必读。采集完成后据此重新划分 train / val / test（session-level，独立 session）。
> 目标：验证 ForceBand 预训练模型能否学习新的腕带传感器响应模式（sensor response adaptation），**不是**绝对力估计（不做 FSR 牛顿标定）。

---

## 0. 前置条件

- 穿戴 SOP 已完成：8ch EMG 电极贴牢、IMU 固定、5 个 FSR（A0=小指…A4=拇指）与五指对应无误。
- `01_采集/collect_sync.py` 可正常零处理落盘（产出 `{name}_raw.hdf5` + `{name}_force.csv`）。
- 开始前做一次**静息检查**：手放松平放，确认 FSR 各通道读数稳定、无漂移。

---

## 1. 核心原则（避免"只有静态按压"）

正式数据必须覆盖四类动作，且**每次按压都有"按 → 保持 → 释放"的完整节奏**，而不是快速点击或长时间不动：

1. **静息 baseline（30 s）** —— 供 `ADC_rel = ADC − 静息均值` 的减法基准。
2. **单指多力度（5 指 × 3 档 × N trials）** —— 每根手指单独、多档力度，建立"单指响应"样本。
3. **五指握力（N trials）** —— 五指协同抓握，建立"协同响应"样本。
4. **力度梯度（0-25-50-75-100%）** —— 力度分档缓慢爬升/回落，建立"连续时序响应"样本（这是 Pearson 相关性的关键评价对象）。

---

## 2. 动作设计（含 trial 数量定义）

> 一个 block 约 8 分钟。建议重复 **2–3 个 block**（block 间休息 30–60 s），总时长 15–20 分钟。

### 2.1 汇总表

| 段 | 动作 | trial 参数 | trial 数 | 单段时长 |
|---|---|---|---|---|
| **S0** | 静息 baseline | 连续静息 30 s | 每 block 1 段 | 30 s |
| **S1** | 单指多力度 | 5 指 × 3 档（轻/中/重）× N=3 | **45** | ~4 min |
| **S2** | 五指握力 | 全手握力，N=5 | **5** | ~1 min |
| **S3** | 力度梯度 | 0→25→50→75→100% 爬升 + 回落；单指 3 组 + 全手 3 组 | **6** | ~1.5 min |
| **S4** | 随机混合按压 | 自由节奏，2 段 | 2 段 | ~1 min |

### 2.2 各动作详细定义

**S0 · 静息 baseline（30 s）**
- 手腕放松平放、手指自然悬空，**连续 ≥30 s 不动**。
- 供 baseline 减法：把 `convert_to_forceband.py` 的 `baseline_sec` 从默认 2 s 调至 5 s（或用本 30 s 段前 5 s）。

**S1 · 单指多力度（5 指 × 3 档 × N=3 trials）**
- 依次：thumb → index → middle → ring → pinky。
- 每指做 3 档：**轻 ≈25%、中 ≈50%、重 ≈75%** 主观最大力。
- 每档重复 **N=3** 个 trial，节奏"按 3 s → 保持 1 s → 放 2 s"。
- 合计：5 指 × 3 档 × 3 trial = **45 trials**。
- 避免持续超最大力导致疲劳/串扰。

**S2 · 五指握力（N=5 trials）**
- 全手握拳/抓握，力度从中到大递增再回落。
- 节奏"握 3 s → 松 3 s"，重复 **N=5** 个 trial。

**S3 · 力度梯度（0-25-50-75-100%）**
- 力度按 **0% → 25% → 50% → 75% → 100%** 五档逐档爬升（每档保持 2–3 s），再逐档回落。
- 目的：产生**平滑斜坡**而非阶跃，是 Pearson 时序相关性的关键评价对象。
- 任选食指做**单指 3 组** + **全手 3 组**，交替进行。

**S4 · 随机混合按压**
- 不同手指交替、不同力度/节奏，自由节奏 30 s × 2 段，贴近真实使用。

---

## 3. session 与 trial 记录（采集后必填）

### 3.1 分 session 落盘

- 建议按"受试者/动作类型/序号"命名，例如：
  - `p1_s0_baseline`、`p1_s1_single`、`p1_s2_grip`、`p1_s3_ramp`、`p1_s4_mixed`
  - 或按 block 命名：`p1_block1`、`p1_block2`……
- 后续 `train/val/test` 按**独立 session** 划分（session-level split），同一 session 数据**不得**同时出现在 train 和 val/test。

### 3.2 记录表模板

| 字段 | 值 |
|---|---|
| 受试者 / 日期 | |
| session 总数 | |
| S0 静息段数（各 30 s） | |
| S1 单指 trials（5 指×3 档×N） | （目标 45） |
| S2 握力 trials | （目标 5/block） |
| S3 梯度组数（单指+全手） | （目标 6/block） |
| S4 混合段数 | |
| 有效总时长 | ≥ 15 min |
| 备注（疲劳/电极脱落/异常） | |

- 采集时口头报动作名 + 记录到 `collect_sync.py` 的说明字段，或在旁记笔记（"第 12 s 起 thumb 重压"），方便之后按段检查。

---

## 4. 数据质量标准（验收）

| 检查项 | 合格标准 |
|---|---|
| 静息段 | 各 FSR 通道读数稳定、漂移小 |
| 单指段 | 目标指明显抬升、相邻指串扰小 |
| 握力段 | 5 通道协同抬升，峰值高于单指段 |
| 梯度段 | 读数呈平滑斜坡，而非阶跃/平台 |
| 总时长 | ≥ 15 分钟有效按压（不含过长静息） |

达不到标准的 session 宁可补采，也不要混入训练集——当前 label 是"归一化 FSR ADC 响应"，信号多样性直接决定第一阶段迁移验证是否可信。

---

## 5. 采集完成后的下一步

1. 用 `02_处理/convert_to_forceband.py` 批量转成 ForceBand 标准 HDF5（`ADC → ADC_rel`）。
2. 重新划分 `data/splits_weili/`：`train_weili.txt / val_weili.txt / test_weili.txt` 各为**独立、不相交 session 集合**（session-level split，禁止同一 session 跨 split 切 window，避免 temporal leakage）。
3. 正式训练（baseline 实验）：`--epochs 50 --freeze-backbone`（冻结 DINO backbone，训练 conv+transformer+head）；`--test-split data/splits_weili/test_weili.txt`；归一化自动按 `percentile(ADC_rel, 99)`（train-only）；命令前置 `PYTHONPATH=`。
4. 后续 ablation：frozen / partial / full fine-tuning 三档对比，用于证明迁移能力。
5. **暂不做 FSR 牛顿标定**：当前目标是 sensor response adaptation，不是 absolute force estimation。
