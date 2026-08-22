# B 阶段：唯理腕带 adapter 微调 · 数据采集与实验方案

> 日期：2026-08-22 ｜ 状态：方案定稿，**未训练模型**，等采集后执行
> 协议修订（08-22）：S1 五指独立自然力度从「每指 2 轮」改为「每指 3 次」（提高输入空间覆盖，见 §3.3）；S2 全手握力保持 4 次。**已采集的 b_stage_s01（旧 2 轮协议）作废，需按新协议重采。**
> 前置结论：P0（zero-shot r≈0.087 不可迁移）→ 官方样本验证（pipeline 无 bug）→ A 阶段线性标定证伪（r 不提升、R²≈0 → 非 scale 问题，是 EMG 域偏移）
> 本阶段目标：**用最少采集成本，验证「唯理腕带经轻量适配后能否恢复力估计能力」**。只做验证，不追求绝对力标定。

---

## 0. 结论速览（TL;DR）

| 决策点 | 结论 |
|---|---|
| **训练目标** | 冻结 DINO backbone（结构已冻结）+ **训练 `conv_blocks`（输入特征映射层）+ `head`（输出层）** 作为轻量 adapter；ablation 再解冻 Transformer encoder |
| **可训练参数量** | adapter ≈ **1.7M（5.8%）**；解冻 encoder 后 ≈ 6.95M（24%） |
| **最小数据集** | **4 个独立 session × ~3 分钟 = ~12 分钟**（有效 ~8.5 分钟），2 train / 1 val / 1 test |
| **动作构成** | 静息 + **五指独立自然力度变化（必须）** + 全手握力（必须）+ 静息结尾 |
| **数据划分** | session-level 硬隔离，禁跨 session 切 window |
| **baseline** | A zero-shot 原模型 / B linear calibration / C adapter 微调，三档同口径对比 |
| **成功判据** | test 驱动指 Pearson r 从 0.087 提升至 **>0.3**，R² 转正 |

---

## 1. 背景与目标

已证实的三个事实：

1. **pipeline 无 bug**：官方 demo_36 zero-shot r=+0.582 ≈ 官方 README 0.59。
2. **唯理腕带 zero-shot r≈0.087**：驱动指（拇/食/中）几乎不相关。
3. **线性标定证伪**：`FSR=W·pred+b` 后 Pearson r 严格不变（Δr=0），R²≈0，斜率 W 逐指乱跳（+0.013 → −316 → +1708）→ 问题**不是输出尺度**，而是 **EMG 电极位置 / crosstalk 结构差异（域偏移）**。

因此 B 阶段的科学假设是：

> **ForceBand 预训练模型的 DINO 特征对 EMG 是通用的，但「唯理腕带的 8 通道 EMG 空间模式 → 力」的映射关系变了（电极位置不同 → 通道空间分布不同 → crosstalk 结构不同）。轻量 adapter 若能把唯理腕带的输入重新映射进 ForceBand 的特征空间，即可恢复力估计能力。**

---

## 2. 训练目标决策（核心）

### 2.1 模型结构回顾（来自 `emg2force/model.py` + `encoder.py`）

```
input [B,18,T] = EMG(8ch) + IMU(10ch)
  │
  ├─ SpectroDINOEncoder(EMG8):
  │     STFT spectrogram → proj8to3(8→3, 1×1conv) → DINOv2 ViT-S backbone → [B,384,T]
  │     ★ _upsample_to_emg_rate 被 @torch.no_grad() 包裹 → backbone + proj8to3 梯度被切断
  │
  ├─ concat [384 + 18] = 402 通道
  │
  ├─ conv_blocks:  Conv1dBlock(402→512,k5,s2) + Conv1dBlock(512→256,k5,s2)   ← 输入特征映射层
  │
  ├─ encoder:      TransformerEncoder(4层, d=256, 8头)                        ← 时序建模
  │
  ├─ head:         Linear(256→5)                                              ← 输出映射层
  │
  └─ interpolate → [B,5,2000] → [B,5,T]
```

**关键事实（`encoder.py:137-145`）**：`_upsample_to_emg_rate` 被 `@torch.no_grad()` 包裹，注释明确说「no gradient flows back into the backbone during training, i.e. the backbone weights are effectively frozen regardless of `freeze_backbone`」。

→ **DINO backbone 和 proj8to3 在本模型里是「结构性冻结」，不是选项。** 真正可训练的只有 `conv_blocks` + `encoder` + `head` + `prev_force_proj`。

### 2.2 三个选项分析

| 选项 | 可训练参数 | 参数量 | 分析 |
|---|---|---|---|
| **A. 只训 output head** | `head` (256→5) | ~1.3K | 太薄。head 只是线性输出映射，无法吸收「输入空间模式差异」——而域偏移恰恰在输入侧（电极位置/crosstalk）。**否决**。 |
| **B. 训 input adapter（conv_blocks）+ head** | `conv_blocks`(1.69M) + `head` | **~1.7M（5.8%）** | 域偏移的落点是「EMG 空间模式」，`conv_blocks` 是紧跟 DINO 特征 + raw 输入之后的第一层映射，最能吸收这个偏移；head 负责输出到归一化 FSR。数据量小，冻结 encoder 降过拟合风险。**推荐**。 |
| **C. 全模型微调** | conv+encoder+head | ~6.95M（24%） | 由于 backbone 结构冻结，所谓「全模型」实际 ≈ conv+encoder+head。解冻 encoder 可能更充分适配时序/上下文，但数据量小易过拟合。**作为 ablation**。 |

### 2.3 推荐决策

**主方案（B）**：冻结 backbone + 冻结 Transformer encoder，训练 **`conv_blocks`（input adapter）+ `head`（output head）**，约 1.7M 参数（5.8%）。

理由：
1. **域偏移在输入侧**，`conv_blocks` 是吸收「电极位置/crosstalk 差异」的正确落点；它同时接收 DINO 特征(384) 和 raw 18 通道，第一层 `Conv1d(402→512)` 已隐含「18 通道 raw 的空间重混合」（等价于通道重映射）。
2. **数据量最小**（~8.5 分钟有效），冻结 encoder 最小化过拟合。
3. **head 必须一起训**：label 是「归一化 FSR ADC 响应」，输出尺度/分布与官方 force unit 不同，head 需要重学输出映射。

**ablation（C）**：解冻 `encoder`（即现有 `--freeze-backbone` 的 24% 方案），观察 val Pearson 是否进一步改善。

**不做**：纯 output head（A，太薄）；也不会真正训到 backbone（结构性冻结，除非额外改造 `no_grad`）。

> 实施提示：现有 `04_微调/scripts/finetune.py` 只有 `--freeze-backbone`（freeze DINO，train conv+encoder+head=24%）。主方案 B 需要**新增一个 `--freeze-encoder` 选项**（在 `build_force_model` 后手动把 `model.network.encoder.parameters()` 的 `requires_grad` 置 False）。这是唯一的代码改动，其余全复用。

---

## 3. 最小可行数据集

### 3.1 总量

| 项 | 值 |
|---|---|
| session 数 | **4 个**（时间上分开采集） |
| 每 session 时长 | ~3 分钟（含换动作余量） |
| 有效数据总量 | ~12 分钟（4 × 180s ≈ 720,000 帧 @1000Hz） |
| 划分 | 2 train / 1 val / 1 test |

**为什么 4 个 session**：session-level 划分要求 train/val/test 三者各为独立 session（见 §5）。少于 4 个就无法同时拥有独立的 val 和 test。

### 3.2 动作构成（逐项回答）

> **采集目标重申**：本阶段不是训练「人体精准力度控制模型」，而是让 adapter 学习「唯理腕带 EMG/IMU → ForceBand force prediction → FSR ground truth」的跨设备映射。因此采集目标是**覆盖 EMG/IMU 输入空间 + FSR force label 分布**，**不要求、也不定义人体无法稳定复现的固定百分比力度等级**（0/25/50/75/100% 一律不做）。

| 问题 | 结论 | 理由 |
|---|---|---|
| **五指独立动作？** | **必须，核心** | A 阶段发现「能量错误集中于食指、无名/小指无输出」+ demo 交叉相关「对角不占优」是 **crosstalk 伪影**。唯理腕带 crosstalk 结构不同，只有**五指独立激活**才能让 adapter 学到「第 i 个 EMG 通道 → 第 i 个手指」的新解耦关系。数据里只有协同握力则永远学不会解耦。 |
| **自然力度变化？** | **必须，核心** | 模型需要**连续 force-response 曲线**（Pearson r 的唯一有效评价对象），而非离散等级。每指做「轻压 → 中等 → 最大舒适 → 缓慢释放」的连续渐变，**每指重复 3 次**，自然覆盖低/中/高力度范围，**不报 25/50/75/100% 档位**。 |
| **全手握力？** | **必须** | 真实使用是协同抓握，且补充多肌肉协同 EMG pattern（多通道同时响应场景）。作为独立动作段，不是主体。 |
| **静态保持力？** | **可选，MVP 第一轮可省** | 静态保持（等长收缩）对 **Pearson r（动态相关）贡献小**，主要验证 MAE/R² 的稳态尺度。本方案按「可选」处理，暂不纳入。 |

### 3.3 单 session 动作时序表（~180s）

| 段 | 动作 | 内容 | 时长 |
|---|---|---|---|
| S0 | 静息 baseline | 手腕放松、手指悬空，连续不动（供 baseline 减法） | 15 s |
| S1 | 五指独立自然力度 | 5 指 × 3 次，每指一次「轻压→中等→最大舒适→缓慢释放」约 8s | 15×8s = 120 s |
| S2 | 全手握力 | 自然握紧 → 保持 → 放松，4 次 | 4×6s = 24 s |
| S3 | 静息（结尾） | 放松，保持不动 | 15 s |
| — | 余量 | 放松 / 自由换动作补采 | ~6 s |

**S1 单指自然力度细节（核心）**：
- 顺序：拇指 → 食指 → 中指 → 无名指 → 小指，**轮换 3 轮**（每指共出现 3 次，提高输入空间覆盖）。
- 每次约 8s：轻压→中等→最大舒适（连续加压约 5s）→ 缓慢释放（约 3s），一个完整自然力往返。
- **节奏说明**：每指只喊 2 个提示（加压/释放），换指时蜂鸣+大字「换【某指】」，给足反应时间，**不切碎成多段短提示**（避免跟不上指令）。
- **不报、不数百分比档位**：力度从「几乎不按」连续渐变到「自然最大舒适」，中间平滑过渡，**禁止人为套 25/50/75/100% 档位**。
- **禁止**快速点击、长时间不动、连续揉压；保持「连续 force-response」而非离散台阶。

---

## 4. 同步采集流程

### 4.1 三模态同步（复用现有 `01_采集/collect_sync.py`，零改造）

三模态同步机制已由 `collect_sync.py` 解决，B 阶段**直接复用**：

| 模态 | 硬件 | 同步方式 |
|---|---|---|
| EMG 8ch + IMU 6轴 | CP2102 腕带（921600 baud） | 同一字节流交织，靠 marker 区分（0xAA=EMG / 0xBB=IMU），host 逐帧记 `perf_counter` 时间戳 |
| FSR 8ch ADC | Arduino Nano（250000 baud） | 文本 CSV「t_ms,v0..v7」，host 记 `host_s` 时间戳 |

- **统一时钟**：EMG/IMU/FSR 都用 host `perf_counter` 同一时钟基准 → 三模态可直接对齐。
- **不假设采样率**：实测采样率，`convert_to_forceband.py` 独立重采样到 1000Hz。
- 采集命令：`python collect_sync.py --name b_stage_s01 --duration 180 --bstage --emg-port COM4 --force-port COM5`。

### 4.2 FSR 作为 label 的定义（复用 `02_处理/convert_to_forceband.py` + `04_微调/scripts/finetune.py`）

label pipeline（已在 `04_微调/label_pipeline_说明.md` 定稿）：

```
原始 ADC(A0~A4)
  ─[丢 A5-A7, 重排 [4,3,2,1,0] → thumb..pinky]─▶  ADC
  ─[baseline 减法：ADC_rel = ADC − 静息均值]──▶  ADC_rel
  ─[÷ percentile(ADC_rel, 99)  train-only]────▶  label ≈ [0,1]  「归一化 FSR ADC 响应」
```

- **label 不是牛顿**：是「归一化相对 FSR ADC 响应」，与指尖力单调相关但不等于牛顿。B 阶段目标就是恢复这个相对响应的追踪，**不做牛顿标定**。
- **归一化 scale 只在 train 上统计**（`percentile(ADC_rel, 99)`），val/test 信息不泄漏。
- 五指顺序已核实：`FSR_CH_ORDER=[4,3,2,1,0]` = thumb=a4 / index=a3 / middle=a2 / ring=a1 / pinky=a0，与官方一致。

---

## 5. 数据划分（session-level，防时间泄漏）

**硬约束**（`finetune.py` 已内置运行时校验，违规直接退出）：

1. **session-level split**：以整个 session 为最小单位，train/val/test 三集合**两两不相交**。
2. **禁止**同一 session 随机切 window 分配不同 split（否则时间相邻 window 跨 split 泄漏）。
3. 归一化 scale 只在 train 统计（已实现）。
4. window 内：train 用 1/4 stride（overlap），val/test 用非重叠窗口（`data.py` 已实现）。

| split | session | 说明 |
|---|---|---|
| train | b_stage_s01, b_stage_s02 | |
| val | b_stage_s03 | early stopping |
| test | b_stage_s04 | 最终评判 |

**关于 re-donning（重新穿戴）**：域偏移的核心假设是「电极位置差异」。若 4 个 session 同一次穿戴，模型学的是「这次穿戴的电极位置」，对「重新穿戴后的位置」泛化未知。**MVP 阶段允许同一次穿戴分 4 session**（先验证 adapter 有效性）；若预算允许，**session 间重新穿戴**更能反映真实泛化。此为已知限制，写入结论。

---

## 6. Baseline 设计（三档同口径）

三档 baseline 都要在**同一个 test session（b_stage_s04）**上评测，保证口径一致：

| baseline | 说明 | 预期 | 执行 |
|---|---|---|---|
| **A. zero-shot ForceBand 原模型** | 官方 checkpoint 直接推理，不做任何适配 | driven r≈0.087（复现 P0） | `03_推理/zero_shot_infer.py --hdf5 <test session>` |
| **B. linear calibration** | `FSR=W·pred+b` 逐指拟合（train 上拟合，test 上评） | r 不变（复现 A 阶段结论） | `03_推理/A_linear_calibration.py`（改指向新 test 数据） |
| **C. adapter fine-tuning** | 冻结 backbone+encoder，训 conv_blocks+head | **r 应显著 > A/B** | `04_微调/scripts/finetune.py` |

> 注意：A、B 之前在 `pilot_001`（静态按压占多的临时数据）上做过，B 阶段必须在**新采集的 b_stage_s04** 上重跑，才能和 C 同口径对比。A/B 结果既是「对照」也是「复现验证」。

---

## 7. 评价指标（五指分别）

沿用 `emg2force/eval.py` 的指标（对象：归一化 FSR ADC 响应 ≈[0,1]）：

| 级别 | 指标 | 说明 |
|---|---|---|
| **primary** | Pearson r | 预测与目标时序的线性相关，衡量「跟随响应波形」能力（连续时序关键） |
| **primary** | RMSE | 均方根误差 |
| **primary** | MAE | 平均绝对误差 |
| secondary | R² | 决定系数 |

**五指分别报告**：thumb / index / middle / ring / pinky 各自算 r、MAE、RMSE、R²。

**活性掩码**：`eval.py` 对无活动的指（静息/恒零）返回 NaN（`ss_tot > eps` 才算 R²，`std>0` 才算 r）。报告时：
- 驱动指（thumb/index/middle）单独汇总均值（对齐官方口径）。
- ring/pinky 若在 test session 里无独立活动，标注 NaN 并说明（这正是 A 阶段发现的「无名/小指无输出」问题，需要 S1 单指按压段来提供其独立活动）。

---

## 8. 可执行 Protocol（一步步）

### Step 1 · 采集（4 个 session）

```bash
cd "C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流/01_采集"

# 方式 A：一键驱动（推荐，session 间自动暂停确认，4 个 session 同构）
python collect_bstage.py --emg-port COM4 --force-port COM5

# 方式 B：手动逐条（每 session 一条，屏幕逐段喊自然力度变化动作）
python collect_sync.py --name b_stage_s01 --duration 180 --bstage --emg-port COM4 --force-port COM5
python collect_sync.py --name b_stage_s02 --duration 180 --bstage --emg-port COM4 --force-port COM5
python collect_sync.py --name b_stage_s03 --duration 180 --bstage --emg-port COM4 --force-port COM5
python collect_sync.py --name b_stage_s04 --duration 180 --bstage --emg-port COM4 --force-port COM5
```

- 产出：`data/calibration/b_stage_s0{1..4}_raw.hdf5` + `b_stage_s0{1..4}_force.csv`。
- 采集时按 §3.3 动作时序，做自然力度变化（不数百分比档位）。
- 采集前静息检查：FSR 各通道读数稳定、无漂移。
- 采集后跑一次 `pilot_quality_check.py` 抽查数据质量（EMG 激活 / FSR 单调 / 对齐）。

### Step 2 · 转换标准 HDF5

```bash
cd "C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流/02_处理"
python convert_to_forceband.py --one b_stage_s01
python convert_to_forceband.py --one b_stage_s02
python convert_to_forceband.py --one b_stage_s03
python convert_to_forceband.py --one b_stage_s04
```

- 产出：标准 HDF5（`forceband/timeseries/{timestamps, emg(8), imu(10), force(5)}`），1000Hz。

### Step 3 · 写 split（session-level）

手工创建 `04_微调/data/splits_weili/`：

```
train_weili.txt  →  b_stage_s01.hdf5, b_stage_s02.hdf5（绝对路径）
val_weili.txt    →  b_stage_s03.hdf5
test_weili.txt   →  b_stage_s04.hdf5
```

### Step 4 · Baseline A（zero-shot）

```bash
cd "C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流/03_推理"
python zero_shot_infer.py --hdf5 <b_stage_s04.hdf5 绝对路径> --output-dir results/b_baseline_zeroshot --emg-24col
```

### Step 5 · Baseline B（linear calibration）

```bash
cd "C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流/03_推理"
# 改 A_linear_calibration.py 指向 train(b_stage_s01+02) 拟合、test(b_stage_s04) 评测
python A_linear_calibration.py
```

### Step 6 · Baseline C（adapter 微调）

```bash
cd "C:/Users/26052/Desktop/SeeMe/唯理腕带_ForceBand迁移工作流/04_微调"

# 前置：在 scripts/finetune.py 加 --freeze-encoder 选项（唯一代码改动），
#       冻结 model.network.encoder 后训练 conv_blocks + head

# 命令前置 PYTHONPATH= 清空（规避沙箱 os.remove 替换的坑）
PYTHONPATH= python scripts/finetune.py \
  --train-split data/splits_weili/train_weili.txt \
  --val-split   data/splits_weili/val_weili.txt \
  --test-split  data/splits_weili/test_weili.txt \
  --freeze-backbone --freeze-encoder \
  --epochs 50 --lr 2e-5 --batch-size 16 --window-length 10000 --num-workers 0
```

### Step 7 · 评测 + 汇总

`finetune.py` 结束自动跑 `trainer.test`，输出 test 集五指分别的 MAE/RMSE/Peason/R²，与 A、B 汇总成对比表（见 §9）。

---

## 9. 判读标准（什么算「恢复力估计能力」）

| test 驱动指 Pearson r | 判读 |
|---|---|
| **> 0.5** | 强恢复：adapter 有效，接近官方 calibration 后水平（0.78）的路径清晰 |
| **0.3 ~ 0.5** | 中等恢复：adapter 有效但数据/适配不足，可加大数据或解冻 encoder（ablation C） |
| **0.1 ~ 0.3** | 弱恢复：方向对但效果有限，需排查输入对齐 / 电极位置 / 数据多样性 |
| **< 0.1 或负** | 失败：adapter 未生效，需重新审视「电极位置差异是否可被 conv 层吸收」这一假设 |

**辅助判据**：R² 从负转正（>0）是「预测优于均值」的标志；驱动指 MAE/RMSE 相对 baseline A 应下降。

**对比逻辑**：C 的 test r 显著高于 A（0.087）和 B（不变）→ 证明「轻量适配恢复力估计」成立；若 C ≈ A，则说明问题比「输入空间模式偏移」更深（可能是电极位置导致的不可迁移性，需自建模型）。

---

## 10. 风险与备选

| 风险 | 备选 |
|---|---|
| 4 session 同一次穿戴 → 泛化存疑 | session 间重新穿戴（re-donning），成本 +50% |
| 无名/小指无独立活动（A 阶段发现） | S1 单指段强化 ring/pinky；若仍无输出，判读时标注 NaN，聚焦驱动指 |
| 12 分钟数据不足 → adapter 欠拟合 | 加采 2 session（→ 6 session），或解冻 encoder（ablation C） |
| `--freeze-encoder` 需改代码 | 退路：直接用现有 `--freeze-backbone`（24% 方案）先跑，作为 ablation C 的上界 |
| label 归一化 scale 受离群尖峰影响 | 已用 percentile 99 而非 max，鲁棒；必要时改 percentile 95 |
