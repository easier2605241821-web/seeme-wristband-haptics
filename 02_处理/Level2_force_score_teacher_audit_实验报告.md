# Level 2 force_score Teacher Label 审查报告

日期：2026-08-24

## 目标

上一轮已经确认：

```text
XGBoost force_score regression > Ridge / RF / RMS rule
```

但阈值校准显示它还不能稳定进入实时震动。本轮不改 feature、不换模型、不进入深度学习，只审查：

1. FSR teacher 生成的 `force_score` 是否合理；
2. XGBoost 预测错在什么动作类型上；
3. 当前数据是否足够支撑实时提醒策略。

## 方法

脚本：

```text
02_处理/l2_audit_force_score.py
```

输入：

```text
02_处理/data/l2_force_state/l2_force_state_s03_s04_windows.csv
```

模型：

```text
XGBoost Regression
EMG 8ch + IMU 6d -> 48 features -> force_score [0,1]
```

评估方式仍然是 session cross validation：

- `l2_s03 -> l2_s04`
- `l2_s04 -> l2_s03`

离线 high truth：

```text
FSR teacher force_score >= 0.80
```

## 产物

本地审查文件：

```text
02_处理/data/l2_force_score_audit/l2_force_score_audit_report.txt
02_处理/data/l2_force_score_audit/l2_force_score_audit_report.json
02_处理/data/l2_force_score_audit/l2_force_score_group_metrics.csv
02_处理/data/l2_force_score_audit/l2_force_score_windows_with_predictions.csv
```

审查图：

```text
02_处理/data/l2_force_score_audit/l2_s03_force_score_timeline.png
02_处理/data/l2_force_score_audit/l2_s04_force_score_timeline.png
02_处理/data/l2_force_score_audit/l2_force_score_scatter.png
```

## 总体拟合

| Split | MAE | RMSE | R² | Corr |
|---|---:|---:|---:|---:|
| l2_s03 -> l2_s04 | 0.265 | 0.310 | 0.353 | 0.601 |
| l2_s04 -> l2_s03 | 0.282 | 0.335 | 0.246 | 0.502 |

这个结果和上一轮一致：XGBoost 仍是目前最好的连续分数模型，但相关性还不够高。

## Teacher Label 分布问题

当前 `force_score` 并不是真正细腻的连续标签，而是有明显饱和：

- 总窗口：2624
- `force_score = 0`：584 个，约 22.3%
- `force_score ≈ 1`：610 个，约 23.2%
- `force_score >= 0.8`：844 个，约 32.2%

这说明大量窗口被压到“完全无力”或“满格高力”，中间连续信息不足。对 regression 来说，这会让模型学到一个很硬的、噪声较大的 teacher。

## 分 Phase 结果

| Session | Phase | true high rate | pred p90 | MAE | th=0.7 FAR | th=0.7 Recall |
|---|---|---:|---:|---:|---:|---:|
| l2_s03 | S0_rest | 0.000 | 0.687 | 0.390 | 0.093 | 0.000 |
| l2_s03 | S1_single_finger | 0.345 | 0.760 | 0.231 | 0.154 | 0.333 |
| l2_s03 | S2_tool_pinch | 0.431 | 0.730 | 0.285 | 0.083 | 0.391 |
| l2_s03 | S3_powder_tap | 0.496 | 0.827 | 0.243 | 0.261 | 0.372 |
| l2_s03 | S4_negative | 0.000 | 0.655 | 0.369 | 0.074 | 0.000 |
| l2_s04 | S0_rest | 0.000 | 0.224 | 0.150 | 0.000 | 0.000 |
| l2_s04 | S1_single_finger | 0.374 | 0.730 | 0.251 | 0.106 | 0.254 |
| l2_s04 | S2_tool_pinch | 0.374 | 0.769 | 0.276 | 0.220 | 0.315 |
| l2_s04 | S3_powder_tap | 0.596 | 0.864 | 0.264 | 0.130 | 0.368 |
| l2_s04 | S4_negative | 0.000 | 0.561 | 0.318 | 0.000 | 0.000 |

解释：

- 打粉 `S3_powder_tap` 是最容易被预测成高分的动作，但它也有较高 false alarm。
- 工具捏持 `S2_tool_pinch` 在两次采集里表现不一致，尤其 `l2_s04` 的误报更高。
- `l2_s03` 的静息和负样本预测分数偏高，说明佩戴状态/session 差异会影响模型输出。

## 最关键的 Teacher Label 异常

脚本自动标出 12 个异常组。主要问题集中在“协议上写正常，但 FSR teacher 认为很多窗口 high”：

| Session | Phase | Protocol | Target | true high rate |
|---|---|---|---|---:|
| l2_s03 | S1_single_finger | 正常 | 小指 | 0.576 |
| l2_s03 | S1_single_finger | 正常 | 无名指 | 0.273 |
| l2_s03 | S2_tool_pinch | 正常 | 拇指+中指捏工具 | 0.697 |
| l2_s03 | S2_tool_pinch | 正常 | 拇指+食指+中指三指捏 | 0.303 |
| l2_s03 | S2_tool_pinch | 正常 | 拇指+食指捏工具 | 0.394 |
| l2_s03 | S3_powder_tap | 正常 | 粉扑/粉刷 | 0.228 |
| l2_s04 | S1_single_finger | 正常 | 小指 | 0.273 |
| l2_s04 | S1_single_finger | 正常 | 拇指 | 0.152 |
| l2_s04 | S1_single_finger | 正常 | 食指 | 0.394 |
| l2_s04 | S2_tool_pinch | 正常 | 拇指+中指捏工具 | 0.424 |
| l2_s04 | S3_powder_tap | 正常 | 粉扑/粉刷 | 0.263 |
| l2_s04 | S3_powder_tap | 轻 | 粉扑/粉刷 | 0.123 |

这说明当前 teacher label 并不等价于“用户主观正常/过重”。如果直接拿它训练实时提醒，模型会自然把部分正常动作学成 high。

## 负样本问题

负样本总体不是最坏，但“轻甩手”明显危险：

| Session | Target | true high rate | pred p90 | th=0.7 false alarm |
|---|---|---:|---:|---:|
| l2_s03 | 轻甩手 | 0.000 | 0.799 | 0.444 |
| l2_s04 | 轻甩手 | 0.000 | 0.633 | 0.000 |

这和现场观察一致：甩手、自然悬放一类动作容易让系统误以为“用力高”。这类问题不能只靠 force threshold 解决，必须在 decision layer 或数据设计里单独处理。

## 结论

当前 Level 2 regression 的主要瓶颈不是 XGBoost 不够强，而是：

1. FSR teacher label 过硬，`0` 和 `1` 饱和太多；
2. 同一个 `正常` 协议动作会被 teacher 大量标 high；
3. 稳态捏持和打粉冲击混在同一个 `force_score` 里，导致同一阈值难以兼顾；
4. 轻甩手等负样本会让模型输出偏高，和之前路演误触发体验一致；
5. session / 佩戴状态差异明显，`l2_s03` 和 `l2_s04` 的静息、负样本输出分布不同。

所以现在不应该继续单纯调阈值，也不应该急着接实时震动。

当前状态应定义为：

```text
Level 2 force regression pipeline 可运行；
XGBoost baseline 保留；
teacher label 需要重做/清洗；
实时部署暂缓。
```

## 下一步建议

### Step 1：重做 teacher label pipeline

不要再用一个全局 `steady normal_high` 阈值覆盖所有手指/工具动作。应改为：

```text
phase + target + mode 级别的 teacher normalization
```

例如：

- 单指按压：每个手指单独定 normal/high；
- 工具捏持：每种捏持组合单独定 normal/high；
- 打粉：单独用冲击峰值/频率，不和稳态捏持共用一个分数。

### Step 2：先分任务评估

分三条线评估，而不是一个总分：

```text
steady pinch score
tap impact score
motion artifact / negative gate
```

### Step 3：再训练 XGBoost regression

仍保留当前 48 features 和 XGBoost，不进入深度学习。

目标门槛：

```text
cross-session corr >= 0.70
recall >= 0.60
false alarm <= 0.15
轻甩手 false alarm <= 0.10
```

达到后再进入实时震动。

## 复现命令

```powershell
cd "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理"
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe l2_audit_force_score.py
```
