# Level 2 force_score Teacher V2 实验报告

日期：2026-08-24

## 目标

上一轮审查发现旧 teacher label 的主要问题是：

- `force_score` 大量饱和到 `0/1`；
- 很多协议“正常”段被标成 high；
- 稳态捏持、打粉冲击、负样本混在同一个分数里。

本轮先做一个可逆的 V2 teacher baseline：

```text
不改 48 features
不换模型
不进入深度学习
只重做 FSR teacher label
```

## V2 做了什么

新增脚本：

```text
02_处理/l2_make_force_state_dataset_v2.py
```

核心变化：

1. 旧版是 session 内只有两套阈值：

```text
steady threshold
tap threshold
```

2. V2 改成 action group 级别：

```text
mode + phase + target + expected_fsr
```

例如：

- 单指拇指、单指食指分别校准；
- 拇指+食指捏工具、拇指+中指捏工具分别校准；
- 打粉单独校准；
- 负样本仍然强制 `force_score=0`。

3. 校准锚点使用同样的 500ms 窗口，而不是整段动作 p90。

```text
light_anchor  -> score 0.20
normal_anchor -> score 0.50
high_anchor   -> score 0.85
cap_anchor    -> score 1.00
```

这一步很重要：第一次 V2 用整段动作 p90 做 anchor，会导致 500ms 重力度窗口达不到高锚点，high 标签偏少。现在已改成窗口级 anchor。

## 生成的数据集

数据集：

```text
02_处理/data/l2_force_state/l2_force_state_s03_s04_v2_windows.csv
```

Meta：

```text
02_处理/data/l2_force_state/l2_force_state_s03_s04_v2_windows.meta.json
```

基础信息：

- rows：2624
- features：48
- window：500ms
- stride：250ms
- sessions：`l2_s03 + l2_s04`

V2 label 分布：

| Item | Old Teacher | V2 Teacher |
|---|---:|---:|
| `force_score = 0` | 584 / 2624 = 22.3% | 584 / 2624 = 22.3% |
| `force_score ≈ 1` | 610 / 2624 = 23.2% | 87 / 2624 = 3.3% |
| `force_score >= 0.8` | 844 / 2624 = 32.2% | 529 / 2624 = 20.2% |

结论：V2 明显减少了“满格饱和”，teacher 连续性比旧版好。

## XGBoost Regression 结果

复用同一个训练脚本，只换数据集：

```text
02_处理/l2_train_force_regression.py
```

Cross-session test aggregate：

| Model | MAE | RMSE | R² | Corr | Decision Precision | Decision Recall | False High Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| RMS rule | 0.505 | 0.611 | -2.239 | -0.052 | 0.213 | 0.595 | 0.545 |
| Ridge | 0.246 | 0.298 | 0.231 | 0.486 | 0.647 | 0.215 | 0.030 |
| Random Forest | 0.244 | 0.301 | 0.213 | 0.474 | 0.547 | 0.046 | 0.008 |
| XGBoost | 0.234 | 0.284 | 0.301 | 0.552 | 0.931 | 0.051 | 0.002 |

对比旧版 XGBoost：

| Metric | Old Teacher | V2 Teacher |
|---|---:|---:|
| MAE | 0.274 | 0.234 |
| RMSE | 0.323 | 0.284 |
| R² | 0.300 | 0.301 |
| Corr | 0.552 | 0.552 |

解释：

- V2 让连续分数更容易拟合，所以 MAE/RMSE 变好；
- 但 cross-session correlation 没有提高，说明腕带信号与 FSR teacher 的对应关系仍受 session/佩戴/动作差异影响；
- `score>0.8` 的实时触发太保守，recall 很低。

## 阈值校准结果

XGBoost + V2 teacher：

| Smooth | Threshold | Precision | Recall | False Alarm | Event Recall |
|---:|---:|---:|---:|---:|---:|
| 0ms | 0.4 | 0.302 | 0.853 | 0.497 | 0.945 |
| 0ms | 0.5 | 0.359 | 0.537 | 0.242 | 0.822 |
| 0ms | 0.6 | 0.467 | 0.229 | 0.066 | 0.384 |
| 0ms | 0.7 | 0.687 | 0.087 | 0.010 | 0.137 |
| 0ms | 0.8 | 0.865 | 0.060 | 0.002 | 0.096 |
| 500ms | 0.5 | 0.361 | 0.541 | 0.242 | 0.767 |
| 500ms | 0.6 | 0.498 | 0.233 | 0.059 | 0.356 |
| 1000ms | 0.5 | 0.359 | 0.518 | 0.233 | 0.726 |
| 1000ms | 0.6 | 0.516 | 0.214 | 0.051 | 0.329 |

目前最保守可解释候选：

```text
smooth=0ms
threshold=0.60
precision=0.467
recall=0.229
false_alarm=0.066
event_recall=0.384
```

这仍然不够部署。

## Teacher V2 审查结果

旧版 teacher 审查有 12 个明显异常组；V2 后剩 4 个：

| Flag | Session | Phase | Protocol | Target | true high rate |
|---|---|---|---|---|---:|
| normal_has_many_high_teacher | l2_s03 | S2_tool_pinch | 正常 | 拇指+中指捏工具 | 0.424 |
| normal_has_many_high_teacher | l2_s03 | S2_tool_pinch | 正常 | 拇指+食指捏工具 | 0.212 |
| heavy_or_fast_has_low_high_teacher | l2_s03 | S2_tool_pinch | 重 | 拇指+中指捏工具 | 0.333 |
| heavy_or_fast_has_low_high_teacher | l2_s03 | S3_powder_tap | 重 | 粉扑/粉刷 | 0.439 |

结论：V2 teacher 的方向是对的，明显减少了正常动作被误标 high 的情况；但工具捏持和打粉仍不能用一个统一 `force_score` 完美表达。

## 当前判断

V2 是一个更好的 teacher baseline，但还不是实时部署方案。

现在状态：

```text
Level 2 V2 teacher pipeline established.
XGBoost baseline improved in MAE/RMSE.
False alarm 可控时 recall 仍不足。
暂不进入实时震动部署。
```

## 下一步

不要继续只调 threshold。下一步应该把问题拆开：

```text
steady pinch score
tap impact score
motion artifact / negative gate
```

### 1. Steady pinch score

只训练：

```text
S1_single_finger + S2_tool_pinch
```

不混入打粉。

### 2. Tap impact score

只训练：

```text
S3_powder_tap
```

打粉要单独看冲击峰值/频率，不应和稳态捏持共用同一个 score。

### 3. Motion artifact gate

专门判断：

```text
S4_negative
尤其轻甩手、自然悬放、抬腕
```

它不是 force regression，而是一个 gate：

```text
如果 motion_artifact 高，则压制 force reminder
```

这一步更接近产品逻辑，也更符合你之前现场遇到的问题。

## 复现命令

```powershell
cd "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理"

# 1. 生成 V2 teacher 数据集
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe l2_make_force_state_dataset_v2.py --names l2_s03 l2_s04

# 2. 训练 V2 force regression
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe l2_train_force_regression.py --dataset "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理\data\l2_force_state\l2_force_state_s03_s04_v2_windows.csv" --report-dir "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理\data\l2_force_regression_v2_models" --out-ridge-model "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理\data\l2_force_regression_v2_models\l2_force_score_ridge_v2.json" --out-xgb-model "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理\data\l2_force_regression_v2_models\l2_force_score_xgboost_v2.json" --out-rf-model "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理\data\l2_force_regression_v2_models\l2_force_score_rf_v2.joblib" --out-rf-meta "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理\data\l2_force_regression_v2_models\l2_force_score_rf_v2_meta.json"

# 3. 阈值校准
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe l2_calibrate_force_thresholds.py --dataset "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理\data\l2_force_state\l2_force_state_s03_s04_v2_windows.csv" --report-dir "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理\data\l2_force_threshold_calibration_v2"

# 4. Teacher/model 审查
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe l2_audit_force_score.py --dataset "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理\data\l2_force_state\l2_force_state_s03_s04_v2_windows.csv" --report-dir "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理\data\l2_force_score_audit_v2"
```
