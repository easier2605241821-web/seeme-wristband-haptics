# Level 2 high-risk 二分类实验报告

日期：2026-08-23

## 目标

本轮不做完整 `Low / Normal / High` 部署，改为 P0 更直接的风险检测任务：

```text
EMG 8ch + IMU 6d -> P(high exertion)
```

标签来自上一轮 FSR teacher pipeline：

```text
high = force_state high
not_high = force_state low 或 normal
```

实时部署原则：

```text
model output P(high)
-> decision layer
-> P(high)>0.8 持续约 500ms 才震动
-> P(high)<0.5 停止
```

模型不直接控制震动。

## 数据

输入数据集：

`02_处理/data/l2_force_state/l2_force_state_s03_s04_windows.csv`

参数：

- window：500ms
- stride：250ms
- features：48
- rows：2624
- high：607
- not_high：2017

## 模型

本轮比较两个 baseline：

1. Logistic Regression
   - 自实现 binary logistic
   - 增加 high class weight
   - high weight 网格：`1, 2, 3, 5, 8, 12`

2. XGBoost
   - `xgboost==3.4.1`
   - `binary:logistic`
   - scale_pos_weight multiplier 网格：`0.5, 1, 2, 3, 5`

评估方式：

- session cross validation
- `l2_s03 -> l2_s04`
- `l2_s04 -> l2_s03`
- 重点指标：
  - high precision
  - high recall
  - false high rate

## Logistic 结果

最佳平衡点：`high_weight=3.0`

使用原始窗口阈值 `P(high)>=0.80`：

| Split | Precision | Recall | False high rate |
|---|---:|---:|---:|
| s03 -> s04 | 0.810 | 0.323 | 0.024 |
| s04 -> s03 | 0.434 | 0.237 | 0.088 |

加入 decision layer 后：

| Split | Precision | Recall | False high rate |
|---|---:|---:|---:|
| s03 -> s04 | 0.401 | 0.326 | 0.155 |
| s04 -> s03 | 0.309 | 0.271 | 0.173 |

解释：

- class weight 确实能提高 recall。
- 但超过 `high_weight=5` 后，false high 会严重爆炸。
- `P(high)>0.8 + exit<0.5` 的 decision layer 会让误触发持续更久，导致 false high rate 变差。

## XGBoost 结果

最佳平衡点：`scale_pos_weight_mult=3.0`

使用原始窗口阈值 `P(high)>=0.80`：

| Split | Precision | Recall | False high rate |
|---|---:|---:|---:|
| s03 -> s04 | 0.490 | 0.301 | 0.099 |
| s04 -> s03 | 0.412 | 0.361 | 0.147 |

加入 decision layer 后：

| Split | Precision | Recall | False high rate |
|---|---:|---:|---:|
| s03 -> s04 | 0.438 | 0.449 | 0.183 |
| s04 -> s03 | 0.375 | 0.430 | 0.204 |

解释：

- XGBoost 的 recall 比 Logistic 更高，尤其加入 decision layer 后达到约 `0.43-0.45`。
- 但 precision 只有约 `0.38-0.44`，false high rate 约 `18%-20%`，不适合直接接震动。
- `scale_pos_weight_mult=5` recall 更高，但 false high 已接近或超过 `20%`，路演会明显误触发。

## 结论

本轮 high-risk 二分类比上一轮三分类更贴近 P0 目标，但仍不建议进入实时震动部署。

原因：

- Logistic：误触发较低时 recall 太低。
- XGBoost：recall 提升明显，但 false high 和 precision 不达标。
- 当前两组 session 仍不足以泛化到稳定的高力度检测。

部署门槛建议：

```text
两向 cross-session:
high precision >= 0.70
high recall >= 0.60
false high rate <= 0.08
```

当前未达到。

## 产物

脚本：

- `02_处理/l2_train_high_risk.py`

模型：

- `03_推理/models/l2_high_risk_logistic_s03_s04.json`
- `03_推理/models/l2_high_risk_xgboost_s03_s04.json`

本地报告：

- `02_处理/data/l2_high_risk_models/l2_high_risk_report.txt`
- `02_处理/data/l2_high_risk_models/l2_high_risk_report.json`

复现命令：

```powershell
cd "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理"
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe l2_train_high_risk.py
```

## 下一步

继续补采，而不是接震动：

1. 真实捏持过重动作，多采拇指+食指、拇指+中指、三指捏。
2. 真实正常动作，多采自然化妆过程中的 not_high。
3. 单独补误触发负样本：抬腕、屈腕、张手、甩手、自然悬放。
4. 重新生成 high/not_high 数据集，再跑本脚本比较 Logistic 与 XGBoost。

达到部署门槛后，再新增 `l2_realtime_high_risk.py`，实现：

```text
P(high)>0.8 持续 500ms -> 震动
P(high)<0.5 -> 停止
```
