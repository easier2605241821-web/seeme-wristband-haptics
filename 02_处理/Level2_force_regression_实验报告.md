# Level 2 force_score 回归实验报告

日期：2026-08-23

## 目标

停止 `high / not_high` 二分类优化，改为连续估计：

```text
EMG 8ch + IMU 6d -> force_score [0,1]
```

FSR 只作为离线 teacher 生成连续标签。实时震动仍必须经过 decision layer：

```text
force_score > 0.8 持续 500ms -> 震动
force_score < 0.5 -> 停止
```

模型不直接输出震动。

## 标签来源

使用上一轮 `l2_make_force_state_dataset.py` 生成的 500ms 窗口数据：

`02_处理/data/l2_force_state/l2_force_state_s03_s04_windows.csv`

标签处理已包含：

- FSR baseline 校正
- FSR 平滑
- 按 session / mode 归一化到 `force_score [0,1]`
- 段首尾 trim 500ms，降低动作起止污染

数据：

- rows：2624
- features：48
- window：500ms
- stride：250ms

## 模型

本轮比较四个 baseline：

1. RMS 规则 baseline
   - 使用 `f33 = EMG sum RMS`
   - 在 train session 上用 RMS 分位数归一化

2. Ridge Regression
   - 线性回归 + L2
   - 作为最小可解释 baseline

3. Random Forest Regression
   - `sklearn RandomForestRegressor`
   - 小深度，限制过拟合

4. XGBoost Regression
   - `xgboost reg:squarederror`
   - 小深度树，偏稳健

评估方式：

- session cross validation
- `l2_s03 -> l2_s04`
- `l2_s04 -> l2_s03`

指标：

- MAE
- RMSE
- R²
- Pearson correlation
- decision layer precision / recall / false high rate

## 聚合结果

Cross-session test aggregate：

| Model | MAE | RMSE | R² | Corr | Decision Precision | Decision Recall | False High Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| RMS rule | 0.500 | 0.623 | -1.618 | -0.078 | 0.334 | 0.593 | 0.547 |
| Ridge | 0.287 | 0.347 | 0.189 | 0.455 | 0.656 | 0.229 | 0.070 |
| Random Forest | 0.284 | 0.344 | 0.200 | 0.469 | 0.613 | 0.116 | 0.041 |
| XGBoost | 0.274 | 0.323 | 0.300 | 0.552 | 0.579 | 0.126 | 0.042 |

## 分 split 结果

### RMS rule

- `s03 -> s04`: MAE 0.542, RMSE 0.655, R² -1.894, corr -0.185, decision R 0.387, FHR 0.393
- `s04 -> s03`: MAE 0.458, RMSE 0.591, R² -1.341, corr 0.030, decision R 0.799, FHR 0.700

解释：RMS 规则能报出很多 high，但 false high 极高，和之前现场“自然动作也震”一致。

### Ridge

- `s03 -> s04`: MAE 0.280, RMSE 0.336, R² 0.238, corr 0.488, decision R 0.220, FHR 0.022
- `s04 -> s03`: MAE 0.295, RMSE 0.358, R² 0.140, corr 0.422, decision R 0.238, FHR 0.119

解释：Ridge 比规则稳定，误触发低，但高分触发召回不足。

### Random Forest

- `s03 -> s04`: MAE 0.271, RMSE 0.323, R² 0.297, corr 0.547, decision R 0.116, FHR 0.016
- `s04 -> s03`: MAE 0.298, RMSE 0.366, R² 0.104, corr 0.390, decision R 0.117, FHR 0.067

解释：Random Forest 更保守，false high 低，但 `score>0.8` 几乎不敢触发。

### XGBoost

- `s03 -> s04`: MAE 0.265, RMSE 0.310, R² 0.353, corr 0.601, decision R 0.160, FHR 0.042
- `s04 -> s03`: MAE 0.282, RMSE 0.335, R² 0.246, corr 0.502, decision R 0.092, FHR 0.041

解释：XGBoost 是本轮连续 force_score 拟合最好的模型，但高风险 decision recall 仍然偏低。

## 结论

回归路线比分类路线更符合问题本质：

- 不再强迫 noisy FSR label 切成 hard class
- 可以保留连续强度信息
- XGBoost 的时间序列相关性已经到约 0.55

但当前仍不建议进入实时震动部署：

- 按指定逻辑 `score>0.8 持续500ms`，XGBoost decision recall 只有约 0.13
- Ridge / RF 虽误触发低，但同样漏报
- RMS 规则 recall 高但 false high 过高，不适合产品体验

当前状态应定义为：

```text
Level 2 regression baseline established, not deployment-ready.
```

## 产物

脚本：

- `02_处理/l2_train_force_regression.py`

模型：

- `03_推理/models/l2_force_score_ridge_s03_s04.json`
- `03_推理/models/l2_force_score_xgboost_s03_s04.json`
- `03_推理/models/l2_force_score_rf_s03_s04.joblib`
- `03_推理/models/l2_force_score_rf_s03_s04_meta.json`

本地报告：

- `02_处理/data/l2_force_regression_models/l2_force_regression_report.txt`
- `02_处理/data/l2_force_regression_models/l2_force_regression_report.json`

复现命令：

```powershell
cd "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理"
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe l2_train_force_regression.py
```

## 下一步

下一步不是部署，而是补采并改善 teacher label：

1. 继续采真实化妆连续过程，不只采 4s/6s 离散段。
2. 对捏持和打粉分开建模，避免稳态用力与冲击动作混在一个 score 里。
3. 对 `force_score` 增加人工审查图，确认 FSR teacher 分数是否符合体感。
4. 重新跑本回归脚本，目标门槛：

```text
cross-session corr >= 0.70
decision recall >= 0.60
false high rate <= 0.08
```

达到后，再新增实时脚本：

```text
l2_realtime_force_score.py
```

其结构必须是：

```text
Sensor -> Feature -> Regression model -> force_score -> Decision layer -> Vibration
```
