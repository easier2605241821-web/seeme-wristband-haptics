# Level 2 Makeup-risk s01+s02 实验报告

日期：2026-08-24

## 目标

本轮把 Level 2 任务从“泛化所有手指动作/力度”收缩为：

唯理腕带 EMG+IMU -> 化妆按压/打粉过重风险。

FSR 仍只作为离线 teacher label，实时阶段不使用 FSR。

## 数据

采集 session：

- `makeup_risk_s01`
- `makeup_risk_s02`

每轮 333 秒，包含静息、刷具按压、粉扑按压、打粉、负样本、结尾静息。

数据质量：

- 两轮 EMG 均约 250Hz。
- 两轮 IMU 均约 111Hz。
- 两轮 FSR 均约 100Hz。
- 两轮合并 SN 丢包均为 0。
- FSR 最大值约 849-859 ADC，说明部分重按/重拍接近或超过理想范围。

## 数据集

使用 `l2_make_force_state_dataset_v2.py` 生成：

`02_处理/data/l2_force_state/l2_force_state_makeup_risk_s01_s02_v2_windows.csv`

窗口设置：

- window = 500ms
- stride = 250ms
- feature_count = 48

窗口统计：

- 总窗口：1384
- low：786
- normal：352
- high：246
- force_score mean：0.348
- force_score p90：0.885
- force_score≈1：3.1%

标签分布比之前 s03+s04 更健康，顶满标签比例明显下降。

## 回归模型结果

session cross validation：

| model | MAE | RMSE | R2 | corr | decision precision | decision recall | false high rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| RMS rule | 0.514 | 0.629 | -2.373 | 0.028 | 0.124 | 0.527 | 0.554 |
| Ridge | 0.273 | 0.360 | -0.092 | 0.384 | 0.335 | 0.286 | 0.115 |
| Random Forest | 0.306 | 0.405 | -0.376 | 0.164 | 0.500 | 0.049 | 0.000 |
| XGBoost | 0.289 | 0.372 | -0.161 | 0.258 | 0.333 | 0.091 | 0.011 |

结论：

- RMS rule 召回较高，但误报率过高，不能作为当前化妆按压风险检测部署策略。
- XGBoost 在这轮变得过保守，漏掉大量 high。
- Ridge 反而是当前最均衡 baseline，但仍未达到部署要求。

## XGBoost 阈值扫描

候选：

- threshold = 0.50
- smoothing = 0ms
- precision = 0.333
- recall = 0.289
- false_alarm = 0.125
- event_recall = 0.424

结论：不部署。当前不是阈值问题，而是跨 session 泛化仍不足。

## 诊断

teacher audit 指向两个问题：

1. `S2_tool_pinch` 稳态按压：FSR teacher 能区分轻/正常/重，但模型预测没有随重按明显升高。说明腕带 EMG 对“稳态按压”的可见性仍弱，或两轮佩戴/动作差异导致 EMG pattern 不稳定。
2. `S3_powder_tap` 打粉：模型更容易抓动态冲击，但 s01 的“正常/快”标签边界有污染。

同步检查提示两轮都有连续揉压/释放不干净的问题：

- s01 有效释放 trial：6/26
- s02 有效释放 trial：4/29

这个检测不完全适配 5 秒稳态按压协议，但足以说明按压段和准备段之间需要更清晰地完全松开。

## 下一步

建议补采 `makeup_risk_s03`，不是增加泛化动作，而是采一轮更干净的同任务数据：

- 每个准备段必须完全松开，观察 `ΔADC` 回到接近 0。
- “重”控制在 500-650 ADC，避免长期超过 680。
- 稳态按压只做垂直压住，不揉、不扫、不转。
- 打粉重拍要短促弹开，不要拍完压住。
- 负样本不要碰 FSR。

如果 `s03` 干净：

- 先用 `s02+s03` 训练。
- `s01` 作为噪声对照，不优先进入部署模型。

