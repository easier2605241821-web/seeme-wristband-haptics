# Level 2 Makeup-risk s02+s03 实验报告

日期：2026-08-24

## 目标

验证补采 `makeup_risk_s03` 后，使用更干净的同任务数据能否让 Level 2 force_score regression 进入实时震动部署候选。

本轮训练数据：

- `makeup_risk_s02`
- `makeup_risk_s03`

`makeup_risk_s01` 暂不进入主训练集，作为较脏的对照样本。

## s03 数据质量

采集链路：

- EMG：250.0Hz
- IMU：111.2Hz
- FSR：100.0Hz
- 合并 SN 丢包：0

相对 s01/s02 的改善：

- FSR 最大值从约 849-859 降到 733，过压/饱和风险明显下降。
- FSR 静息占比约 53.6%，明显高于 s01/s02。
- sync_check 有效释放 trial 从 s01 的 6/26、s02 的 4/29 提升到 13/26。

注意：sync_check 的 trial 检测逻辑偏向“突发按压峰”，不完全适配本轮 5 秒稳态按压协议；因此“有效 trial 不足”不能直接判定数据不可用，但可作为释放边界质量参考。

## 数据集

使用 `l2_make_force_state_dataset_v2.py` 生成：

`02_处理/data/l2_force_state/l2_force_state_makeup_risk_s02_s03_v2_windows.csv`

窗口设置：

- window = 500ms
- stride = 250ms
- feature_count = 48

窗口统计：

- 总窗口：1384
- low：787
- normal：366
- high：231
- force_score mean：0.346
- force_score p90：0.882
- force_score≈1：2.9%

标签分布健康，没有大面积顶满。

## 回归模型结果

session cross validation：

| model | MAE | RMSE | R2 | corr | decision recall | false high rate |
|---|---:|---:|---:|---:|---:|---:|
| RMS rule | 0.438 | 0.562 | -1.701 | 0.056 | 0.558 | 0.419 |
| Ridge | 0.310 | 0.389 | -0.291 | 0.156 | 0.219 | 0.079 |
| Random Forest | 0.256 | 0.315 | 0.154 | 0.412 | 0.017 | 0.003 |
| XGBoost | 0.256 | 0.317 | 0.145 | 0.423 | 0.034 | 0.005 |

相对 `s01+s02`：

- XGBoost corr：0.258 -> 0.423
- XGBoost R2：-0.161 -> 0.145
- 整体回归关系明显改善。

但默认部署阈值 `score > 0.8` 太保守，几乎不提醒。

## XGBoost 阈值扫描

关键候选：

| smoothing | threshold | precision | recall | false alarm | event recall |
|---:|---:|---:|---:|---:|---:|
| 0ms | 0.4 | 0.293 | 0.576 | 0.278 | 0.750 |
| 0ms | 0.5 | 0.320 | 0.394 | 0.167 | 0.571 |
| 0ms | 0.6 | 0.392 | 0.203 | 0.063 | 0.357 |
| 500ms | 0.5 | 0.309 | 0.368 | 0.165 | 0.571 |
| 500ms | 0.6 | 0.388 | 0.195 | 0.062 | 0.286 |

脚本推荐：

- smoothing = 0ms
- threshold = 0.60
- precision = 0.392
- recall = 0.203
- false alarm = 0.063
- event recall = 0.357
- deployment_ready = False

## 诊断

`s02+s03` 已经说明 wristband EMG+IMU 与 FSR teacher 存在可学习关系，但还不足以支撑实时震动闭环。

主要问题：

1. 模型更容易学习 `S3_powder_tap` 打粉动态。
2. 对 `S2_tool_pinch` 稳态刷具/粉扑按压，模型预测 score 仍抬升不足。
3. 打粉的“正常”和“快”边界仍有混淆，尤其 `s03`：
   - `S3_powder_tap 快` true_high_rate = 0.304
   - `S3_powder_tap 正常` true_high_rate = 0.217

这不是简单调阈值能解决的问题。

## 当前结论

不部署 `s02+s03` XGBoost 实时震动模型。

可以把它作为离线方向验证：

- 数据质量比 `s01+s02` 明显改善。
- Regression 方向比二分类更合理。
- 但稳态化妆按压风险仍需要更强的训练信号或更贴近佩戴场景的补采。

## 下一步建议

优先方向不是继续泛采，而是改采集协议，让稳态按压信号更可学：

1. 增加“真实工具/脸部接触”场景，而不是只压 FSR。
2. 每个按压 trial 延长到 8-10 秒：前 2 秒渐入，中间 4-6 秒稳定保持，最后 2 秒释放。
3. 单独增加稳态重按样本，尤其：
   - 刷具按压-拇指食指
   - 粉扑按压-三指
4. 打粉先拆开做两个任务：
   - 过重：看单次冲击强度
   - 过快：看频率/节奏

产品 P0 临时策略：

- Level 1 规则阈值继续作为路演/链路演示主线。
- Level 2 暂时作为离线学习路线，不进入实时震动部署。

