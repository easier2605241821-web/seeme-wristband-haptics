# Level 2 force_score 阈值校准实验报告

日期：2026-08-23

## 目标

继续保留当前最佳路线：

```text
EMG 8ch + IMU 6d -> 48 features -> XGBoost Regression -> force_score [0,1]
```

本轮不修改 feature，不进入深度学习，只做运行时 decision layer 前的校准：

- 扫描 `force_score` 触发阈值：`0.4 / 0.5 / 0.6 / 0.7 / 0.8`
- 比较因果 rolling average：`0ms / 500ms / 1000ms`
- 输出 `precision / recall / false alarm`
- 目标不是最高精度，而是判断“过大力度能不能及时提醒，同时误报不要破坏体验”

## 数据与评估方式

数据集：

```text
02_处理/data/l2_force_state/l2_force_state_s03_s04_windows.csv
```

基础信息：

- rows：2624
- features：48
- window：500ms
- stride：250ms
- sessions：`l2_s03`、`l2_s04`

评估方式：

- `l2_s03 -> l2_s04`
- `l2_s04 -> l2_s03`
- 只看 cross-session test，避免同一动作相邻窗口进入 train/test 造成泄漏

离线 truth 定义：

```text
FSR teacher force_score >= 0.80 视为 high force risk
```

模型仍是 XGBoost regression。FSR 只作为离线 teacher，不进入实时输入。

## XGBoost 连续分数拟合结果

| Split | MAE | RMSE | R² | Corr |
|---|---:|---:|---:|---:|
| l2_s03 -> l2_s04 | 0.265 | 0.310 | 0.353 | 0.601 |
| l2_s04 -> l2_s03 | 0.282 | 0.335 | 0.246 | 0.502 |

解释：连续分数相关性仍是目前几个模型里最好的，但它还不是一个可靠的实时震动策略。阈值和时间平滑会显著改变体验。

## 阈值和平滑扫描

| Smooth | Threshold | Precision | Recall | False Alarm | Event Recall | Mean Delay |
|---:|---:|---:|---:|---:|---:|---:|
| 0ms | 0.4 | 0.415 | 0.947 | 0.633 | 0.967 | 0.065s |
| 0ms | 0.5 | 0.457 | 0.886 | 0.500 | 0.967 | 0.114s |
| 0ms | 0.6 | 0.504 | 0.655 | 0.306 | 0.878 | 0.248s |
| 0ms | 0.7 | 0.584 | 0.333 | 0.112 | 0.678 | 0.426s |
| 0ms | 0.8 | 0.685 | 0.101 | 0.022 | 0.244 | 0.943s |
| 500ms | 0.4 | 0.418 | 0.951 | 0.629 | 0.978 | 0.067s |
| 500ms | 0.5 | 0.455 | 0.892 | 0.506 | 0.933 | 0.080s |
| 500ms | 0.6 | 0.510 | 0.660 | 0.301 | 0.878 | 0.315s |
| 500ms | 0.7 | 0.583 | 0.320 | 0.108 | 0.644 | 0.513s |
| 500ms | 0.8 | 0.706 | 0.085 | 0.017 | 0.189 | 1.271s |
| 1000ms | 0.4 | 0.417 | 0.954 | 0.633 | 0.967 | 0.057s |
| 1000ms | 0.5 | 0.455 | 0.902 | 0.512 | 0.922 | 0.090s |
| 1000ms | 0.6 | 0.512 | 0.661 | 0.298 | 0.856 | 0.368s |
| 1000ms | 0.7 | 0.586 | 0.294 | 0.098 | 0.522 | 0.634s |
| 1000ms | 0.8 | 0.770 | 0.068 | 0.010 | 0.156 | 1.472s |

## 结论

这轮校准说明：

- `threshold=0.4/0.5` 太敏感，虽然能抓住高力度，但 false alarm 达到 `0.50-0.63`，现场会变成“正常动作也一直提醒”。
- `threshold=0.6` 是敏感档，recall 约 `0.66`，event recall 约 `0.86-0.88`，但 false alarm 仍约 `0.30`，路演可能能展示“会提醒”，但产品体验还不稳。
- `threshold=0.7` 是当前最保守可试档，false alarm 约 `0.10-0.11`，但 recall 只有约 `0.29-0.33`，会漏掉很多过大力度窗口。
- `threshold=0.8` 误报最低，但基本漏报，不适合当前数据。
- 500ms / 1000ms rolling average 没有本质改善；高阈值下更稳但更慢、更漏报。

因此当前结论是：

```text
XGBoost force_score 仍保留，但暂不建议作为正式实时震动部署。
```

如果必须做下一轮现场试验，建议分两个模式：

1. 保守验证档：`smooth=0ms, threshold=0.7`
   - false alarm：0.112
   - recall：0.333
   - 用来观察误触发是否可接受

2. 敏感调试档：`smooth=500ms, threshold=0.6`
   - false alarm：0.301
   - recall：0.660
   - 用来观察能否及时捕捉真实过大力度，但不应当作为产品体验档

## 产物

脚本：

```text
02_处理/l2_calibrate_force_thresholds.py
```

本地报告：

```text
02_处理/data/l2_force_threshold_calibration/l2_force_threshold_calibration_report.txt
02_处理/data/l2_force_threshold_calibration/l2_force_threshold_calibration_report.json
02_处理/data/l2_force_threshold_calibration/l2_force_threshold_calibration_summary.csv
```

复现命令：

```powershell
cd "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理"
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe l2_calibrate_force_thresholds.py
```

## 下一步

不要继续只调阈值。下一步应优先检查 teacher label 和数据分布：

1. 把 `force_score` 与真实动作段画成时间序列，人工看 FSR teacher 是否把“正常化妆动作”误标为高风险。
2. 将动作分开评估：捏持类、打粉冲击类、负样本类，不要只看总表。
3. 补采更接近真实化妆连续流程的数据，而不是只采离散提示动作。
4. 满足下面门槛后再进入实时震动：

```text
cross-session corr >= 0.70
recall >= 0.60
false alarm <= 0.15
event recall >= 0.75
```
