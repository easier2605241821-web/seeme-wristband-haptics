# Level 2 Makeup-risk 最小补采协议

目标：把 Level 2 从“泛化所有动作”收缩到 P0 真正需要的任务：

唯理腕带 EMG+IMU -> 化妆按压/打粉过重风险 -> 决策层震动。

这轮不追求五指力预测，也不要求 EMG 通道对应手指。FSR 只作为训练阶段 teacher label。

## 采集多少

最小可训练版本：2 个 session。

- `makeup_risk_s01`：正常佩戴采一轮。
- `makeup_risk_s02`：摘下腕带，重新戴一次，再采一轮。

每轮约 333 秒，即 5 分 33 秒。两轮合计约 11 分钟。

如果只采 1 轮，只能检查脚本/数据质量，不能做可靠的 session cross validation。

## 每轮采什么

脚本会自动提示，不需要背流程：

1. 静息 baseline：20s。
2. 刷具按压：拇指+食指，轻/正常/重，各 3 次。
3. 粉扑按压：拇指+食指+中指，轻/正常/重，各 3 次。
4. 打粉：轻拍、正常拍、重拍、快速连续拍，各 2 次。
5. 负样本：自然悬放、轻甩手、抬腕、旋腕。
6. 结尾静息：15s。

## 力度标准

看终端每秒显示的 `ΔADC`：

- 轻：大约 80-200。
- 正常：大约 250-450。
- 重：大约 500-650。
- 超过 680 接近饱和，尽量不要长期压到饱和。

“重”不是最大死命压，而是化妆场景里你认为应该提醒的过大力度。

## 执行命令

在 PowerShell 里：

```powershell
cd "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\01_采集"
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe .\collect_sync.py --name makeup_risk_s01 --makeup-risk
```

第一轮结束后，摘下腕带，等几秒，重新戴紧到日常舒适程度，再跑第二轮：

```powershell
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe .\collect_sync.py --name makeup_risk_s02 --makeup-risk
```

## 采完后的处理命令

```powershell
cd "C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\02_处理"
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe .\sync_check.py --name makeup_risk_s01
C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe .\sync_check.py --name makeup_risk_s02

C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe .\l2_make_force_state_dataset_v2.py --names makeup_risk_s01 makeup_risk_s02 --out-name l2_force_state_makeup_risk_s01_s02_v2_windows.csv

C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe .\l2_train_force_regression.py --dataset .\data\l2_force_state\l2_force_state_makeup_risk_s01_s02_v2_windows.csv --report-dir .\data\l2_makeup_risk_regression --out-ridge-model ..\03_推理\models\l2_force_score_ridge_makeup_risk_s01_s02.json --out-xgb-model ..\03_推理\models\l2_force_score_xgboost_makeup_risk_s01_s02.json --out-rf-model ..\03_推理\models\l2_force_score_rf_makeup_risk_s01_s02.joblib --out-rf-meta ..\03_推理\models\l2_force_score_rf_makeup_risk_s01_s02_meta.json

C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe .\l2_calibrate_force_thresholds.py --dataset .\data\l2_force_state\l2_force_state_makeup_risk_s01_s02_v2_windows.csv --report-dir .\data\l2_makeup_risk_threshold_calibration
```

## 判定是否成功

先看采集质量：

- EMG 约 250Hz。
- IMU 约 111Hz。
- FSR 约 100Hz。
- 合并 SN 丢包最好为 0。

再看模型和阈值扫描：

- 不只看 R2，也要看 `score>阈值` 后的 high recall 和 false alarm。
- 如果重按/重拍能及时进入高分，负样本 false alarm 明显下降，再进入实时部署。

