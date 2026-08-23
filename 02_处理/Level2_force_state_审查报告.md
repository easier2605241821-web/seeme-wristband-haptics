# Level 2 force-state 审查报告

日期：2026-08-23

## 结论

当前 `l2_s03 + l2_s04` 可以生成更合理的 force-state teacher label，但离线评估还不足以替换实时路演脚本。

关键判断：

- 旧路线 `EMG+IMU -> p(remind) -> vibration` 任务定义过早，把“传感器事实”和“产品决策”混在一起。
- 新路线应改为 `EMG+IMU -> force_state/force_score -> decision layer -> vibration`。
- 当前两组数据训练出的 force-state 模型能降低误触发，但 High 召回偏低，说明还需要补采真实化妆动作和误触发动作。

## 新增离线流程

1. `l2_audit_force_labels.py`
   - 读取 `{name}_raw.hdf5`、`{name}_force.csv`、`{name}_labels.csv`
   - 用 FSR 作为 teacher 重新审计窗口标签

2. `l2_make_force_state_dataset.py`
   - 生成 500ms 窗口数据集
   - 输出 `force_score` 和 `force_state = low/normal/high`

3. `l2_train_force_state.py`
   - 训练轻量 softmax force-state 模型
   - 做 session-level cross validation

## 标签生成方式

FSR 不再直接等于 remind。处理逻辑：

- 静息段计算 FSR baseline
- FSR baseline subtraction 后做轻量平滑
- S1/S2 稳态捏持：用 expected FSR 通道均值作为 teacher metric
- S3 打粉：用 A0-A4 总量作为 tap teacher metric
- S0/S4/S5：协议定义为 low，不用高 EMG 触发 high
- 每个 session 独立估计 FSR 档位阈值：
  - `low/normal` = light 与 normal 中位数 midpoint
  - `normal/high` = normal 与 heavy 中位数 midpoint

## 500ms 数据集统计

生成文件：

- 本地 CSV：`02_处理/data/l2_force_state/l2_force_state_s03_s04_windows.csv`
- 本地 meta：`02_处理/data/l2_force_state/l2_force_state_s03_s04_windows.meta.json`

窗口参数：

- window：500ms
- stride：250ms
- trim：段首尾各 500ms

窗口数量：

- 总计：2624
- low：1436
- normal：581
- high：607

FSR teacher 阈值：

- `l2_s03 steady`: low/normal 299.1, normal/high 513.4
- `l2_s03 tap`: low/normal 890.8, normal/high 1416.4
- `l2_s04 steady`: low/normal 257.9, normal/high 483.3
- `l2_s04 tap`: low/normal 1242.7, normal/high 1724.2

## 交叉验证结果

模型：standardized softmax/logistic regression，48 个 EMG+IMU feature。

`l2_s03 -> l2_s04`：

- test accuracy：0.474
- high precision：0.675
- high recall：0.323
- false high rate：0.049

`l2_s04 -> l2_s03`：

- test accuracy：0.419
- high precision：0.427
- high recall：0.292
- false high rate：0.112

解释：

- force-state 方案确实把误触发压低了。
- 但 High 召回只有约 29%-32%，会漏掉很多真正过力。
- 因此当前模型只能作为离线诊断 baseline，不建议直接替换实时路演版。

## 窗口对照

额外测试了 750ms 和 1000ms。

750ms：

- `s03 -> s04`: high precision 0.705, high recall 0.315, false high 0.045
- `s04 -> s03`: high precision 0.403, high recall 0.271, false high 0.122

1000ms：

- `s03 -> s04`: high precision 0.674, high recall 0.314, false high 0.054
- `s04 -> s03`: high precision 0.385, high recall 0.245, false high 0.125

结论：更长窗口没有解决泛化问题，只是让模型更迟钝。

## High-vs-nonHigh 对照

把 `low/normal` 合成 non-high，只检测 high force，离线表现如下。

500ms，阈值 0.6：

- `s03 -> s04`: precision 0.770, recall 0.307, false positive rate 0.029
- `s04 -> s03`: precision 0.483, recall 0.247, false positive rate 0.075

500ms，阈值 0.5：

- `s03 -> s04`: precision 0.464, recall 0.472, false positive rate 0.173
- `s04 -> s03`: precision 0.335, recall 0.498, false positive rate 0.282

解释：阈值提高可以压误触发，但召回随即掉得很厉害。这说明问题不是“阈值没调好”，而是现有数据不足以让模型稳定泛化。

## 下一步

不要继续调实时阈值。下一步应补采：

1. 真实化妆捏持动作：拇指+食指、拇指+中指、三指捏，正常/过重各多轮。
2. 真实打粉动作：正常拍、过重拍、过快拍分别采集。
3. 误触发负样本：自然悬放、甩手、抬腕、屈腕、张手、旋腕。
4. 每个动作段保留明确准备时间和释放时间，训练时继续丢弃段首尾。

验收门槛建议：

- cross-session high precision >= 0.75
- cross-session high recall >= 0.60
- negative false high rate <= 0.05

达到门槛后，再接入 `03_推理/l2_realtime_force_state.py`。
