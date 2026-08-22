# 唯理腕带 IMU 数据解析修正与重新采集验证报告

> 日期：2026-08-21
> 目标：从「训模型」转为「先获得可靠的数据采集 pipeline」。本报告确认 IMU 协议解析已修正、重新采集的验证数据符合物理规律、实测采样率锁定，并给出 ForceBand 输入适配方案。

---

## 一、原错误原因

唯理腕带 BB 帧（IMU 数据帧）为 **29 字节**，协议结构如下：

| 字节 | 字段 |
|------|------|
| byte 0-2 | `D2 D2 D2` 帧头 |
| byte 3 | marker（`BB` = IMU 帧） |
| byte 4 | SN 序号 |
| **byte 5-6** | **未标注字段（非 gyro_x）** |
| byte 7-8 | gyro_x |
| byte 9-10 | gyro_y |
| byte 11-12 | gyro_z |
| byte 13-14 | acc_x |
| byte 15-16 | acc_y |
| byte 17-18 | acc_z |

**旧代码的错误**：`offset = 5 + ch * 2`，把 `byte5-6` 当作 `gyro_x`，导致：

1. **整体错位 2 字节** —— gyro_x 读到了 byte5-6（未标注字段），gyro_y 读到了 byte7-8（真实 gyro_x）……
2. **漏掉真实的 acc_z**（byte17-18 被读成「不存在的第 7 通道」，且循环只取 6 通道）。
3. 结果：gyro 通道错位、acc_z 缺失，旧 hdf5 的 IMU 通道与真实物理量不对应，**不可用于 ForceBand 训练**。

> 结论：问题出在「载荷从 byte5 起」这句话的误解——载荷确实从 byte5 起，但 **byte5-6 是协议保留/未标注字段，真正传感器数据从 byte7 才开始**。

---

## 二、修正后的 byte 映射与落盘规范

### 2.1 BB 帧（IMU）解析

```python
# 载荷从 byte5 起，但 byte5-6 为未标注字段，真实数据从 byte7 开始
gyro_x = int.from_bytes(frame[7:9],   "big", signed=True)   # 大端有符号 int16
gyro_y = int.from_bytes(frame[9:11],  "big", signed=True)
gyro_z = int.from_bytes(frame[11:13], "big", signed=True)
acc_x  = int.from_bytes(frame[13:15], "big", signed=True)
acc_y  = int.from_bytes(frame[15:17], "big", signed=True)
acc_z  = int.from_bytes(frame[17:19], "big", signed=True)
```

换算系数：`GYRO_SCALE = 0.0012`（rad/s）、`ACC_SCALE = 0.0005978`（m/s²）。

### 2.2 AA 帧（EMG）解析（不变）

```python
offset = 5 + ch * 3   # 8 通道，24-bit 大端有符号，× 0.001 → μV
```

### 2.3 输出 IMU 数据顺序（落盘规范）

解析后 IMU 为 **6 维**，顺序固定为：

```
[acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
```

（acc 前 3、gyro 后 3 —— 与 `convert_to_forceband.py` 中 `acc = imu[:, :3]`、`gyro = imu[:, 3:]` 匹配。）

### 2.4 时间戳三要素（全部保留，不只存处理后数据）

设备协议帧**不含设备侧时钟**（仅 header + marker + SN + 载荷），因此「设备时间戳」无法从帧内获得。采用 host 侧双时钟：

| 字段 | 含义 | 存储名 |
|------|------|--------|
| **EMG timestamp** | host 逐帧接收时间 `time.perf_counter() - t0`（单调相对时钟，秒） | `weili/emg/ts` |
| **IMU timestamp** | host 逐帧接收时间 `time.perf_counter() - t0`（与 EMG 同一时钟） | `weili/imu/ts` |
| **host timestamp** | 同帧墙上时钟 `time.time()`（Unix epoch，秒），供绝对时间对齐 | `weili/emg/host_ts`、`weili/imu/host_ts` |

**原始字节完整保留**：每组另存 `raw`（N×29 uint8 原始帧），可随时用修正后协议重新解析，不丢信息。

每个 hdf5 落盘字段：`ts`（perf 相对）、`host_ts`（墙上 epoch）、`rx_idx`、`sn`、`data`（解析后）、`raw`（原始帧）。

---

## 三、静止测试结果（60 秒）

数据文件：`01_采集/data/calibration/static_test_060s_raw.hdf5`（EMG 14999 帧、IMU 6671 帧、零丢包）

### 3.1 物理黄金标准校验 ✅

| 指标 | 实测值 | 标准 | 判定 |
|------|--------|------|------|
| 加速度三轴合成 mean | **9.7218 m/s²** | ≈ 9.81 | ✅（偏差 0.9%，见下） |
| 合成 std | 0.0050 | 极小 | ✅ 极稳定 |
| 合成 min / max | 9.702 / 9.746 | — | ✅ |
| 偏离 >±0.2 m/s² 的帧数 | **0 / 6671** | 0 | ✅ 无跳变 |
| gyro 三轴均值 | +0.0059 / -0.0029 / -0.0009 rad/s | ≈ 0 | ✅ |
| gyro 三轴 std | < 0.001 rad/s | 极小 | ✅ 静息稳定 |
| 丢包（合并 SN 跳变 >5） | 0 | 0 | ✅ 零丢包 |

> **关于 9.7218 vs 9.81 的 0.9% 偏差**：这是 `ACC_SCALE = 0.0005978` 系数的系统标定误差（不是解析错误）。解析正确性已由「gyro≈0 + acc 三轴合成稳定 + 零跳变」三重验证确认。如需绝对精度，可将 `ACC_SCALE` 重新标定为 `0.0005978 × (9.81 / 9.7218) ≈ 0.0006032`（当前数值不影响 ForceBand 适配，因 ForceBand 官方输入同样只要求一致量纲）。

配图：`report_static_verify.png`（三轴加速度 / 加速度矢量和 / 三轴陀螺仪，静止全程稳定）。

### 3.2 10 秒自检

`imu_verify_001_raw.hdf5`（EMG 2499 帧、IMU 1111 帧、零丢包）同样通过，作为采集前的快速健康检查。

---

## 四、IMU 真实采样率

用 host 时间戳实测（`actual_frequency = 1 / mean(dt)`）：

| 数据流 | 帧数 | dt mean | dt std | dt min | dt max | **实测频率** |
|--------|------|---------|--------|--------|--------|--------------|
| **IMU** | 16678 | **8.993 ms** | 2.882 ms | 0.444 ms | 31.15 ms | **111.2 Hz** |
| **EMG** | 37500 | **4.000 ms** | 2.900 ms | 0.008 ms | 30.70 ms | **250.0 Hz** |

### 结论：104Hz 是芯片 ODR，不是实际输出频率

- 若为 104 Hz，dt 应为 9.615 ms；实测 dt = 8.993 ms → **111.2 Hz**，**更接近 111 Hz（9 ms）而非 104 Hz（9.615 ms）**。
- 客服所说的「104 Hz」是 **芯片配置的 ODR（输出数据速率）配置值**，实际输出为 **111.2 Hz**（协议/分频实现差异）。
- EMG 稳定 **250.0 Hz**，与标称一致。

> 工程口径：ForceBand 适配按 **IMU 实际 111.2 Hz** 处理，不写死 104 或 111，直接用时间戳中位间隔实测（`np.median(np.diff(ts))`）。

---

## 五、动作测试结果（150 秒）与 EMG-IMU 同步关系

数据文件：`01_采集/data/calibration/action_test_150s_raw.hdf5`（EMG 37500 帧、IMU 16678 帧、零丢包）

### 5.1 EMG 与动作对应 ✅

| 指标 | 实测值 | 说明 |
|------|--------|------|
| EMG 原始范围 | [-830, 907] μV | 静止 ±20 μV → 握拳数百 μV |
| EMG 包络（8ch 均值滑动 RMS） | min 1.06 / max 136.59 | 握拳时显著增大 |
| 包络静止基线（10 分位） | ≈ 18.84 μV | 静息噪声水平 |
| 包络动作峰值（99 分位） | ≈ 58.62 μV | **约 3× 基线** |

### 5.2 IMU 旋转响应 ✅

| 指标 | 实测值 | 说明 |
|------|--------|------|
| gyro 能量（三轴合成幅值） | min 0.001 / max 29.639 rad/s | 旋转时显著增大 |
| 静止基线（10 分位） | ≈ 0.006 rad/s | 静息≈0 |
| 旋转峰值（99 分位） | ≈ 15.761 rad/s | **约 2600× 基线** |
| acc 合成 | 2.750 ~ 28.730 m/s² | 动作时围绕 9.81 波动 |

配图：`report_action_verify.png`（EMG 包络波峰 = 握拳、gyro 波动 = 旋转、acc 合成围绕 9.81）。

### 5.3 EMG-IMU 同步关系 ✅

- **频率比**：EMG 250.0 Hz : IMU 111.2 Hz ≈ **2.25 : 1**（约 9:4）。
- **时间基准**：两流 `ts` 均为**同一 `perf_counter` 单调时钟**，可直接对齐，无需重建时间轴。
- **起点差** 7.30 ms、**终点差** 1.63 ms（150 s 尺度下可忽略，属两流各自起始时刻的自然差异）。
- **零丢包**：合并 SN 跳变 >1 的帧数 = 0。

---

## 六、ForceBand 输入适配方案

ForceBand 官方 released checkpoint 要求 **1000 Hz**、输入 `[emg(8), imu(10), force(5)]`（imu 10 维 = 四元数 4 + gyro 3 + acc 3）。

| 数据流 | 原始采样率 | 目标 | 处理方式 |
|--------|-----------|------|----------|
| EMG | 250 Hz | 1000 Hz | **4.0× 上采样**（线性插值；减直流对齐 ForceBand 前端隔直） |
| IMU | 111.2 Hz（实测） | 1000 Hz | **9.0× 时间插值** + Madgwick 生成四元数（dt 用实测中位间隔，不写死 Hz） |
| Force | —（本阶段无 FSR） | 1000 Hz | 静止/动作验证无 FSR，force 通道置零 |

### 实施状态

- **原始采样率保持不变**（符合「暂时不要修改原始采样率」要求），1000 Hz 是「额外生成的模型输入版本」，与原始数据并存。
- `convert_to_forceband.py` 已新增 **`--no-force` 模式**：不要求 `_force.csv`，force 通道置零，仅做 EMG + IMU 双流重采样到 1000 Hz 的验证。
- 已实测验证：`static_test_060s` → 59985 帧、`action_test_150s`（转换后同样成立）@1000Hz，时间同步正确。
- 后续正式采集（含 FSR）时，同一脚本走完整三流（EMG + IMU + FSR）路径。

### 数据文件清单

| 文件 | 内容 |
|------|------|
| `01_采集/data/calibration/imu_verify_001_raw.hdf5` | 10 s 自检（EMG 2499 / IMU 1111） |
| `01_采集/data/calibration/static_test_060s_raw.hdf5` | 60 s 静止（EMG 14999 / IMU 6671） |
| `01_采集/data/calibration/action_test_150s_raw.hdf5` | 150 s 动作（EMG 37500 / IMU 16678） |
| `01_采集/data/calibration/report_static_verify.png` | 静止测试配图 |
| `01_采集/data/calibration/report_action_verify.png` | 动作测试配图 |
| `02_处理/analyze_verification.py` | 本报告量化指标的复现脚本 |

---

## 七、旧数据处置（已确认）

- **不删除旧数据**：旧 hdf5 因 IMU 通道错位保留用于对比错误解析结果，但**不进入 ForceBand 训练流程**。
- 所有历史脚本副本中的旧偏移（`offset = 5 + ch*2`）已全部修正为 `7 + ch*2`（含 `ForceBand/`、`EMG力预测工具包/`、`ForceBand_数据采集推理工具包/`、`ForceBand_数据采集推理工具包使用版/`、交付包各副本、`emg_imu_server.py`、学习资料解析文档等 10+ 处），并全部通过语法检查。

---

**结论**：采集 pipeline 已可靠——IMU 解析正确（gyro≈0、acc 合成 9.72±0.005、零跳变零丢包）、真实采样率锁定（EMG 250Hz / IMU 111.2Hz，104Hz 为 ODR）、EMG-IMU 同一时钟同步、ForceBand 1000Hz 适配路径已打通。可以进入正式训练数据采集阶段。
