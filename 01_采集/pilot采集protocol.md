# Phase 0 · Pilot 采集 Protocol（唯理腕带 → ForceBand 迁移）

> 目的：**正式 15–20 min 数据集采集之前**，先做一次 ≤5 min 的短采集，验证「EMG + IMU + FSR」三模态数据质量本身是否合格，而不是训练。
> 状态：pilot **通过**后，才进入正式采集（`正式采集protocol.md`）。未通过则排查硬件/穿戴后重采，**不进入**正式采集。
> 判定工具：`02_处理/pilot_quality_check.py`（自动产出四项判定 + HTML 质量报告）。

---

## 0. 前置条件

- 穿戴 SOP 已完成：8ch EMG 电极贴牢、IMU 固定、5 个 FSR（A0=小指…A4=拇指）与五指对应无误。
- `01_采集/collect_sync.py` 可正常零处理落盘（`{name}_raw.hdf5` + `{name}_force.csv`）。
- 手放松平放时，FSR 各通道读数稳定（无明显抖动/漂移）。

---

## 1. 动作设计（总时长 ≤ 5 min）

| 段 | 动作 | 数量 | 单段时长 |
|---|---|---|---|
| **P0** | 静息 baseline | 连续静息 **30 s** | 30 s |
| **P1** | 单指按压 | **10 trials** | ~45 s |
| **P2** | 五指握力 | **5 trials** | ~30 s |

节奏与说明：

- **P0 · 静息 30 s**：手腕放松平放、手指自然悬空，**连续 ≥30 s 不动**。供 baseline 减法（`pilot_quality_check.py` 默认取前 30 s 作静息段）与 IMU 漂移判定。
- **P1 · 单指按压 10 trials**：任选手指（建议轮换拇指/食指/中指），每次「按 2 s → 保持 1 s → 放 2 s」。目的：让**单指通道**产生清晰、孤立的按压峰，供 FSR 单调性判定与 EMG 激活判定。
- **P2 · 五指握力 5 trials**：全手握拳/抓握，「握 3 s → 松 3 s」。目的：让**五通道协同**抬升，验证多通道同时响应。

> 关键：每次按压都要有「按 → 保持 → 释放」完整节奏，**不要快速点击、不要长时间不动、不要连续揉压**（连续揉压会破坏 FSR 单调性判定与逐 trial 对齐判定）。

---

## 2. 采集命令

```bash
cd 01_采集
# 5 min 内：P0(30s) + P1(10 trials) + P2(5 trials)，实际约 110 s，留足余量
python collect_sync.py --name pilot_001 --duration 110
# 若需指定串口
python collect_sync.py --name pilot_001 --duration 110 --emg-port COM4 --force-port COM5
```

- 命名建议：`pilot_001`、`pilot_002`…… 每次重采序号 +1。
- 落盘：`01_采集/data/calibration/pilot_001_raw.hdf5` + `pilot_001_force.csv`。

---

## 3. 质量检查命令

```bash
cd 02_处理
# 读 01_采集/data/calibration/pilot_001_*，输出 HTML 报告 + overlay 图
python pilot_quality_check.py --name pilot_001
# 静息段非 30s 时（测试旧数据）可指定
python pilot_quality_check.py --name pilot_001 --rest-sec 5.0
```

输出（默认 `02_处理/data/pilot_check/`）：
- `pilot_001_pilot_overlay.png` —— 三模态时间 overlay 图
- `pilot_001_pilot_report.html` —— 图文质量报告（四项判定 + 指标数值）

---

## 4. 判定标准（pilot 通过 = 四项全 PASS）

| 检查项 | 合格标准 |
|---|---|
| **① EMG 激活** | 按压段至少 1 通道 RMS 明显高于静息段（≥2× 且 ≥ 绝对阈值） |
| **② FSR 单调响应** | 按压上升段单调递增（递增差分占比 ≥ 阈值），非抖动/平台 |
| **③ IMU 漂移** | 静息段加速度模长稳定在重力附近、陀螺仪模长≈0，无明显线性漂移 |
| **④ 三模态对齐** | FSR 每次按压 onset 在 EMG envelope / IMU magnitude 上同时有响应（≥70% trial） |

- **四项全 PASS** → 进入正式 15–20 min 采集（`正式采集protocol.md`）。
- **任一 FAIL** → 先排查：EMG 不激活查电极贴附/接触；FSR 不单调查传感器贴合/量程；IMU 漂移查固定松动；不对齐查采集时序，然后重采 pilot。

---

## 5. pilot 通过后的下一步

1. 执行正式采集（`正式采集protocol.md`：S0–S4 四类动作，session-level 划分）。
2. `02_处理/convert_to_forceband.py` 转标准 HDF5 → `make_split.py` 划 train/val/test。
3. 正式训练（baseline：`--freeze-backbone`），**pilot 阶段不训练**。
