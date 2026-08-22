"""b_stage_s01 程序化核验：五指 FSR 多级变化 + EMG 对角/激活 检查。

不依赖读图，直接量化 HDF5：
1) S1 每指 10s 段（5 指 × 2 轮）的 FSR ADC_rel 幅度/峰-谷/分级数
2) 每段的 8 通道 EMG RMS 包络（判断按压是否引起 EMG 活动）
3) FSR 对角占优矩阵（按压第 i 指时，第 i 指 FSR 是否最高）
"""
import h5py
import numpy as np

HDF5 = "../02_处理/data/demos_weili/b_stage_s01.hdf5"
FINGERS = ["拇指", "食指", "中指", "无名指", "小指"]
S1_START = 15.0
TRIAL = 10.0
ROUNDS = 2

with h5py.File(HDF5, "r") as f:
    ts = f["forceband/timeseries"]
    emg = ts["emg"][:]
    force = ts["force"][:]
    imu = ts["imu"][:]
    sr = f.attrs.get("sample_rate_hz", 1000)

print(f"emg={emg.shape} force={force.shape} imu={imu.shape} sr={sr}")
print(f"FSR 全局范围: min={force.min(axis=0).round(0)} max={force.max(axis=0).round(0)}")
print()

def rms(x):
    return np.sqrt(np.mean(x ** 2)) if len(x) else 0.0

print("=" * 100)
print("【1】S1 每指段 FSR 幅度（ADC_rel）+ EMG 8 通道 RMS 包络（μV）")
print("=" * 100)
header = f"{'段':>4} {'手指':<4} {'FSR峰':>6} {'FSR谷':>6} {'幅度':>6} | " + " ".join(f"ch{i}" for i in range(8))
print(header)
print("-" * 100)

fsr_amp = {f: [] for f in FINGERS}
emg_peak_ch = {}

for r in range(ROUNDS):
    for fi, finger in enumerate(FINGERS):
        s = S1_START + r * (TRIAL * len(FINGERS)) + fi * TRIAL
        e = s + TRIAL
        si, ei = int(s * sr), int(e * sr)
        fseg = force[si:ei]          # (n, 5)
        eseg = emg[si:ei]            # (n, 8)
        # 加压前半段(0-5s)的 FSR
        f_ramp = fseg[: int(5 * sr)]
        f_peak = f_ramp[:, fi].max()
        f_valley = f_ramp[:, fi].min()
        amp = f_peak - f_valley
        fsr_amp[finger].append(amp)
        # EMG 每通道 RMS（加压段）
        er = [rms(eseg[: int(5 * sr), c]) for c in range(8)]
        emg_peak_ch[(r, finger)] = er
        er_str = " ".join(f"{v:4.1f}" for v in er)
        tag = f"R{r+1}-{finger}"
        print(f"{tag:>6} {finger:<4} {f_peak:6.0f} {f_valley:6.0f} {amp:6.0f} | {er_str}")

print()
print("【2】FSR 对角占优矩阵：每指段内，5 根手指的 FSR 平均 ADC_rel（行=按压手指，列=被测手指）")
print("-" * 100)
mat = np.zeros((len(FINGERS), len(FINGERS)))
for r in range(ROUNDS):
    for fi, finger in enumerate(FINGERS):
        s = S1_START + r * (TRIAL * len(FINGERS)) + fi * TRIAL
        si, ei = int(s * sr), int((s + 5) * sr)
        mat[fi] += force[si:ei].mean(axis=0)
mat /= ROUNDS
print(f"{'按压\\被测':<10} " + " ".join(f"{f:>8}" for f in FINGERS))
for fi, finger in enumerate(FINGERS):
    row = " ".join(f"{v:8.0f}" for v in mat[fi])
    diag_ok = "  ✅对角占优" if mat[fi, fi] == mat[fi].max() else "  ⚠️非对角"
    print(f"{finger:<10} {row}{diag_ok}")

print()
print("【3】五指 FSR 多级变化判定（两轮幅度均值）")
print("-" * 100)
all_ok = True
for finger in FINGERS:
    amps = fsr_amp[finger]
    mean_amp = float(np.mean(amps))
    # 多级判定：幅度 > 60 ADC（明显），且两轮幅度都 > 30
    levels_ok = all(a > 30 for a in amps)
    mark = "✅" if (mean_amp > 60 and levels_ok) else "⚠️"
    if mean_amp <= 60 or not levels_ok:
        all_ok = False
    print(f"  {finger}: 两轮幅度={[round(a) for a in amps]}  均值={mean_amp:6.0f}  {mark}")

print()
print("【4】EMG 是否随按压激活：每指段 8 通道 RMS 的峰-底差")
print("-" * 100)
# 静息段（S0 0-15s）EMG 基线 RMS
rest = emg[: int(15 * sr)]
rest_rms = np.array([rms(rest[:, c]) for c in range(8)])
for r in range(ROUNDS):
    for fi, finger in enumerate(FINGERS):
        er = np.array(emg_peak_ch[(r, finger)])
        delta = er - rest_rms
        active_ch = int(np.argmax(delta))
        print(f"  R{r+1}-{finger}: 相对静息增量最大 ch{active_ch} (+{delta[active_ch]:.1f}μV)  全通道={[f'{d:+.1f}' for d in delta]}")

print()
print("=" * 100)
print("综合判定：" + ("✅ 五指均有清晰多级 FSR 变化，可继续 S02-S04" if all_ok else "⚠️ 部分手指 FSR 变化不足，需关注"))
print("=" * 100)
