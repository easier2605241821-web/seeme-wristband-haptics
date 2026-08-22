#!/usr/bin/env python3
"""单指映射物理验证：实时检测哪个 ADC 通道对应哪个手指。

用途：采集前确认「代码写的引脚映射」与「实际贴的 FSR 传感器」物理一致。
用法：接好 Arduino（COM5）+ 戴好腕带，运行后按提示依次单指按压 FSR 阵列。
输出：每个按压段各通道相对静息基线的增量，以及检测到的按压手指。
"""
import serial, time
import numpy as np

PORT = "COM5"
BAUD = 250000

# 分段：(起始秒, 结束秒, 标签)
SEGMENTS = [
    (0, 4, "静息基线"),
    (4, 10, "小指 Pinky"),
    (10, 16, "无名指 Ring"),
    (16, 22, "中指 Middle"),
    (22, 28, "食指 Index"),
    (28, 34, "拇指 Thumb"),
    (34, 40, "静息恢复"),
]
FINGER_OF_CH = {0: "小指", 1: "无名指", 2: "中指", 3: "食指", 4: "拇指"}


def main():
    s = serial.Serial(PORT, BAUD, timeout=0.2)
    s.setDTR(False); s.setRTS(False); time.sleep(0.1); s.setDTR(True)
    time.sleep(2.5)
    s.reset_input_buffer()

    print("=== 单指映射验证 ===", flush=True)
    print("倒计时 10 秒，请准备：右手掌自然放在 FSR 阵列上，先放松。", flush=True)
    for i in range(10, 0, -1):
        print(f"  {i}...", flush=True)
        time.sleep(1)

    t0 = time.perf_counter()
    frames = []  # (t, a0..a4)
    buf = ""
    while time.perf_counter() - t0 < 40:
        chunk = s.read(s.in_waiting or 1)
        buf += chunk.decode("utf-8", errors="replace")
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            parts = line.strip().split(",")
            if len(parts) < 9:
                continue
            try:
                adc = np.array([float(p) for p in parts[1:6]], dtype=np.float64)  # a0..a4
            except ValueError:
                continue
            frames.append((time.perf_counter() - t0, adc))
    s.close()

    if len(frames) < 100:
        print(f"⚠️ 数据太少（{len(frames)} 帧），检查连接", flush=True)
        return

    ts = np.array([f[0] for f in frames])
    adc = np.stack([f[1] for f in frames])  # (N, 5)

    # 静息基线 = 前 4 秒各通道 5 百分位
    base_mask = ts < 4
    baseline = np.percentile(adc[base_mask], 5, axis=0)
    print(f"\n静息基线(A0小指..A4拇指): {np.round(baseline, 0)}", flush=True)

    print("\n每段各通道相对基线的增量(均值):", flush=True)
    print(f"{'段落':<12}" + "".join(f"{FINGER_OF_CH[c]:>8}" for c in range(5)) + "   => 检测到按压", flush=True)
    for start, end, label in SEGMENTS:
        m = (ts >= start) & (ts < end)
        if not m.any():
            continue
        inc = adc[m].mean(axis=0) - baseline
        best = int(np.argmax(inc))
        print(f"{label:<12}" + "".join(f"{inc[c]:>8.0f}" for c in range(5)) + f"   => {FINGER_OF_CH[best]}(ch{best}) +{inc[best]:.0f}", flush=True)

    print("\n=== 完成。请对照：你按的手指 是否等于 上面'检测到按压'列 ===", flush=True)


if __name__ == "__main__":
    main()
