#!/usr/bin/env python3
"""8 通道单指映射验证（交互版：每阶段屏幕实时提示"按哪个手指"）。

用途：确认 5 个 FSR 传感器实际接在 Arduino 的哪几个模拟口（A0-A7）。
背景：当前烧录的是 ForceBand_FSR_8ch_scan.ino，串口输出 t_ms, a0..a7 共 8 通道。
     上一个版本是固定倒计时盲测，导致"看到提示时已经跑完"；本版改为：
     每阶段开始前打印醒目提示 → 3 秒准备倒计时 → 采集时每秒报剩余时间。

用法：接好 Arduino（COM5）后运行，看到"按回车开始"后再进入节奏。
     测拇指时请把手掌其余部分抬离阵列，只用拇指指尖点压（否则整掌下压会带动所有通道）。
输出：8 个通道每段相对静息基线的增量，以及检测到的按压通道。
"""
import serial, time
import numpy as np

PORT = "COM5"
BAUD = 250000

STAGES = [
    ("静息基线", 4),
    ("小指", 6),
    ("无名指", 6),
    ("中指", 6),
    ("食指", 6),
    ("拇指（手掌抬离，只拇指指尖点压）", 8),
    ("静息恢复", 4),
]


def record(s, label, duration):
    """采集一个阶段，实时打印提示，返回 (ts, adc(N,8))。"""
    print("\n" + "=" * 56, flush=True)
    if "静息" in label:
        print(f"  ▶ 请放松：手指自然搭在 FSR 上，不要用力", flush=True)
    else:
        print(f"  ▶▶▶ 现在请按【{label}】◀◀◀", flush=True)
        print(f"      其余手指保持放松", flush=True)

    for i in (3, 2, 1):
        print(f"  准备 {i}...", flush=True)
        time.sleep(1)
    print(f"  ★ 开始记录【{label}】，共 {duration} 秒 ★", flush=True)

    t0 = time.perf_counter()
    frames = []
    buf = ""
    last_sec = -1
    while time.perf_counter() - t0 < duration:
        chunk = s.read(s.in_waiting or 1)
        if chunk:
            buf += chunk.decode("utf-8", errors="replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                parts = line.strip().split(",")
                if len(parts) < 9:
                    continue
                try:
                    adc = np.array([float(p) for p in parts[1:9]], dtype=np.float64)
                except ValueError:
                    continue
                frames.append((time.perf_counter() - t0, adc))
        sec = int(time.perf_counter() - t0)
        if sec != last_sec and sec < duration:
            last_sec = sec
            print(f"    【{label}】还剩 {duration - sec} 秒", flush=True)

    print(f"  ✓ 【{label}】记录完成", flush=True)
    if not frames:
        return np.zeros((0,)), np.zeros((0, 8))
    ts = np.array([f[0] for f in frames])
    adc = np.stack([f[1] for f in frames])
    return ts, adc


def main():
    s = serial.Serial(PORT, BAUD, timeout=0.2)
    s.setDTR(False); s.setRTS(False); time.sleep(0.1); s.setDTR(True)
    time.sleep(2.5)
    s.reset_input_buffer()

    print("=" * 56, flush=True)
    print(" 8 通道单指映射验证（带实时提示）", flush=True)
    print("=" * 56, flush=True)
    print(" 将依次测试：静息基线 → 小指 → 无名指 → 中指 → 食指 → 拇指 → 静息恢复", flush=True)
    print(" 每阶段屏幕都会提示你按哪个手指，并倒计时 3 秒。", flush=True)
    print(" 测拇指时：手掌其余部分抬离阵列，只用拇指指尖点压！", flush=True)
    print("-" * 56, flush=True)
    input("【准备好了吗？手掌自然放在 FSR 阵列上，然后按回车开始】")

    results = []
    for label, dur in STAGES:
        ts, adc = record(s, label, dur)
        results.append((label, adc))
    s.close()

    base = results[0][1]
    if base.shape[0] < 10:
        print("⚠️ 静息基线数据太少，请检查连接后重跑。", flush=True)
        return
    baseline = np.percentile(base, 5, axis=0)
    print("\n" + "=" * 56, flush=True)
    print(" 静息基线 (A0..A7，取 5% 分位):", flush=True)
    print("  " + "  ".join(f"A{c}:{baseline[c]:.0f}" for c in range(8)), flush=True)
    print("=" * 56, flush=True)

    hdr = "".join(f"{'A' + str(c):>8}" for c in range(8))
    print(f"{'阶段':<22}{hdr}   => 检测到", flush=True)
    for label, adc in results:
        if adc.shape[0] < 5:
            continue
        inc = adc.mean(axis=0) - baseline
        best = int(np.argmax(inc))
        print(f"{label:<22}" + "".join(f"{inc[c]:>8.0f}" for c in range(8))
              + f"   => A{best} +{inc[best]:.0f}", flush=True)

    print("\n=== 完成。重点看「拇指」段是 A 几跳（若 A5/A6/A7 明显跳，则拇指接在那个口）===", flush=True)


if __name__ == "__main__":
    main()
