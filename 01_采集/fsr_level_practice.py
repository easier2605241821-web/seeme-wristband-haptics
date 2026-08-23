#!/usr/bin/env python3
"""FSR力度练习：重采 Level 2 前练习轻/正常/重三档。

当前 FSR 固件输出 250000 baud CSV: t_ms,a0..a7。
本脚本只看 A0-A4，先采 3 秒静息基线，然后实时显示相对基线增量。

目标范围（相对基线 ADC）：
  轻    +80 ~ 200
  正常  +250 ~ 450
  重    +500 ~ 650
  >680  视为接近饱和，Level 2 三档会分不开
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import serial


FINGERS = ["小指A0", "无名A1", "中指A2", "食指A3", "拇指A4"]


def classify(delta: float) -> str:
    if delta < 50:
        return "静/太轻"
    if delta < 80:
        return "略轻"
    if delta <= 200:
        return "轻"
    if delta < 250:
        return "轻-正常间"
    if delta <= 450:
        return "正常"
    if delta < 500:
        return "正常-重间"
    if delta <= 650:
        return "重"
    if delta <= 680:
        return "偏重"
    return "饱和"


def read_adc_line(ser: serial.Serial) -> list[int] | None:
    line = ser.readline()
    if not line:
        return None
    try:
        parts = line.decode(errors="ignore").strip().split(",")
        if len(parts) != 9:
            return None
        return [int(float(x)) for x in parts[1:9]]
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description="FSR力度练习：避免 Level 2 采集时轻/正常/重全部饱和")
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--baud", type=int, default=250000)
    ap.add_argument("--baseline-s", type=float, default=3.0)
    args = ap.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    time.sleep(0.3)
    ser.reset_input_buffer()

    print("=" * 72)
    print(f"FSR 力度练习  {args.port} @ {args.baud}")
    print("目标增量：轻 +80~200 | 正常 +250~450 | 重 +500~650 | >680 饱和")
    print("先放松采静息基线，不要碰 FSR。Ctrl+C 退出。")
    print("=" * 72)

    frames = []
    t0 = time.time()
    while time.time() - t0 < args.baseline_s:
        vals = read_adc_line(ser)
        if vals is not None:
            frames.append(vals)
    if len(frames) < 20:
        ser.close()
        raise SystemExit("数据太少，请检查 COM 口/Nano 固件。")

    baseline = np.percentile(np.asarray(frames, dtype=np.float64), 5, axis=0)
    print("静息基线 A0..A7:", " ".join(f"{x:.0f}" for x in baseline))
    print()

    last_print = 0.0
    try:
        while True:
            vals = read_adc_line(ser)
            if vals is None:
                continue
            now = time.time()
            if now - last_print < 0.20:
                continue
            last_print = now
            delta = np.maximum(np.asarray(vals, dtype=np.float64) - baseline, 0)
            d5 = delta[:5]
            best = int(np.argmax(d5))
            parts = "  ".join(f"{FINGERS[i]}:{d5[i]:4.0f}" for i in range(5))
            print(f"\r{parts}  => {FINGERS[best]} {d5[best]:.0f} ADC [{classify(d5[best])}]   ",
                  end="", flush=True)
    except KeyboardInterrupt:
        print("\n结束。正式采 Level 2 时尽量让三档落在目标范围，不要长期 700+。")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
