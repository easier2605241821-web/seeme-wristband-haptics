#!/usr/bin/env python3
"""
fsr_live_test.py — 实时显示 HX711 传感器数值，验证传感器是否响应
用法：
    python fsr_live_test.py [--port COM5] [--baud 115200]
按 Ctrl+C 停止
"""
import serial, time, sys, argparse

def main():
    ap = argparse.ArgumentParser(description="HX711 实时数值监控")
    ap.add_argument("--port", default="COM5", help="Arduino 串口号")
    ap.add_argument("--baud", type=int, default=115200)
    args = ap.parse_args()

    s = serial.Serial(args.port, args.baud, timeout=0.3)
    time.sleep(0.5)
    s.reset_input_buffer()

    print(f"\n{'='*60}")
    print(f"  HX711 实时监控 — {args.port} @ {args.baud}")
    print(f"  现在轮流按压每个传感器，看哪个通道数值有变化")
    print(f"  Ctrl+C 退出")
    print(f"{'='*60}\n")

    # 表头
    header = f"{'时间':>7s} | {'S1':>8s} {'S2':>8s} {'S3':>8s} {'S4':>8s} | 变化"
    print(header)
    print("-" * len(header))

    t0 = time.time()
    prev = None
    total = 0
    changed = 0

    try:
        while True:
            line = s.readline().decode(errors="ignore").strip()
            if not line or not line.startswith("DATA"):
                continue
            total += 1
            # 解析
            parts = line.replace("DATA ", "").strip().split()
            vals = []
            for p in parts:
                if ":" in p:
                    tag, v = p.split(":", 1)
                    try:
                        vals.append(float(v))
                    except:
                        vals.append(float("nan"))

            if len(vals) != 4:
                continue

            t = time.time() - t0
            # 计算变化
            if prev is not None:
                diffs = [abs(v - p) for v, p in zip(vals, prev)]
                max_d = max(diffs)
                if max_d > 0.01:
                    changed += 1
                    # 标记哪个通道变了
                    marks = [" ▲" if d > 0.01 else "  " for d in diffs]
                    change_str = " ".join(marks)
                    print(f"{t:6.1f}s | {vals[0]:8.3f} {vals[1]:8.3f} {vals[2]:8.3f} {vals[3]:8.3f} |{change_str}")
                else:
                    # 每 50 行打印一次（确认还在跑）
                    if total % 50 == 0:
                        print(f"{t:6.1f}s | {vals[0]:8.3f} {vals[1]:8.3f} {vals[2]:8.3f} {vals[3]:8.3f} | (无变化)")
            else:
                print(f"{t:6.1f}s | {vals[0]:8.3f} {vals[1]:8.3f} {vals[2]:8.3f} {vals[3]:8.3f} | (首帧)")
            prev = vals

    except KeyboardInterrupt:
        print(f"\n\n{'='*60}")
        print(f"  采集结束")
        print(f"  总帧数: {total}  变化帧数: {changed}")
        print(f"  采样率: {total/(time.time()-t0):.1f} Hz")
        if changed == 0:
            print(f"  ⚠️ 没检测到任何变化！")
            print(f"  可能原因：")
            print(f"    1. 传感器（load cell）没接到 HX711 模块上")
            print(f"    2. HX711 模块到 Arduino 的杜邦线松了")
            print(f"    3. HX711 的 DOUT 引脚短路/断路")
        else:
            print(f"  ✅ 传感器在工作！")
        print(f"{'='*60}")
    finally:
        s.close()

if __name__ == "__main__":
    main()
