"""FSR 小指诊断：逐段按压，对比小指(A0) vs 食指(A3) 的 ADC 响应幅度。

用途：判断"小指 FSR 不灵敏"到底是「小指力小（正常）」还是「硬件无响应（故障）」。
      5 段各 6 秒，屏幕喊动作；结束输出对比表和判定。

运行（在 01_采集 目录）：
    python fsr_finger_diag.py            # 默认 COM5 @ 250000
    python fsr_finger_diag.py --port COM5
"""
import serial, time, argparse

SEGMENTS = [
    ("静息 baseline", "手完全放松，五指别碰传感器"),
    ("轻压小指",       "用日常打字的小力按住小指"),
    ("重压小指",       "小指用你能给的最大力按住"),
    ("轻压食指",       "同样的轻力按住食指（对照组）"),
    ("重压食指",       "同样的最大力按住食指（对照组）"),
]
SEG_SEC = 6.0
FINGER = {0: "小指A0", 3: "食指A3"}


def amp(col):
    return (max(col) - min(col)) if col else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--baud", type=int, default=250000)
    args = ap.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=1)
    time.sleep(0.3)
    ser.reset_input_buffer()
    print(f"打开 {args.port} @ {args.baud}，5 段各 {SEG_SEC:.0f}s 按压测试\n")

    all_seg = []
    try:
        for idx, (name, hint) in enumerate(SEGMENTS):
            print(f"\n>>> 第{idx+1}段【{name}】—— {hint}  （{SEG_SEC:.0f}s）")
            print("   \a\a\a")
            seg = []
            t0 = time.time()
            while time.time() - t0 < SEG_SEC:
                line = ser.readline()
                if not line:
                    continue
                try:
                    p = line.decode(errors="ignore").strip().split(",")
                    if len(p) != 9:
                        continue
                    seg.append([int(x) for x in p[1:9]])
                except (ValueError, IndexError):
                    continue
            all_seg.append(seg)
            out = f"    {name}: "
            for ch in (0, 3):
                col = [r[ch] for r in seg]
                out += f" {FINGER[ch]} base={min(col):4d} max={max(col):4d} amp={amp(col):4d} |"
            print(out)
    finally:
        ser.close()

    if len(all_seg) < 5:
        print("\n!! 数据不足，请重跑")
        return

    rest, lp, hp, li, hi = all_seg
    r0 = amp([r[0] for r in rest])          # 小指静息噪声
    light_pinky = amp([r[0] for r in lp])
    heavy_pinky = amp([r[0] for r in hp])
    light_index = amp([r[3] for r in li])
    heavy_index = amp([r[3] for r in hi])

    print("\n" + "=" * 62)
    print(f"  小指(A0)  静息噪声={r0:4d}   轻压={light_pinky:4d}   重压={heavy_pinky:4d}")
    print(f"  食指(A3)  轻压={light_index:4d}   重压={heavy_index:4d}")
    print("-" * 62)
    if heavy_pinky > 50 and heavy_pinky > r0 + 30:
        print("  ✅ 小指有响应，只是幅度偏小 → 「小指力小」正常现象，可继续采集")
    elif heavy_pinky <= r0 + 10:
        print("  ⚠️ 小指重压几乎无响应 → 排查：接线/调理板/薄膜是否贴好/是否折损")
    else:
        print("  ⚠️ 小指响应偏弱 → 检查薄膜受力点是否贴正、有无折痕")
    print("=" * 62)


if __name__ == "__main__":
    main()
