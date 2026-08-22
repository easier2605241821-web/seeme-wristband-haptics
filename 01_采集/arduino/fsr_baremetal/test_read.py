"""FSR 固件串口验证脚本：读 20 秒，统计每通道 min/max/mean，并实时打印最近 3 秒的读数变化。"""
import serial
import time
from collections import deque

PORT = "COM5"
BAUD = 250000
DURATION = 20.0

ser = serial.Serial(PORT, BAUD, timeout=1)
print(f"[{time.strftime('%H:%M:%S')}] 打开 {PORT} @ {BAUD}，开始读取 {DURATION}s，请按压传感器...")

start = time.time()
rows = []
window = deque(maxlen=300)  # ~3s @100Hz
last_print = 0.0

try:
    while time.time() - start < DURATION:
        line = ser.readline()
        if not line:
            continue
        try:
            parts = line.decode(errors="ignore").strip().split(",")
            if len(parts) != 9:
                continue
            t_ms = int(parts[0])
            vals = [int(x) for x in parts[1:9]]
            rows.append(vals)
            window.append(vals)
        except (ValueError, IndexError):
            continue

        now = time.time() - start
        if now - last_print >= 3.0:
            last_print = now
            # 窗口内每通道 min-max
            stats = []
            for ch in range(8):
                col = [r[ch] for r in window]
                stats.append(f"ch{ch}:{min(col)}-{max(col)}")
            print(f"[{now:5.1f}s] " + "  ".join(stats))
finally:
    ser.close()

if not rows:
    print("!! 未收到任何有效数据行")
else:
    print(f"\n共收到 {len(rows)} 行，{len(rows)/max(1,(time.time()-start)):.1f} Hz")
    print("全时段每通道统计:")
    for ch in range(8):
        col = [r[ch] for r in rows]
        print(f"  ch{ch}: min={min(col):4d}  max={max(col):4d}  mean={sum(col)/len(col):7.1f}  {'<-- 有变化' if max(col)-min(col) > 5 else '恒定(可能没信号)'}")
