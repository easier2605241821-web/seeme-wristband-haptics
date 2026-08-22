"""自由按压测试：40 秒，实时显示每通道当前值 + 累计峰值。用户随意用力按压各传感器。"""
import serial
import time

PORT = "COM5"
BAUD = 250000
DURATION = 40.0

ser = serial.Serial(PORT, BAUD, timeout=1)
print(f"[{time.strftime('%H:%M:%S')}] 自由按压测试 40s：请逐个用力按压 5 个 FSR，每个按 2-3 秒\n")

start = time.time()
last_print = 0.0
cur = [0]*8
peak = [0]*8

try:
    while time.time() - start < DURATION:
        line = ser.readline()
        if not line:
            continue
        try:
            parts = line.decode(errors="ignore").strip().split(",")
            if len(parts) != 9:
                continue
            vals = [int(x) for x in parts[1:9]]
            cur = vals
            for i in range(8):
                if vals[i] > peak[i]:
                    peak[i] = vals[i]
        except (ValueError, IndexError):
            continue

        now = time.time() - start
        if now - last_print >= 2.0:
            last_print = now
            cur_s = "  ".join(f"ch{i}:{cur[i]:4d}" for i in range(8))
            pk_s  = "  ".join(f"ch{i}:{peak[i]:4d}" for i in range(8))
            print(f"[{now:5.1f}s] 当前 {cur_s}")
            print(f"         峰值 {pk_s}")
finally:
    ser.close()
print("\n完成。峰值 > 100 的通道说明有信号进入。")
