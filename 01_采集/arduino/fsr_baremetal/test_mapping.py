"""通道映射测试：30 秒，每 6 秒一个传感器，用户按提示顺序逐个按压。
顺序: 圆片 -> 长条1 -> 长条2 -> 长条3 -> 长条4
输出: 每个按压时段内各通道的响应幅度，用于确定 通道<->传感器 映射。"""
import serial
import time

PORT = "COM5"
BAUD = 250000
DURATION = 30.0
SEGMENT = 6.0
LABELS = ["圆片", "长条1", "长条2", "长条3", "长条4"]

ser = serial.Serial(PORT, BAUD, timeout=1)
print(f"[{time.strftime('%H:%M:%S')}] 开始映射测试 30s，请准备")
time.sleep(1.5)

seg_buf = []   # 当前时段数据
seg_idx = -1
seg_start = 0.0
start = time.time()

try:
    while time.time() - start < DURATION:
        now = time.time() - start
        seg = int(now // SEGMENT)
        if seg != seg_idx:
            # 时段切换: 汇报上一个时段
            if seg_buf:
                print(f"\n=== 时段 {seg_idx}: 按压「{LABELS[seg_idx]}」===")
                for ch in range(8):
                    col = [r[ch] for r in seg_buf]
                    amp = max(col) - min(col)
                    flag = "  <== 响应" if amp > 50 else ""
                    print(f"  ch{ch}: base={min(col):4d}  max={max(col):4d}  amp={amp:4d}{flag}")
            seg_idx = seg
            seg_buf = []
            seg_start = now
            if seg < len(LABELS):
                print(f"\n>>> 现在请按压「{LABELS[seg]}」并保持 ~3 秒...")
        line = ser.readline()
        if not line:
            continue
        try:
            parts = line.decode(errors="ignore").strip().split(",")
            if len(parts) != 9:
                continue
            vals = [int(x) for x in parts[1:9]]
            seg_buf.append(vals)
        except (ValueError, IndexError):
            continue
finally:
    ser.close()
print("\n完成")
