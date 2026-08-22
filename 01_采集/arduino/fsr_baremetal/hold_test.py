import serial
import time

PORT = "COM5"
BAUD = 250000


def main():
    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(1.5)
    ser.reset_input_buffer()

    t0 = time.time()
    last_print = 0.0
    latest = [0] * 5

    print("=" * 56)
    print("按住不动测试（判断模块是直流还是交流耦合）")
    print("-" * 56)
    print("前 5 秒  ：手指别碰传感器（看空载基线）")
    print("5~15 秒  ：用一根手指按住 A0（小指）不放")
    print("15 秒后  ：松开手指")
    print("=" * 56, flush=True)

    while time.time() - t0 < 22:
        line = ser.readline().decode(errors="ignore").strip()
        if line and not line.startswith("#"):
            parts = line.split(",")
            if len(parts) >= 9:
                try:
                    latest = [int(p) for p in parts[1:6]]
                except ValueError:
                    pass

        t = time.time() - t0
        if t - last_print >= 1.0:
            last_print = t
            if t < 5:
                tag = "基线（别碰）"
            elif t < 15:
                tag = "按住！"
            else:
                tag = "已松开"
            print(
                f"t={t:4.1f}s [{tag:8s}] "
                f"ch0={latest[0]:4d} ch1={latest[1]:4d} "
                f"ch2={latest[2]:4d} ch3={latest[3]:4d} ch4={latest[4]:4d}",
                flush=True,
            )

    ser.close()
    print("\n测试结束。把上面 ch0 那一列的走势告诉我。", flush=True)


if __name__ == "__main__":
    main()
