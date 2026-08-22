#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
闭环震动测试【兜底低阈值版 + 自动记录 + 防抖 v2】：弱 EMG 信号下「用力 → 震动」。

v2 相比 v1 增加四层防抖，解决「档位在 1/2/3 间快速乱跳、分不清等级」的问题：
  1) EMA 时间平滑（--smooth-ms）：把瞬时 ratio 做一阶低通，压掉高频噪声；
  2) 升/降双阈值迟滞（--hyst）：升档用 lo/mid/hi，降档用 lo*hyst/mid*hyst/hi*hyst，
     在阈值附近留出「死区」，避免来回翻；
  3) 最短保持时长（--min-hold-ms）：每档至少稳定这么久才允许再切换；
  4) 拉长降档确认（--release-ms）：信号掉下去要持续够久才降档。

记录（每次运行生成三个文件，路径会打印出来）：
  data/vib_log/vib_YYYYMMDD_HHMMSS.csv          时间序列（20Hz）：t, 峰值, ratio(平滑), ratio_raw, 目标档, 实际档, 8通道峰值
  data/vib_log/vib_YYYYMMDD_HHMMSS_events.csv   命令事件（精确时刻）：t, 命令(0/1/2/3)
  data/vib_log/vib_YYYYMMDD_HHMMSS_baseline.txt 标定基线（静息 RMS/峰值、阈值参数）
  运行结束时会打印稳定性报告：切换次数、每档累计停留时长/占比。

用法：
    python vib_closed_loop_test.py                        # 默认 COM4 + COM5
    python vib_closed_loop_test.py --lo 1.25 --mid 1.5 --hi 2.0
    python vib_closed_loop_test.py --manual               # 手动：键盘 0/1/2/3 直接发
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import serial

FRAME_HEADER = b"\xD2\xD2\xD2"
EMG_MARKER = b"\xAA"
IMU_MARKER = b"\xBB"
EMG_FRAME_LEN = 29
IMU_FRAME_LEN = 29
EMG_SCALE = 0.001          # 24-bit raw → μV


def parse_emg_frame(data: bytes) -> list[float]:
    vals = []
    for ch in range(8):
        raw = int.from_bytes(data[5 + ch * 3: 8 + ch * 3], "big", signed=True)
        vals.append(raw * EMG_SCALE)
    return vals


def read_emg_frames(ser, buf: bytearray) -> list[list[float]]:
    chunk = ser.read(ser.in_waiting or 1)
    if chunk:
        buf.extend(chunk)
    out = []
    while True:
        idx = buf.find(FRAME_HEADER)
        if idx < 0:
            if len(buf) > 3:
                del buf[:len(buf) - 3]
            break
        if idx > 0:
            del buf[:idx]
        if len(buf) < 4:
            break
        marker = buf[3:4]
        if marker not in (EMG_MARKER, IMU_MARKER):
            del buf[:1]
            continue
        flen = EMG_FRAME_LEN if marker == EMG_MARKER else IMU_FRAME_LEN
        if len(buf) < flen:
            break
        frame = bytes(buf[:flen])
        del buf[:flen]
        if marker == EMG_MARKER:
            out.append(parse_emg_frame(frame))
    return out


def main():
    ap = argparse.ArgumentParser(description="腕带 EMG → 阈值 → Nano 震动 闭环（低阈值+自动记录+防抖）")
    ap.add_argument("--emg-port", default="COM4", help="唯理腕带(EMG)串口，默认 COM4")
    ap.add_argument("--nano-port", default="COM5", help="Nano(震动)串口，默认 COM5")
    ap.add_argument("--baseline-s", type=float, default=3.0, help="静息基线标定时长(秒)")
    ap.add_argument("--window-frames", type=int, default=12, help="峰值包络窗口帧数(默认12，比v1的8更稳)")
    ap.add_argument("--lo", type=float, default=1.4, help="弱档 ratio 阈值(峰值包络/静息峰值)")
    ap.add_argument("--mid", type=float, default=1.8, help="中档 ratio 阈值")
    ap.add_argument("--hi", type=float, default=2.5, help="强档 ratio 阈值")
    ap.add_argument("--hyst", type=float, default=0.8, help="迟滞系数：降档阈值=升档阈值×hyst，默认0.8")
    ap.add_argument("--min-uv", type=float, default=25.0, help="绝对峰值下限(μV)，低于此一律不震")
    ap.add_argument("--min-base-uv", type=float, default=12.0, help="有效通道基线峰值下限(μV)，低于此视为悬空/接触不良")
    ap.add_argument("--max-base-uv", type=float, default=60.0, help="有效通道基线峰值上限(μV)，高于此视为漂移坏通道")
    ap.add_argument("--smooth-ms", type=float, default=150.0, help="EMA 平滑时间常数(ms)，默认150")
    ap.add_argument("--confirm-ms", type=float, default=40.0, help="升档确认时长(ms)")
    ap.add_argument("--release-ms", type=float, default=250.0, help="降档确认时长(ms)，默认250")
    ap.add_argument("--min-hold-ms", type=float, default=300.0, help="每档最短保持时长(ms)，默认300")
    ap.add_argument("--manual", action="store_true", help="手动模式：键盘 0/1/2/3 直接发命令")
    args = ap.parse_args()

    # ── 记录文件 ──
    out_dir = Path(__file__).resolve().parent / "data" / "vib_log"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"vib_{tag}.csv"
    evt_path = out_dir / f"vib_{tag}_events.csv"
    base_path = out_dir / f"vib_{tag}_baseline.txt"
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_w = csv.writer(csv_file)
    csv_w.writerow(["t", "emg_peak_uv", "ratio", "ratio_raw", "desired", "level",
                    "ch0", "ch1", "ch2", "ch3", "ch4", "ch5", "ch6", "ch7"])
    csv_file.flush()
    evt_file = open(evt_path, "w", newline="", encoding="utf-8")
    evt_w = csv.writer(evt_file)
    evt_w.writerow(["t", "cmd"])
    evt_file.flush()
    print(f"[记录] 时间序列 → {csv_path}")
    print(f"[记录] 命令事件 → {evt_path}")

    t0 = time.perf_counter()          # 全局时间基准

    # ── 打开两个串口 ──
    print(f"[串口] 腕带 EMG: {args.emg_port} @921600")
    ser_emg = serial.Serial(args.emg_port, 921600, timeout=0.005)
    ser_emg.reset_input_buffer()

    print(f"[串口] Nano 震动: {args.nano_port} @250000")
    ser_nano = serial.Serial(args.nano_port, 250000, timeout=0.1)
    time.sleep(0.2)

    def send(cmd: str):
        try:
            ser_nano.write(cmd.encode("ascii"))
            evt_w.writerow([f"{time.perf_counter() - t0:.4f}", cmd])
            evt_file.flush()
        except Exception as e:
            print(f"[串口] 发命令失败: {e}")

    # ── 手动模式 ──
    if args.manual:
        print("\n手动模式：输入 0=关 1=弱 2=中 3=强，回车发送；q 退出")
        try:
            import msvcrt
        except ImportError:
            msvcrt = None
        while True:
            if msvcrt is not None:
                if msvcrt.kbhit():
                    c = msvcrt.getch().decode("ascii", "ignore").lower()
                    if c == "q":
                        break
                    if c in "0123":
                        send(c)
                        print(f"  -> 发送 '{c}'")
            else:
                c = input("> ").strip().lower()
                if c == "q":
                    break
                if c in "0123":
                    send(c)
        send("0")
        csv_file.close()
        evt_file.close()
        print("已退出，马达关闭")
        return

    # ── 基线标定 ──
    print(f"\n[标定] 请放松手腕、别用力，静坐 {args.baseline_s:.0f}s 采 EMG 基线...")
    buf = bytearray()
    frames: list[list[float]] = []
    t_b = time.time()
    while time.time() - t_b < args.baseline_s:
        frames.extend(read_emg_frames(ser_emg, buf))
        time.sleep(0.005)
    if len(frames) < 20:
        print("[错误] 标定期收到的 EMG 帧太少，请检查腕带是否连在 --emg-port 上")
        send("0")
        csv_file.close()
        evt_file.close()
        return
    arr = np.array(frames)
    base_rms = np.sqrt(np.mean(arr ** 2, axis=0))
    base_peak = np.max(np.abs(arr), axis=0)
    valid_ch = np.where((base_peak >= args.min_base_uv) & (base_peak <= args.max_base_uv))[0]
    if len(valid_ch) < 1:
        print(f"[错误] 没有有效通道（基线峰值须在 {args.min_base_uv}~{args.max_base_uv}μV 之间）")
        print("       当前各通道基线峰值: " + " ".join(f"ch{i}={v:.1f}" for i, v in enumerate(base_peak)))
        print("       提示：悬空/没贴紧的电极基线会异常低或异常高，请检查佩戴后重跑")
        send("0")
        csv_file.close()
        evt_file.close()
        return
    print(f"[标定] 收到 {len(frames)} 帧")
    print(f"[标定] 静息 RMS(μV)  = " + " ".join(f"{v:.1f}" for v in base_rms))
    print(f"[标定] 静息峰值(μV)  = " + " ".join(f"{v:.1f}" for v in base_peak))
    print(f"[标定] 有效通道 = " + ", ".join(f"ch{i}" for i in valid_ch) + "（已排除悬空/漂移通道）")
    print(f"[标定] 升档阈值 弱>{args.lo} 中>{args.mid} 强>{args.hi}；"
          f"降档阈值 ×{args.hyst}；绝对峰值下限 {args.min_uv}μV")

    # 写基线文件
    with open(base_path, "w", encoding="utf-8") as bf:
        bf.write(f"tag={tag}\n")
        bf.write(f"baseline_s={args.baseline_s}\n")
        bf.write(f"frames={len(frames)}\n")
        bf.write(f"base_rms_uv={' '.join(f'{v:.2f}' for v in base_rms)}\n")
        bf.write(f"base_peak_uv={' '.join(f'{v:.2f}' for v in base_peak)}\n")
        bf.write(f"valid_ch={' '.join(str(i) for i in valid_ch)}\n")
        bf.write(f"lo={args.lo} mid={args.mid} hi={args.hi} hyst={args.hyst} min_uv={args.min_uv}\n")
        bf.write(f"window_frames={args.window_frames} smooth_ms={args.smooth_ms} "
                 f"confirm_ms={args.confirm_ms} release_ms={args.release_ms} "
                 f"min_hold_ms={args.min_hold_ms}\n")
    print(f"[记录] 标定基线 → {base_path}\n")

    # ── 实时闭环（峰值包络 + EMA平滑 + 迟滞 + 最短保持 + 记录）──
    window: deque = deque(maxlen=args.window_frames)
    cur_level = 0
    pending = 0
    pending_since = time.perf_counter()
    last_change = time.perf_counter()
    last_sent = -1
    last_print = 0.0
    last_csv = 0.0
    last_loop = time.perf_counter()
    ema_strength = None

    # 稳定性统计
    switch_count = 0
    dwell = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    level_since = time.perf_counter()
    print("运行中：用力/放松，观察 EMG 与震动档位。Ctrl+C 退出。\n")

    def apply(level: int):
        nonlocal last_sent
        if level != last_sent:
            send(str(level))
            last_sent = level

    def apply_level(new_level: int, now: float):
        """切换 cur_level 到 new_level，并更新停留/切换统计。"""
        nonlocal cur_level, switch_count, level_since, last_change
        if new_level == cur_level:
            return
        dwell[cur_level] += now - level_since
        cur_level = new_level
        level_since = now
        last_change = now
        switch_count += 1

    confirm_s = args.confirm_ms / 1000.0
    release_s = args.release_ms / 1000.0
    min_hold_s = args.min_hold_ms / 1000.0
    smooth_s = args.smooth_ms / 1000.0

    def level_from(strength, lo, mid, hi):
        if strength >= hi:
            return 3
        if strength >= mid:
            return 2
        if strength >= lo:
            return 1
        return 0

    try:
        while True:
            for f in read_emg_frames(ser_emg, buf):
                window.append(f)
            if len(window) < max(5, args.window_frames // 2):
                continue

            w = np.array(window)
            rms_all = np.sqrt(np.mean(w ** 2, axis=0))
            peak_all = np.max(np.abs(w), axis=0)

            rms = rms_all[valid_ch]
            peak = peak_all[valid_ch]

            ratio_rms = rms / (base_rms[valid_ch] + 1e-3)
            ratio_peak = peak / (base_peak[valid_ch] + 1e-3)
            ratio = np.maximum(ratio_rms, ratio_peak)
            strength = float(np.max(ratio))
            emg_peak = float(np.max(peak))

            now = time.perf_counter()
            dt = max(1e-4, now - last_loop)
            last_loop = now

            # ① EMA 平滑
            if ema_strength is None:
                ema_strength = strength
            else:
                alpha = dt / (dt + smooth_s)
                ema_strength += alpha * (strength - ema_strength)
            s_smooth = float(ema_strength)

            # ② 迟滞：升档用正阈值，降档用 ×hyst
            if emg_peak < args.min_uv:
                desired = 0
            else:
                up = level_from(s_smooth, args.lo, args.mid, args.hi)
                dn = level_from(s_smooth, args.lo * args.hyst,
                                args.mid * args.hyst, args.hi * args.hyst)
                if up > cur_level:
                    desired = up
                elif dn < cur_level:
                    desired = dn
                else:
                    desired = cur_level

            # ③/④ 确认时长 + 最短保持
            if desired == cur_level:
                pending = desired
                pending_since = now
            else:
                if desired != pending:
                    pending = desired
                    pending_since = now
                need = confirm_s if pending > cur_level else release_s
                if (now - pending_since) >= need and (now - last_change) >= min_hold_s:
                    apply_level(pending, now)

            apply(cur_level)

            # 时间序列记录（20Hz）
            if now - last_csv >= 0.05:
                last_csv = now
                csv_w.writerow([f"{now - t0:.4f}", f"{emg_peak:.2f}", f"{s_smooth:.3f}",
                                f"{strength:.3f}", desired, cur_level]
                               + [f"{v:.1f}" for v in peak_all])
                csv_file.flush()

            if now - last_print >= 0.2:
                bar = "#" * min(30, int(s_smooth * 10))
                lvl_txt = {0: "关", 1: "弱", 2: "中", 3: "强"}[cur_level]
                print(f"\r峰值={emg_peak:6.1f}μV  ratio={s_smooth:5.2f}  "
                      f"目标={desired} 震动=[{lvl_txt}] {bar:<30}",
                      end="", flush=True)
                last_print = now
    except KeyboardInterrupt:
        pass
    finally:
        send("0")
        now_end = time.perf_counter()
        dwell[cur_level] += now_end - level_since
        csv_file.close()
        evt_file.close()
        print("\n已退出，马达关闭")

        # ── 稳定性报告 ──
        total = now_end - t0
        print("\n===== 稳定性报告 =====")
        print(f"运行时长：{total:.1f}s")
        print(f"档位切换次数：{switch_count} 次（{switch_count / max(total, 1e-3):.2f} 次/秒）")
        for lv, name in {0: "关", 1: "弱", 2: "中", 3: "强"}.items():
            pct = dwell[lv] / max(total, 1e-3) * 100
            print(f"  档{lv}({name})：累计 {dwell[lv]:.1f}s（{pct:.0f}%）")
        verdict = ("稳定 ✓（切换频率低，等级可区分）" if switch_count / max(total, 1e-3) < 0.5
                   else "仍偏抖（可继续调大 --smooth-ms / --min-hold-ms / --release-ms）")
        print(f"判定：{verdict}")
        print(f"[记录] 已保存：{csv_path}")
        print(f"[记录] 已保存：{evt_path}")


if __name__ == "__main__":
    main()
