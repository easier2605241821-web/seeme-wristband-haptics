#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real-time Level 2 ok/remind reminder.

Runtime input: Weili wristband EMG 8ch + IMU 6d.
Runtime output: Nano vibration command '0' or '3'.

The model is trained from Level 2 sessions where FSR provides labels, but FSR is
not needed at runtime.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import serial


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "03_推理" / "models" / "l2_reminder_s03_s04.json"
DEFAULT_LOG_DIR = ROOT / "03_推理" / "results" / "l2_reminder"

FRAME_HEADER = b"\xD2\xD2\xD2"
EMG_MARKER = b"\xAA"
IMU_MARKER = b"\xBB"
EMG_FRAME_LEN = 29
IMU_FRAME_LEN = 29
EMG_SCALE = 0.001
GYRO_SCALE = 0.0012
ACC_SCALE = 0.0005978


def parse_emg_frame(data: bytes) -> np.ndarray:
    vals = []
    for ch in range(8):
        offset = 5 + ch * 3
        raw = int.from_bytes(data[offset:offset + 3], "big", signed=True)
        vals.append(raw * EMG_SCALE)
    return np.asarray(vals, dtype=np.float32)


def parse_imu_frame(data: bytes) -> np.ndarray:
    vals = []
    for ch in range(6):
        offset = 7 + ch * 2
        raw = int.from_bytes(data[offset:offset + 2], "big", signed=True)
        vals.append(raw)
    gyro = [v * GYRO_SCALE for v in vals[:3]]
    acc = [v * ACC_SCALE for v in vals[3:]]
    return np.asarray([acc[0], acc[1], acc[2], gyro[0], gyro[1], gyro[2]], dtype=np.float32)


def read_frames(ser: serial.Serial, buf: bytearray) -> tuple[list[tuple[float, np.ndarray]], list[tuple[float, np.ndarray]]]:
    chunk = ser.read(ser.in_waiting or 1)
    if chunk:
        buf.extend(chunk)

    emg_out: list[tuple[float, np.ndarray]] = []
    imu_out: list[tuple[float, np.ndarray]] = []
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
        now = time.perf_counter()
        if marker == EMG_MARKER:
            emg_out.append((now, parse_emg_frame(frame)))
        else:
            imu_out.append((now, parse_imu_frame(frame)))
    return emg_out, imu_out


def safe_pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if x.size else 0.0


def extract_feature(
    emg_samples: deque[tuple[float, np.ndarray]],
    imu_samples: deque[tuple[float, np.ndarray]],
    start: float,
    end: float,
    emg_base: np.ndarray,
    g0: float,
) -> np.ndarray | None:
    emg = np.asarray([v for t, v in emg_samples if start <= t < end], dtype=np.float32)
    imu = np.asarray([v for t, v in imu_samples if start <= t < end], dtype=np.float32)
    if len(emg) < 20 or len(imu) < 8:
        return None

    ec = emg - emg_base
    abs_ec = np.abs(ec)
    feats: list[float] = []

    rms = np.sqrt(np.mean(ec ** 2, axis=0))
    feats.extend(rms.tolist())
    feats.extend(np.mean(abs_ec, axis=0).tolist())
    feats.extend(np.percentile(abs_ec, 90, axis=0).tolist())
    feats.extend(np.max(abs_ec, axis=0).tolist())
    feats.append(float(np.max(rms)))
    feats.append(float(np.sum(rms)))

    acc = imu[:, :3]
    gyro = imu[:, 3:]
    acc_mag = np.linalg.norm(acc, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)
    adyn = np.abs(acc_mag - g0)
    for vec in (adyn, gyro_mag):
        feats.extend([
            float(np.mean(vec)),
            safe_pct(vec, 90),
            float(np.max(vec)) if vec.size else 0.0,
            float(np.std(vec)),
        ])
    feats.extend(np.std(acc, axis=0).tolist())
    feats.extend(np.std(gyro, axis=0).tolist())
    return np.asarray(feats, dtype=np.float32)


def softmax_prob(model: dict, feat: np.ndarray) -> tuple[str, float]:
    mean = np.asarray(model["standardize_mean"], dtype=np.float64)
    std = np.asarray(model["standardize_std"], dtype=np.float64)
    weights = np.asarray(model["weights"], dtype=np.float64)
    classes = list(model["classes"])
    z = (feat.astype(np.float64) - mean) / std
    xb = np.concatenate([z, np.ones(1, dtype=np.float64)])
    logits = xb @ weights
    logits -= np.max(logits)
    exp = np.exp(logits)
    prob = exp / np.sum(exp)
    remind_idx = classes.index(model.get("remind_class", "remind"))
    return classes[int(np.argmax(prob))], float(prob[remind_idx])


def prune_samples(samples: deque[tuple[float, np.ndarray]], cutoff: float) -> None:
    while samples and samples[0][0] < cutoff:
        samples.popleft()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Level 2 real-time ok/remind reminder")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--emg-port", default="COM4")
    ap.add_argument("--nano-port", default="COM5")
    ap.add_argument("--baseline-s", type=float, default=3.0)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--runtime-stride-s", type=float, default=None)
    ap.add_argument("--confirm-windows", type=int, default=None)
    ap.add_argument("--release-windows", type=int, default=None)
    ap.add_argument("--refresh-s", type=float, default=1.0, help="resend active vibration before Nano watchdog expires")
    ap.add_argument("--no-vibration", action="store_true", help="print predictions without opening Nano")
    args = ap.parse_args()

    model_path = Path(args.model)
    with open(model_path, "r", encoding="utf-8") as f:
        model = json.load(f)

    window_s = float(model.get("window_s", 1.0))
    stride_s = float(args.runtime_stride_s or model.get("runtime_stride_s", 0.25))
    threshold = float(args.threshold if args.threshold is not None else model.get("reminder_threshold", 0.55))
    confirm_windows = int(args.confirm_windows if args.confirm_windows is not None else model.get("confirm_windows", 2))
    release_windows = int(args.release_windows if args.release_windows is not None else model.get("release_windows", 1))

    print("=" * 64)
    print("SeeMe Level 2 Real-time Reminder")
    print("=" * 64)
    print(f"Model: {model_path}")
    print(f"Train sessions: {' '.join(model.get('train_sessions', []))}")
    print(f"Window/stride: {window_s:.2f}s / {stride_s:.2f}s")
    print(f"Threshold: p(remind)>={threshold:.2f}, confirm={confirm_windows}, release={release_windows}")
    print(f"EMG+IMU port: {args.emg_port} @921600")
    print(f"Nano port: {args.nano_port} @250000")
    print("")

    ser_emg = serial.Serial(args.emg_port, 921600, timeout=0.005)
    ser_emg.reset_input_buffer()
    ser_nano = None
    if not args.no_vibration:
        ser_nano = serial.Serial(args.nano_port, 250000, timeout=0.02)
        time.sleep(0.2)
        ser_nano.reset_input_buffer()

    def send(level: int, force: bool = False) -> None:
        nonlocal last_sent_level, last_sent_time
        if ser_nano is None:
            return
        now = time.perf_counter()
        if force or level != last_sent_level or (level > 0 and now - last_sent_time >= args.refresh_s):
            ser_nano.write(str(level).encode("ascii"))
            last_sent_level = level
            last_sent_time = now

    log_dir = DEFAULT_LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"l2_reminder_{tag}.csv"
    log_file = open(log_path, "w", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    log.writerow(["t_s", "p_remind", "pred", "state", "out_level", "emg_n", "imu_n"])
    print(f"Log: {log_path}")

    buf = bytearray()
    emg_samples: deque[tuple[float, np.ndarray]] = deque()
    imu_samples: deque[tuple[float, np.ndarray]] = deque()
    last_sent_level = 0
    last_sent_time = 0.0
    last_nano_flush = 0.0

    print(f"\n[baseline] 放松手腕 {args.baseline_s:.0f}s，不要用力...")
    t_base_start = time.perf_counter()
    while time.perf_counter() - t_base_start < args.baseline_s:
        emg_frames, imu_frames = read_frames(ser_emg, buf)
        emg_samples.extend(emg_frames)
        imu_samples.extend(imu_frames)
        time.sleep(0.003)

    if len(emg_samples) < 50 or len(imu_samples) < 20:
        print("[error] baseline frames too few; check COM port / wristband power.")
        send(0, force=True)
        return

    emg_base = np.median(np.asarray([v for _, v in emg_samples]), axis=0).astype(np.float32)
    acc_mag = np.linalg.norm(np.asarray([v[:3] for _, v in imu_samples]), axis=1)
    g0 = float(np.median(acc_mag))
    print(f"[baseline] EMG median = {' '.join(f'{v:.1f}' for v in emg_base)}")
    print(f"[baseline] g0 = {g0:.3f} m/s^2")
    print("\nRunning. Ctrl+C to stop.\n")

    ok_streak = 0
    remind_streak = 0
    state = "ok"
    out_level = 0
    t0 = time.perf_counter()
    next_eval = t0 + window_s
    last_print = 0.0

    try:
        while True:
            emg_frames, imu_frames = read_frames(ser_emg, buf)
            emg_samples.extend(emg_frames)
            imu_samples.extend(imu_frames)
            now = time.perf_counter()
            prune_samples(emg_samples, now - max(3.0, window_s * 3))
            prune_samples(imu_samples, now - max(3.0, window_s * 3))
            if ser_nano is not None and now - last_nano_flush > 2.0:
                # Nano streams FSR CSV; avoid letting the PC input buffer grow forever.
                try:
                    ser_nano.reset_input_buffer()
                except serial.SerialException:
                    pass
                last_nano_flush = now

            if now >= next_eval:
                start = now - window_s
                feat = extract_feature(emg_samples, imu_samples, start, now, emg_base, g0)
                if feat is not None:
                    pred, p_remind = softmax_prob(model, feat)
                    is_remind = p_remind >= threshold
                    if is_remind:
                        remind_streak += 1
                        ok_streak = 0
                    else:
                        ok_streak += 1
                        remind_streak = 0

                    if state == "ok" and remind_streak >= confirm_windows:
                        state = "remind"
                    elif state == "remind" and ok_streak >= release_windows:
                        state = "ok"

                    out_level = 3 if state == "remind" else 0
                    send(out_level)
                    elapsed = now - t0
                    log.writerow([
                        f"{elapsed:.3f}", f"{p_remind:.4f}", pred, state, out_level,
                        len(emg_samples), len(imu_samples),
                    ])
                    if elapsed - last_print >= 0.25:
                        label = "提醒" if state == "remind" else "安静"
                        print(f"\rp(remind)={p_remind:.2f} pred={pred:<6} state={label:<2} vib={out_level}", end="", flush=True)
                        last_print = elapsed
                next_eval += stride_s
                if next_eval < now - stride_s:
                    next_eval = now + stride_s

            time.sleep(0.002)

    except KeyboardInterrupt:
        print("\n[exit] Ctrl+C")
    finally:
        try:
            send(0, force=True)
        except Exception:
            pass
        ser_emg.close()
        if ser_nano is not None:
            ser_nano.close()
        log_file.close()
        print("Motor off. Log saved.")


if __name__ == "__main__":
    main()
