#!/usr/bin/env python3
"""双串口同步采集：唯理 EMG 腕带 + Arduino FSR 力传感器（固件 v2）

【数据流原则】本脚本只做一件事——把硬件原生数据**原封不动**落盘，
不做任何信号处理（不减直流、不做四元数、不重采样、不标定、不做 baseline）。
所有处理（减直流 + Madgwick + baseline + 对齐 + 上采样 1000Hz）交给
02_处理/convert_to_forceband.py。

【时间轴原则（P0）】★ 不做时间轴重建、不假设任何固定采样率 ★
  - host 时钟：统一用 time.perf_counter()（同一进程、同一台电脑的单调时钟），
    作为两个设备的共同时间基准。
  - 每个样本的「真实时间」= host 接收到该帧的 perf_counter 时刻（相对 t0）。
    EMG 与 IMU 各自的实际采样率是硬件固有行为，**不由本脚本假设或写死**，
    由 02_处理/sync_check.py 依据 host 时间戳自动实测（median 间隔倒数）。
  - rx_idx = host 侧接收序号（第 N 个解析成功的帧，非 device packet ID）。
  - sn = 硬件第 5 字节 device packet SN（0x00–0xFF 循环），用于精确丢包检测。

同时读取两个串口：
  - CP2102（唯理腕带）：921600 波特率，二进制协议，EMG 8ch + IMU 6 轴，
      EMG 与 IMU 交织在同一字节流，靠 marker 区分（0xAA=EMG / 0xBB=IMU）。
  - Arduino Nano（FSR 力传感器）：250000 波特率，文本 CSV "t_ms,v0..v7"（固件 v2）。

输出（保存在 data/calibration/ 下，供下游消费）：
  {name}_raw.hdf5
    weili/emg/
      ts        (N,) float64   host perf_counter 接收时间（相对 t0，秒）——EMG 帧时间戳
      host_ts   (N,) float64   host 墙上时钟 time.time()（Unix epoch 秒）——绝对时间戳
      rx_idx    (N,) uint32    host 侧接收序号
      sn        (N,) uint8     硬件 device packet SN
      data      (N,8) float32  原始 μV（不减直流）
      raw       (N,29) uint8   原始 29 字节帧（含 D2D2D2+marker+SN+载荷，可随时重新解析）
    weili/imu/
      ts        (M,) float64   host 接收时间（相对 t0，秒）——IMU 帧时间戳
      host_ts   (M,) float64   host 墙上时钟（Unix epoch 秒）——绝对时间戳
      rx_idx    (M,) uint32
      sn        (M,) uint8
      data      (M,6) float32  [ax,ay,az,gx,gy,gz] 原始（acc 前 3、gyro 后 3）
      raw       (M,29) uint8   原始 29 字节帧（可随时重新解析）
  {name}_force.csv
    device_ms, host_s, a0..a7
    ← device_ms 固件 t_ms；host_s perf_counter 相对 t0；a0..a7 ADC 原始值

【时间戳三要素】设备协议帧里没有设备侧时钟（仅 header+marker+SN+载荷），
  因此「EMG 时间戳」「IMU 时间戳」均为 host 逐帧接收时间（weili/emg/ts、weili/imu/ts），
  「host 时间戳」= 同帧墙上时钟 host_ts（Unix epoch）。二者在同一刻采样，可互相换算。

引脚→手指映射（右手掌从右往左）：A0=小指, A1=无名指, A2=中指, A3=食指, A4=拇指
  此映射的通道重排（→ thumb..pinky）在 convert_to_forceband.py 里完成，本脚本不碰。

用法：
  python collect_sync.py --name session_01 --duration 25
  python collect_sync.py --name session_01 --duration 25 --emg-port COM4 --force-port COM5
  python collect_sync.py --name static_test --duration 60 --no-force   # 仅 EMG+IMU（静止/动作验证）
  python collect_sync.py --list-ports
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import serial
import serial.tools.list_ports

# ═══════════════════════════════════════════════════════════════════
# 硬件协议常量（波特率 / 帧格式 / 换算系数，与采样率无关）
# ═══════════════════════════════════════════════════════════════════

EMG_BAUD = 921600
FORCE_BAUD = 250000          # 固件 v2（16MHz 下 UBRR=3 零误差）
FRAME_HEADER = b"\xD2\xD2\xD2"
EMG_MARKER = b"\xAA"
IMU_MARKER = b"\xBB"
EMG_FRAME_LEN = 29          # 4(header)+1(marker)+8ch×3bytes
IMU_FRAME_LEN = 29          # 4(header)+1(marker)+6ch×2bytes+padding
EMG_SCALE = 0.001           # 24-bit raw → μV
GYRO_SCALE = 0.0012         # 16-bit raw → rad/s
ACC_SCALE = 0.0005978       # 16-bit raw → m/s²

# ═══════════════════════════════════════════════════════════════════
# 节拍提示（sync_test 同步验证协议 v4，纯 UI，不碰数据/时间轴/采样率）
#   「静止5s → 突然最大握拳1s → 保持最大力2s → 完全释放5s」循环（13s/次）；
#   仅当 --beat 时在相位切换处蜂鸣+打印。
# ═══════════════════════════════════════════════════════════════════

BEAT_REST = 5.0     # 静止（手放松，别按）
BEAT_GRIP = 1.0     # 突然最大握拳（快速用力按压 FSR）
BEAT_HOLD = 2.0     # 保持最大力（维持按压）
BEAT_RELAX = 5.0    # 完全释放（松开手）
BEAT_CYCLE = BEAT_REST + BEAT_GRIP + BEAT_HOLD + BEAT_RELAX  # 13s/循环

# ═══════════════════════════════════════════════════════════════════
# pilot 节拍提示（pilot采集protocol.md：P0静息30s → P1单指10trials → P2握力5trials）
#   纯 UI，不碰数据/时间轴/采样率；仅当 --pilot 时启用。
#   P1 单指：5 指轮换两轮，每 trial 5s（按2s→保持1s→放2s）
#   P2 握力：5 trials，每 trial 6s（握3s→松3s）
#   总时长 = 30 + 10*5 + 5*6 = 110s
# ═══════════════════════════════════════════════════════════════════
PILOT_REST = 30.0                    # P0 静息 baseline
PILOT_FINGERS = ["拇指", "食指", "中指", "无名指", "小指"]   # 轮换两轮 = 10 trials
PILOT_SINGLE_TRIAL = 5.0             # 单指每 trial 5s
PILOT_SINGLE_N = 10                  # 单指 trial 总数
PILOT_GRIP_N = 5                     # 握力 trial 数
PILOT_GRIP_CYCLE = 6.0               # 握力每 trial 6s（握3s→松3s）
PILOT_TOTAL = PILOT_REST + PILOT_SINGLE_N * PILOT_SINGLE_TRIAL + PILOT_GRIP_N * PILOT_GRIP_CYCLE

# ═══════════════════════════════════════════════════════════════════
# B 阶段节拍提示（B阶段方案 §3.3，~180s；纯 UI，不碰数据/时间轴/采样率）
#   目标：覆盖「唯理腕带 EMG/IMU 输入空间」+「FSR force label 分布」，让 adapter
#   学习跨设备映射，**不训练人体精准力度控制**，因此不定义也无法稳定复现的
#   固定百分比力度等级，只引导「轻压→中等→最大舒适→缓慢释放」连续自然变化。
#   S0 静息15s → S1 五指独立自然力度(5指×3次×8s=120s, 每指连续渐变往返)
#   → S2 全手握力(4次×6s=24s) → S3 静息尾15s → 余量(放松/补采)~6s；仅当 --bstage 时启用。
#   【节奏说明】S1 每指只 2 个提示（加压5s→释放3s），换指时蜂鸣+大字喊「换【某指】」，
#   给足反应时间，不切碎成多段短提示（避免「跟不上指令」）；力度连续渐变，不套固定档位。
# ═══════════════════════════════════════════════════════════════════
BSTAGE_REST = 15.0                # S0 静息 baseline
BSTAGE_FINGERS = ["拇指", "食指", "中指", "无名指", "小指"]   # S1 五指顺序，轮换 3 轮
BSTAGE_S1_ROUNDS = 3              # S1 每指重复 3 次（轮换 3 轮，提高输入空间覆盖）
BSTAGE_S1_TRIAL = 8.0             # S1 每指每次 8s（一个完整自然力往返）
BSTAGE_S1_RAMP = 5.0              # S1 加压阶段 5s（轻压→中等→最大舒适，连续渐变）
BSTAGE_S1_N = BSTAGE_S1_ROUNDS * len(BSTAGE_FINGERS)   # S1 共 15 次（5指×3轮）
BSTAGE_S2_N = 4                   # S2 全手握力 4 次
BSTAGE_S2_CYCLE = 6.0             # S2 每握 6s
BSTAGE_S2_GRIP = 2.0              # S2 握紧 2s
BSTAGE_S2_HOLD = 2.0              # S2 保持 2s（放松 = 剩余 2s）
BSTAGE_S3 = 15.0                  # S3 静息结尾
BSTAGE_CORE = (BSTAGE_REST + BSTAGE_S1_N * BSTAGE_S1_TRIAL
               + BSTAGE_S2_N * BSTAGE_S2_CYCLE + BSTAGE_S3)   # 15+120+24+15 = 174s 核心动作

# ═══════════════════════════════════════════════════════════════════
# Level 2 小数据协议（化妆力度状态：轻/正常/过重）
#   目标不是 ForceBand 迁移，也不是预测绝对牛顿；目标是用 EMG+IMU 学习
#   task-specific 的 force state。FSR A0-A4 作为相对标签，A5-A7 只记录不做标签。
#   协议覆盖：
#     S0 静息 → S1 五指单指轻/正常/重 → S2 化妆捏持轻/正常/重
#     → S3 打粉轻/正常/重/快 → S4 负样本（甩手/抬腕/屈腕等不该触发）
# ═══════════════════════════════════════════════════════════════════
L2_FINGER_CH = {"小指": "A0", "无名指": "A1", "中指": "A2", "食指": "A3", "拇指": "A4"}
L2_LEVELS = ["轻", "正常", "重"]
L2_LEVEL_HINT = {
    "轻": "目标 +80~200 ADC，刚明显接触，不要压到底",
    "正常": "目标 +250~450 ADC，日常舒适力度",
    "重": "目标 +500~650 ADC，明显用力但避免超过 680 饱和",
}
L2_SINGLE_FINGERS = ["拇指", "食指", "中指", "无名指", "小指"]
L2_PINCH_TASKS = [
    ("拇指+食指捏工具", "A4+A3"),
    ("拇指+中指捏工具", "A4+A2"),
    ("拇指+食指+中指三指捏", "A4+A3+A2"),
]
L2_TAP_TASKS = [
    ("轻拍粉扑", "轻"),
    ("正常拍粉扑", "正常"),
    ("重拍粉扑", "重"),
    ("快速连续拍", "快"),
]
L2_NEGATIVE_TASKS = ["自然悬放", "轻甩手", "抬腕", "屈腕", "张手", "旋腕"]
L2_INITIAL_REST_SEC = 20.0
L2_PREP_SEC = 3.0
L2_SINGLE_SEC = 4.0
L2_PINCH_SEC = 4.0
L2_TAP_SEC = 6.0
L2_NEGATIVE_SEC = 8.0
L2_FINAL_REST_SEC = 15.0
L2_BASELINE_SEC = 15.0
L2_DISPLAY_CHANNELS = [("A0小", 0), ("A1无", 1), ("A2中", 2), ("A3食", 3), ("A4拇", 4)]


def _build_l2_schedule() -> list[dict]:
    rows: list[dict] = []
    t = 0.0

    def add(duration: float, phase: str, task: str, target: str = "",
            force_level: str = "", expected_fsr: str = "", active: int = 1,
            note: str = ""):
        nonlocal t
        rows.append({
            "start_s": t,
            "end_s": t + duration,
            "phase": phase,
            "task": task,
            "target": target,
            "force_level": force_level,
            "expected_fsr": expected_fsr,
            "active": active,
            "note": note,
        })
        t += duration

    def prep(next_task: str, target: str = "", force_level: str = "",
             expected_fsr: str = "", note: str = ""):
        add(L2_PREP_SEC, "prep_next_trial", "准备下一段", target, force_level, expected_fsr,
            0, note or f"下一段：{next_task}，先完全松开并找准目标力度")

    add(L2_INITIAL_REST_SEC, "S0_rest", "静息 baseline", active=0, note="手腕放松平放，五指不要用力")

    for rep in range(3):
        for finger in L2_SINGLE_FINGERS:
            for level in L2_LEVELS:
                prep("单指按压", finger, level, L2_FINGER_CH[finger],
                     f"下一段只按{finger}，力度={level}")
                add(L2_SINGLE_SEC, "S1_single_finger", "单指按压", finger, level, L2_FINGER_CH[finger],
                    1, f"第{rep + 1}轮：只按{finger}，力度={level}")

    for rep in range(3):
        for task, fsr in L2_PINCH_TASKS:
            for level in L2_LEVELS:
                prep(task, task, level, fsr, f"下一段模拟拿笔/刷具，力度={level}")
                add(L2_PINCH_SEC, "S2_tool_pinch", task, task, level, fsr, 1,
                    f"第{rep + 1}轮：模拟拿笔/刷具，力度={level}")

    for rep in range(3):
        for task, level in L2_TAP_TASKS:
            prep(task, "粉扑/粉刷", level, "IMU+A0-A4", f"下一段{task}")
            add(L2_TAP_SEC, "S3_powder_tap", task, "粉扑/粉刷", level, "IMU+A0-A4", 1,
                f"第{rep + 1}轮：{task}")

    for task in L2_NEGATIVE_TASKS:
        prep(task, task, "负样本", "", f"下一段{task}，自然做，不要刻意用力")
        add(L2_NEGATIVE_SEC, "S4_negative", task, task, "负样本", "", 1,
            "这是不该触发过重提醒的动作")

    add(L2_FINAL_REST_SEC, "S5_rest", "静息结尾", active=0, note="放松不动，作为结尾 baseline")
    return rows


L2_SCHEDULE = _build_l2_schedule()
L2_TOTAL = L2_SCHEDULE[-1]["end_s"]

# ═══════════════════════════════════════════════════════════════════
# Makeup-risk 最小补采协议（P0：化妆按压风险检测）
#   收缩任务：不再覆盖五指泛化，只采「真实化妆按压是否过重」。
#   仍使用已有 phase 名称，确保 02_处理 的 Level2/V2 teacher 管线可直接复用：
#     S2_tool_pinch  = 稳态化妆按压/捏持
#     S3_powder_tap  = 打粉冲击/连续拍
#     S4_negative    = 不应提醒的动作伪影
# ═══════════════════════════════════════════════════════════════════
MR_INITIAL_REST_SEC = 20.0
MR_PREP_SEC = 4.0
MR_PRESS_SEC = 5.0
MR_TAP_SEC = 7.0
MR_NEGATIVE_SEC = 8.0
MR_FINAL_REST_SEC = 15.0
MR_BASELINE_SEC = 15.0
MR_LEVELS = ["轻", "正常", "重"]
MR_PRESS_TASKS = [
    ("刷具按压-拇指食指", "A4+A3", "模拟拿刷具/笔状工具，在脸上按压"),
    ("粉扑按压-三指", "A4+A3+A2", "模拟粉扑/海绵，拇指食指中指一起按压"),
]
MR_TAP_TASKS = [
    ("轻拍粉扑", "轻"),
    ("正常拍粉扑", "正常"),
    ("重拍粉扑", "重"),
    ("快速连续拍", "快"),
]
MR_NEGATIVE_TASKS = ["自然悬放", "轻甩手", "抬腕", "旋腕"]


def _build_makeup_risk_schedule() -> list[dict]:
    rows: list[dict] = []
    t = 0.0

    def add(duration: float, phase: str, task: str, target: str = "",
            force_level: str = "", expected_fsr: str = "", active: int = 1,
            note: str = ""):
        nonlocal t
        rows.append({
            "start_s": t,
            "end_s": t + duration,
            "phase": phase,
            "task": task,
            "target": target,
            "force_level": force_level,
            "expected_fsr": expected_fsr,
            "active": active,
            "note": note,
        })
        t += duration

    def prep(target: str, force_level: str = "", expected_fsr: str = "", note: str = ""):
        add(MR_PREP_SEC, "prep_next_trial", "准备下一段", target, force_level, expected_fsr, 0, note)

    add(MR_INITIAL_REST_SEC, "S0_rest", "静息 baseline", active=0,
        note="手腕放松平放，五指不要用力；用于 EMG/IMU/FSR 基线")

    for rep in range(3):
        for task, fsr, note in MR_PRESS_TASKS:
            for level in MR_LEVELS:
                prep(task, level, fsr, f"下一段：{note}，力度={level}")
                add(MR_PRESS_SEC, "S2_tool_pinch", task, task, level, fsr, 1,
                    f"第{rep + 1}轮：{note}，力度={level}")

    for rep in range(2):
        for task, level in MR_TAP_TASKS:
            prep("粉扑/粉刷", level, "IMU+A0-A4", f"下一段：{task}")
            add(MR_TAP_SEC, "S3_powder_tap", task, "粉扑/粉刷", level, "IMU+A0-A4", 1,
                f"第{rep + 1}轮：{task}")

    for task in MR_NEGATIVE_TASKS:
        prep(task, "负样本", "", f"下一段：{task}，自然做，不要刻意用力")
        add(MR_NEGATIVE_SEC, "S4_negative", task, task, "负样本", "", 1,
            "这是不该触发化妆按压风险提醒的动作")

    add(MR_FINAL_REST_SEC, "S5_rest", "静息结尾", active=0, note="放松不动，作为结尾 baseline")
    return rows


MAKEUP_RISK_SCHEDULE = _build_makeup_risk_schedule()
MAKEUP_RISK_TOTAL = MAKEUP_RISK_SCHEDULE[-1]["end_s"]


def _pilot_phase(elapsed: float):
    """按 pilot 协议返回当前 (phase_key, label, freq)。phase_key 变化时才触发提示。"""
    if elapsed < PILOT_REST:
        return ("p0-rest", "🖐 P0 静息：手腕放松平放，手指自然悬空，别用力", 500)
    t1 = elapsed - PILOT_REST
    if t1 < PILOT_SINGLE_N * PILOT_SINGLE_TRIAL:
        trial = int(t1 // PILOT_SINGLE_TRIAL)
        finger = PILOT_FINGERS[trial % len(PILOT_FINGERS)]
        within = t1 - trial * PILOT_SINGLE_TRIAL
        if within < 2.0:
            return (f"p1-{trial}-press", f"👆 单指第{trial+1}次：按【{finger}】", 1400)
        elif within < 3.0:
            return (f"p1-{trial}-hold", f"✊ 保持【{finger}】", 1000)
        else:
            return (f"p1-{trial}-relax", f"🤲 松开【{finger}】，放松", 500)
    t2 = t1 - PILOT_SINGLE_N * PILOT_SINGLE_TRIAL
    if t2 < PILOT_GRIP_N * PILOT_GRIP_CYCLE:
        trial = int(t2 // PILOT_GRIP_CYCLE)
        within = t2 - trial * PILOT_GRIP_CYCLE
        if within < 3.0:
            return (f"p2-{trial}-grip", f"✊ 握力第{trial+1}次：全手握拳", 1600)
        else:
            return (f"p2-{trial}-relax", f"🤲 松开手", 500)
    return ("p-end", "🖐 采集即将结束，放松", 500)


def _bstage_phase(elapsed: float):
    """按 B 阶段 §3.3 返回当前 (phase_key, label, freq)。phase_key 变化时才触发提示。

    协议目标：让 adapter 学习「唯理腕带 EMG/IMU → ForceBand force → FSR」的跨设备映射，
    因此不做固定百分比力度等级（人体无法稳定复现 25/50/75/100%），只引导连续自然力度变化。
    """
    # S0 静息 15s
    if elapsed < BSTAGE_REST:
        return ("b-s0-rest", "🖐 S0 静息：手腕放松平放，手指自然悬空，别用力", 500)

    t = elapsed - BSTAGE_REST

    # S1 五指独立自然力度（5指 × 3轮 = 15 次 × 8s）
    #   每指只 2 个提示：加压5s（轻压→中等→最大舒适连续渐变）→ 释放3s；换指时靠
    #   phase_key 变化自动触发蜂鸣+大字「换【某指】」，给足反应时间。
    if t < BSTAGE_S1_N * BSTAGE_S1_TRIAL:
        trial = int(t // BSTAGE_S1_TRIAL)
        finger = BSTAGE_FINGERS[trial % len(BSTAGE_FINGERS)]   # 轮换 3 轮，每指出现 3 次
        within = t - trial * BSTAGE_S1_TRIAL
        if within < BSTAGE_S1_RAMP:
            return (f"b-s1-{trial}-ramp",
                    f"👆 S1【{finger}】：轻压 → 中等 → 最大舒适（连续渐变，别停）", 1200)
        else:
            return (f"b-s1-{trial}-release", f"🤲 S1【{finger}】：缓慢释放 → 回静止", 600)

    t -= BSTAGE_S1_N * BSTAGE_S1_TRIAL

    # S2 全手握力 4 次 × 6s（自然握紧2s → 保持2s → 放松2s），补充多肌肉协同 EMG pattern
    if t < BSTAGE_S2_N * BSTAGE_S2_CYCLE:
        trial = int(t // BSTAGE_S2_CYCLE)
        within = t - trial * BSTAGE_S2_CYCLE
        if within < BSTAGE_S2_GRIP:
            return (f"b-s2-{trial}-grip", f"✊ S2 握力{trial+1}/4：自然握紧全手", 1400)
        elif within < BSTAGE_S2_GRIP + BSTAGE_S2_HOLD:
            return (f"b-s2-{trial}-hold", f"✊ S2 保持握力（自然舒适力度）", 1200)
        else:
            return (f"b-s2-{trial}-relax", f"🤲 S2 自然放松，松开手", 600)

    t -= BSTAGE_S2_N * BSTAGE_S2_CYCLE

    # S3 静息结尾 15s
    if t < BSTAGE_S3:
        return ("b-s3-rest", "🖐 S3 静息：放松，保持不动（供结尾 baseline）", 500)

    # 余量 ~6s（放松/补采），已超出核心 174s
    return ("b-tail", "🖐 核心动作完成，放松手腕；如需补采可自由换动作，等待结束", 500)


def _l2_phase(elapsed: float):
    """Level 2 小数据协议提示。返回 (phase_key, label, freq)。"""
    for idx, row in enumerate(L2_SCHEDULE):
        if row["start_s"] <= elapsed < row["end_s"]:
            remain = row["end_s"] - elapsed
            if row["active"]:
                if row["phase"] == "S1_single_finger":
                    label = (f"👆 L2 单指：{row['target']}｜{row['force_level']}｜"
                             f"{row['expected_fsr']}｜{L2_LEVEL_HINT.get(row['force_level'], '')}｜剩{remain:.0f}s")
                    freq = 1400 if row["force_level"] == "重" else 1100
                elif row["phase"] == "S2_tool_pinch":
                    label = (f"🖊 L2 捏持：{row['task']}｜{row['force_level']}｜"
                             f"{L2_LEVEL_HINT.get(row['force_level'], '')}｜剩{remain:.0f}s")
                    freq = 1300 if row["force_level"] == "重" else 1000
                elif row["phase"] == "S3_powder_tap":
                    label = f"🥁 L2 打粉：{row['task']}｜剩{remain:.0f}s"
                    freq = 1500 if row["force_level"] in ("重", "快") else 1000
                elif row["phase"] == "S4_negative":
                    label = f"🧪 L2 负样本：{row['task']}｜不要刻意用力｜剩{remain:.0f}s"
                    freq = 800
                else:
                    label = f"🖐 {row['task']}｜剩{remain:.0f}s"
                    freq = 600
            else:
                if row["phase"] == "prep_next_trial":
                    hint = L2_LEVEL_HINT.get(row["force_level"], "")
                    label = (f"⏳ L2 准备：下一段 {row['target']}｜{row['force_level']}｜"
                             f"{hint}｜先完全松开｜剩{remain:.0f}s")
                else:
                    label = f"🤲 L2 放松/静息：{row['task']}｜剩{remain:.0f}s"
                freq = 500
            return (f"l2-{idx}", label, freq)
    return ("l2-end", "🖐 L2 核心动作完成，放松等待结束", 500)


def _makeup_risk_phase(elapsed: float):
    """Makeup-risk 最小补采协议提示。返回 (phase_key, label, freq)。"""
    for idx, row in enumerate(MAKEUP_RISK_SCHEDULE):
        if row["start_s"] <= elapsed < row["end_s"]:
            remain = row["end_s"] - elapsed
            if row["active"]:
                if row["phase"] == "S2_tool_pinch":
                    label = (f"💄 按压风险：{row['task']}｜{row['force_level']}｜"
                             f"{L2_LEVEL_HINT.get(row['force_level'], '')}｜剩{remain:.0f}s")
                    freq = 1400 if row["force_level"] == "重" else 1050
                elif row["phase"] == "S3_powder_tap":
                    label = f"🥁 打粉风险：{row['task']}｜剩{remain:.0f}s"
                    freq = 1500 if row["force_level"] in ("重", "快") else 1000
                elif row["phase"] == "S4_negative":
                    label = f"🧪 误触发负样本：{row['task']}｜不要按压｜剩{remain:.0f}s"
                    freq = 800
                else:
                    label = f"🖐 {row['task']}｜剩{remain:.0f}s"
                    freq = 600
            else:
                if row["phase"] == "prep_next_trial":
                    hint = L2_LEVEL_HINT.get(row["force_level"], "")
                    label = (f"⏳ 准备：下一段 {row['target']}｜{row['force_level']}｜"
                             f"{hint}｜先完全松开｜剩{remain:.0f}s")
                else:
                    label = f"🤲 放松/静息：{row['task']}｜剩{remain:.0f}s"
                freq = 500
            return (f"makeup-risk-{idx}", label, freq)
    return ("makeup-risk-end", "🖐 Makeup-risk 核心动作完成，放松等待结束", 500)


def _l2_adc_level(delta: float) -> str:
    """把相对静息基线的 FSR ADC 增量映射成人能看懂的力度提示。"""
    if delta >= 680:
        return "饱和"
    if delta >= 500:
        return "重"
    if delta >= 250:
        return "正常"
    if delta >= 80:
        return "轻"
    return "静/太轻"


def _format_l2_adc_status(latest_adc: np.ndarray | None, baseline_adc: np.ndarray | None) -> str:
    """每秒状态行的 A0-A4 实时 ADC 显示。"""
    if latest_adc is None:
        return "ADC: 等待 FSR..."

    if baseline_adc is None:
        raw = " ".join(f"{name}:{latest_adc[ch]:.0f}" for name, ch in L2_DISPLAY_CHANNELS)
        return f"ADC原始 {raw}（正在建立静息基线）"

    deltas = latest_adc - baseline_adc
    parts = " ".join(f"{name}:{max(0.0, deltas[ch]):.0f}" for name, ch in L2_DISPLAY_CHANNELS)
    best_name, best_ch = max(L2_DISPLAY_CHANNELS, key=lambda item: deltas[item[1]])
    best_delta = max(0.0, float(deltas[best_ch]))
    level = _l2_adc_level(best_delta)
    return f"ΔADC {parts} | 当前 {best_name} +{best_delta:.0f} [{level}]"


def _write_l2_labels(out_dir: Path, name: str) -> Path:
    """保存 Level 2 协议时间标签，供后续训练切窗/打标签使用。"""
    label_path = out_dir / f"{name}_labels.csv"
    fields = ["start_s", "end_s", "phase", "task", "target", "force_level",
              "expected_fsr", "active", "note"]
    with open(label_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in L2_SCHEDULE:
            out = dict(row)
            out["start_s"] = f"{row['start_s']:.3f}"
            out["end_s"] = f"{row['end_s']:.3f}"
            w.writerow(out)
    return label_path


def _write_makeup_risk_labels(out_dir: Path, name: str) -> Path:
    """保存 Makeup-risk 协议时间标签，字段兼容 Level 2 处理管线。"""
    label_path = out_dir / f"{name}_labels.csv"
    fields = ["start_s", "end_s", "phase", "task", "target", "force_level",
              "expected_fsr", "active", "note"]
    with open(label_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in MAKEUP_RISK_SCHEDULE:
            out = dict(row)
            out["start_s"] = f"{row['start_s']:.3f}"
            out["end_s"] = f"{row['end_s']:.3f}"
            w.writerow(out)
    return label_path


def parse_emg_frame(data: bytes) -> list[float]:
    """解析 AA 帧：8 通道 24-bit 有符号 → μV"""
    vals = []
    for ch in range(8):
        offset = 5 + ch * 3
        raw = int.from_bytes(data[offset:offset + 3], "big", signed=True)
        vals.append(raw * EMG_SCALE)
    return vals


def parse_imu_frame(data: bytes) -> tuple[list[float], list[float]]:
    """解析 BB 帧：前3ch 陀螺仪 rad/s, 后3ch 加速度 m/s²

    注意：BB 帧载荷前 2 字节（byte5-6，即说明书第6页字节图「数字1-2」）是未标注字段，
    不属于 gyro_x。gr_x 从 byte7-8（数字3-4）才开始，故偏移为 7 + ch*2（不是 5 + ch*2）。
    """
    vals = []
    for ch in range(6):
        offset = 7 + ch * 2
        raw = int.from_bytes(data[offset:offset + 2], "big", signed=True)
        vals.append(raw)
    gyro = [v * GYRO_SCALE for v in vals[:3]]
    acc = [v * ACC_SCALE for v in vals[3:]]
    return gyro, acc


def list_ports():
    print("可用串口：")
    for p in serial.tools.list_ports.comports():
        print(f"  {p.device} — {p.description} [{p.manufacturer or '未知'}]")


def auto_detect_cp2102() -> str | None:
    for p in serial.tools.list_ports.comports():
        if "CP210" in p.description or "Silicon Labs" in (p.manufacturer or ""):
            return p.device
    return None


def auto_detect_arduino() -> str | None:
    for p in serial.tools.list_ports.comports():
        desc = p.description.lower()
        manu = (p.manufacturer or "").lower()
        if "arduino" in desc or "ch340" in desc or "ch340" in manu or "arduino" in manu:
            return p.device
    return None


# ═══════════════════════════════════════════════════════════════════
# 数据质量指标（实测采样率，不假设固定 Hz）
# ═══════════════════════════════════════════════════════════════════

def _beep(freq: int = 1000, ms: int = 150) -> None:
    """Windows 蜂鸣（跨平台降级为 \a）。用于节拍提示，与数据采集无关。"""
    try:
        import winsound
        winsound.Beep(freq, ms)
    except Exception:
        print("\a", end="", flush=True)


def _estimate_rate(ts: np.ndarray) -> float:
    """实测采样率（Hz）= 线性拟合斜率倒数（抗串口成块到达）。

    median 间隔会因成块塌缩到 ≈0（严重高估采样率），线性拟合反映
    「N 帧跨越的总时长」，等价于首末帧计率的最小二乘稳健版。
    """
    ts = np.asarray(ts, dtype=np.float64)
    if len(ts) < 2:
        return float("nan")
    k = np.arange(len(ts), dtype=np.float64)
    slope = np.polyfit(k, ts, 1)[0]  # 平均接收周期（秒/帧）
    return 1.0 / slope if slope > 0 else float("nan")


def _rate_and_quality(ts: np.ndarray, label: str):
    """从 host 时间戳实测采样率 + gap/jitter 统计（不假设任何固定 Hz）。"""
    ts = np.asarray(ts, dtype=np.float64)
    n = len(ts)
    if n < 2:
        print(f"  {label}: 样本不足（n={n}）")
        return
    dt = np.diff(ts)
    dt_pos = dt[dt > 0]
    n_dup = n - 1 - len(dt_pos)
    if len(dt_pos) == 0:
        print(f"  {label}: 无有效正间隔（所有时间戳相同）")
        return
    mean = dt_pos.mean() * 1000
    med = np.median(dt_pos) * 1000
    std = dt_pos.std() * 1000
    rate_fit = _estimate_rate(ts)  # 线性拟合实测采样率（抗成块）
    n_gap = int(np.sum(dt_pos > 2.2 * med)) if med > 0 else 0
    print(f"  {label}:")
    print(f"    帧数={n}  实测采样率={rate_fit:.1f}Hz (线性拟合)")
    print(f"    间隔 mean={mean:.2f}ms  median={med:.2f}ms  std={std:.2f}ms")
    print(f"    相邻重复时间戳={n_dup}  疑似丢帧/成块(>2.2×中位)={n_gap}")


# ═══════════════════════════════════════════════════════════════════
# 主采集
# ═══════════════════════════════════════════════════════════════════

def collect(emg_port: str, force_port: str | None, duration: float, name: str, out_dir: Path,
            beat: bool = False, pilot: bool = False, bstage: bool = False, l2: bool = False,
            makeup_risk: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 打开腕带串口 ──
    print(f"腕带串口: {emg_port} @ {EMG_BAUD}")
    ser_emg = serial.Serial(emg_port, EMG_BAUD, timeout=0.1)
    time.sleep(0.3)
    ser_emg.reset_input_buffer()

    # ── 打开力传感器串口（可选；--no-force 时为 None，跳过 FSR 全链路）──
    ser_force = None
    if force_port:
        print(f"力传感器: {force_port} @ {FORCE_BAUD}")
        ser_force = serial.Serial(force_port, FORCE_BAUD, timeout=0.1)
        time.sleep(0.3)
        ser_force.reset_input_buffer()

    # ── 缓冲区 ──
    emg_buf = bytearray()
    force_line_buf = ""

    # host 时间戳统一用 perf_counter（单调时钟），作为共同时间基准；
    # 同时每帧记录墙上时钟 host_ts（time.time() epoch），供绝对时间对齐。
    emg_frames: list[tuple[float, float, int, int, np.ndarray, bytes]] = []  # (ts_perf, host_ts_wall, rx_idx, sn, emg_8ch_uV, raw29)
    imu_frames: list[tuple[float, float, int, int, np.ndarray, bytes]] = []  # (ts_perf, host_ts_wall, rx_idx, sn, imu_6d, raw29)
    force_rows: list[tuple[int, float, np.ndarray]] = []   # (device_ms, host_s, adc_8ch a0..a7)

    t0 = time.perf_counter()
    t0_epoch = time.time()   # 采集起始墙上时钟（供 host_ts 参考）
    last_status = time.perf_counter()
    emg_count = imu_count = force_count = 0
    emg_rx_idx = imu_rx_idx = 0  # host 侧接收序号（非 device packet ID）
    latest_force_adc: np.ndarray | None = None
    l2_force_baseline_samples: list[np.ndarray] = []
    l2_force_baseline: np.ndarray | None = None
    l2_force_baseline_frozen = False
    force_error: str | None = None
    emg_error: str | None = None

    # ── 倒计时提示 ──
    print(f"\n{'='*55}")
    print(f"  采集: {name}  |  时长: {duration}s")
    print(f"  请在倒计时结束后开始动作！")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)
    print(f"  ▶ 开始！")
    print(f"{'='*55}\n")

    # 倒计时结束后、正式采集前，清空两端缓冲，避免把倒计时期间积压的帧算进本 session
    ser_emg.reset_input_buffer()
    if ser_force is not None:
        ser_force.reset_input_buffer()

    t_start = time.perf_counter()

    # 节拍提示状态（纯 UI，不影响数据/时间戳）
    prev_phase = None
    guided_force = l2 or makeup_risk
    guided_baseline_sec = L2_BASELINE_SEC if l2 else MR_BASELINE_SEC
    if makeup_risk:
        print(f"\n  🥁 Makeup-risk 最小补采协议：约 {MAKEUP_RISK_TOTAL:.0f}s")
        print("     S0 静息 → 化妆按压轻/正常/重 → 打粉轻/正常/重/快 → 负样本 → S5 静息")
        print("     ✨ 目标只做“化妆按压风险检测”，不再采五指泛化。")
        print("     ✨ 状态行会显示 ΔADC：轻=80~200，正常=250~450，重=500~650，超过680≈饱和。\n")
    elif l2:
        print(f"\n  🥁 Level 2 小数据协议：约 {L2_TOTAL:.0f}s")
        print("     S0 静息 → S1 五指单指轻/正常/重 → S2 化妆捏持轻/正常/重")
        print("     → S3 打粉轻/正常/重/快 → S4 负样本（甩手/抬腕/屈腕等）→ S5 静息")
        print("     ✨ FSR A0-A4 是标签；EMG 8ch 不需要人工对应手指。\n")
        print("     ✨ 状态行会显示 ΔADC：轻=80~200，正常=250~450，重=500~650，超过680≈饱和。\n")
    elif bstage:
        print(f"\n  🥁 B 阶段协议：S0 静息{BSTAGE_REST:.0f}s → S1 五指独立自然力度{BSTAGE_S1_N}次"
              f"(每指{BSTAGE_S1_TRIAL:.0f}s×{BSTAGE_S1_ROUNDS}轮) → S2 全手握力{BSTAGE_S2_N}次"
              f"(每{BSTAGE_S2_CYCLE:.0f}s) → S3 静息{BSTAGE_S3:.0f}s")
        print(f"     ✨ 不要求固定百分比力度，按提示做「轻压→中等→最大舒适→缓慢释放」连续渐变。\n")
    elif pilot:
        print(f"\n  🥁 pilot 协议：P0 静息{PILOT_REST:.0f}s → P1 单指{PILOT_SINGLE_N}次(每{PILOT_SINGLE_TRIAL:.0f}s) → P2 握力{PILOT_GRIP_N}次(每{PILOT_GRIP_CYCLE:.0f}s)")
        print(f"     屏幕会逐段喊「按哪个手指」，听到/看到提示就照做，其余时间放松。\n")
    elif beat:
        print(f"\n  🥁 节拍协议：静止{BEAT_REST:.0f}s → 突然握拳{BEAT_GRIP:.0f}s → 保持{BEAT_HOLD:.0f}s → 释放{BEAT_RELAX:.0f}s，循环")
        print(f"     听到「握拳」蜂鸣就突然最大用力按压 FSR，「保持」维持力，「释放」完全松开。\n")

    try:
        while time.perf_counter() - t_start < duration:
            # ── 节拍提示 ──
            if beat or pilot or bstage or l2 or makeup_risk:
                eb = time.perf_counter() - t_start
                if makeup_risk:
                    phase, label, freq = _makeup_risk_phase(eb)
                    beep_ms = 250
                elif l2:
                    phase, label, freq = _l2_phase(eb)
                    beep_ms = 250
                elif bstage:
                    phase, label, freq = _bstage_phase(eb)
                    beep_ms = 250
                elif pilot:
                    phase, label, freq = _pilot_phase(eb)
                    beep_ms = 250
                else:
                    tc = eb % BEAT_CYCLE
                    if tc < BEAT_REST:
                        phase, label, freq = 0, "🖐 静止（放松，别按）", 600
                    elif tc < BEAT_REST + BEAT_GRIP:
                        phase, label, freq = 1, "⚡ 突然最大握拳！快速用力按压 FSR！", 1600
                    elif tc < BEAT_REST + BEAT_GRIP + BEAT_HOLD:
                        phase, label, freq = 2, "✊ 保持最大力！", 1200
                    else:
                        phase, label, freq = 3, "🤲 完全释放（松开手）", 500
                    beep_ms = 300 if phase == 1 else (200 if phase == 2 else 120)
                if phase != prev_phase:
                    print(f"\n  [{eb:.0f}s] {label}", flush=True)
                    _beep(freq, beep_ms)
                    prev_phase = phase

            # ── 读腕带串口 ──
            chunk = ser_emg.read(ser_emg.in_waiting or 1)
            if chunk:
                emg_buf.extend(chunk)

            while True:
                idx = emg_buf.find(FRAME_HEADER)
                if idx == -1:
                    break
                if idx > 0:
                    emg_buf = emg_buf[idx:]
                if len(emg_buf) < 4:
                    break
                marker = emg_buf[3:4]
                frame_len = EMG_FRAME_LEN if marker == EMG_MARKER else IMU_FRAME_LEN
                if len(emg_buf) < frame_len:
                    break

                frame = bytes(emg_buf[:frame_len])
                emg_buf = emg_buf[frame_len:]
                now = time.perf_counter() - t0
                wall = time.time()

                if marker == EMG_MARKER:
                    emg_frames.append((now, wall, emg_rx_idx, frame[4],
                                       np.array(parse_emg_frame(frame), dtype=np.float32),
                                       frame))
                    emg_rx_idx += 1
                    emg_count += 1
                elif marker == IMU_MARKER:
                    gyro, acc = parse_imu_frame(frame)
                    # 存原始 6 维 [ax, ay, az, gx, gy, gz]（acc 前 3，gyro 后 3）
                    imu_raw = np.array(
                        [acc[0], acc[1], acc[2], gyro[0], gyro[1], gyro[2]],
                        dtype=np.float32,
                    )
                    imu_frames.append((now, wall, imu_rx_idx, frame[4], imu_raw, frame))
                    imu_rx_idx += 1
                    imu_count += 1
                else:
                    emg_buf = emg_buf[1:]

            # ── 读 Arduino 串口（可选；--no-force 时 ser_force=None，整段跳过）──
            if ser_force is not None:
                try:
                    fchunk = ser_force.read(ser_force.in_waiting or 1)
                except serial.SerialException as e:
                    force_error = str(e)
                    print(f"\n⚠️  FSR 串口读取中断，后续只继续采 EMG/IMU，并会保存已采 FSR：{force_error}", flush=True)
                    try:
                        ser_force.close()
                    except serial.SerialException:
                        pass
                    ser_force = None
                    fchunk = b""
                if fchunk:
                    force_line_buf += fchunk.decode("utf-8", errors="replace")
                    while "\n" in force_line_buf:
                        line, force_line_buf = force_line_buf.split("\n", 1)
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue  # 跳过 banner / 空行
                        parts = line.split(",")
                        if len(parts) == 9:  # t_ms,v0..v7
                            try:
                                device_ms = int(parts[0])
                                adc8 = np.array([float(p) for p in parts[1:]], dtype=np.float32)
                                force_rows.append((device_ms, time.perf_counter() - t0, adc8))
                                force_count += 1
                                latest_force_adc = adc8
                                if guided_force:
                                    elapsed_guided = time.perf_counter() - t_start
                                    if elapsed_guided <= guided_baseline_sec:
                                        l2_force_baseline_samples.append(adc8.copy())
                                        if len(l2_force_baseline_samples) >= 20:
                                            l2_force_baseline = np.percentile(
                                                np.stack(l2_force_baseline_samples), 5, axis=0
                                            ).astype(np.float32)
                                    elif not l2_force_baseline_frozen and l2_force_baseline_samples:
                                        l2_force_baseline = np.percentile(
                                            np.stack(l2_force_baseline_samples), 5, axis=0
                                        ).astype(np.float32)
                                        l2_force_baseline_frozen = True
                            except ValueError:
                                pass

            # ── 每秒状态 ──
            if time.perf_counter() - last_status >= 1.0:
                elapsed = time.perf_counter() - t_start
                print(f"  [{elapsed:.0f}s/{duration}s]  "
                      f"EMG:{emg_count}  IMU:{imu_count}  Force:{force_count}")
                if guided_force:
                    print(f"      {_format_l2_adc_status(latest_force_adc, l2_force_baseline)}")
                last_status = time.perf_counter()

    except KeyboardInterrupt:
        print("\n⚠️  手动中断")
    except serial.SerialException as e:
        emg_error = str(e)
        print(f"\n⚠️  腕带串口读取中断，将尝试保存已采数据：{emg_error}")

    finally:
        ser_emg.close()
        if ser_force is not None:
            ser_force.close()

    elapsed = time.perf_counter() - t_start
    print(f"\n✅ 采集结束  |  {elapsed:.1f}s  |  "
          f"EMG={emg_count}帧  IMU={imu_count}帧  Force={force_count}行")
    if force_error:
        print(f"⚠️  FSR 串口曾中断：{force_error}")
    if emg_error:
        print(f"⚠️  腕带串口曾中断：{emg_error}")

    # ── 错误检查 ──
    if emg_count < 100:
        print("\n❌ EMG 数据量太少（<100 帧），请检查：")
        print("   1. 腕带是否已开机？指示灯是否长亮？")
        print("   2. COM 口是否正确？运行 python collect_sync.py --list-ports 查看")
        return
    if force_port is not None and force_count < 5:
        print("\n⚠️  力传感器数据量太少（<5 行），请检查：")
        print("   1. Arduino 是否已连接？COM 口是否正确？")
        print("   2. 固件是否已烧录 fsr_baremetal/firmware.c (v2)？")
        return
    if force_port is None and force_count == 0:
        print("\nℹ️  本次为无 FSR 模式（--no-force），仅采集 EMG + IMU。")

    # ═══════════════════════════════════════════════════════════════
    # 落盘：原生数据，零处理，不重建时间轴。
    # EMG / IMU / FSR 各自独立保存，每个样本只带 host 接收时间戳。
    # ═══════════════════════════════════════════════════════════════

    # 帧元组顺序：(ts_perf, host_ts_wall, rx_idx, sn, data, raw29)
    ts_emg = np.array([f[0] for f in emg_frames], dtype=np.float64)   # host perf_counter 接收时间（相对 t0）
    host_ts_emg = np.array([f[1] for f in emg_frames], dtype=np.float64)  # host 墙上时钟 epoch 秒
    rxidx_emg = np.array([f[2] for f in emg_frames], dtype=np.uint32)
    sn_emg = np.array([f[3] for f in emg_frames], dtype=np.uint8)
    emg_arr = np.stack([f[4] for f in emg_frames]).astype(np.float32)
    raw_emg = np.stack([np.frombuffer(f[5], dtype=np.uint8) for f in emg_frames])

    ts_imu = np.array([f[0] for f in imu_frames], dtype=np.float64)
    host_ts_imu = np.array([f[1] for f in imu_frames], dtype=np.float64)
    rxidx_imu = np.array([f[2] for f in imu_frames], dtype=np.uint32)
    sn_imu = np.array([f[3] for f in imu_frames], dtype=np.uint8)
    imu_arr = np.stack([f[4] for f in imu_frames]).astype(np.float32)
    raw_imu = np.stack([np.frombuffer(f[5], dtype=np.uint8) for f in imu_frames])

    dev_force = np.array([f[0] for f in force_rows], dtype=np.int64)
    host_force = np.array([f[1] for f in force_rows], dtype=np.float64)
    force_arr = np.stack([f[2] for f in force_rows]).astype(np.float32) if force_rows else np.empty((0, 8), dtype=np.float32)

    # ── 保存原始 HDF5（EMG / IMU 分组独立，各自 host 接收时间戳）──
    hdf5_path = out_dir / f"{name}_raw.hdf5"
    print(f"\n💾 保存原始数据 → {hdf5_path}")
    with h5py.File(hdf5_path, "w") as h5:
        g_emg = h5.create_group("weili/emg")
        g_emg.create_dataset("ts", data=ts_emg, dtype="float64")
        g_emg.create_dataset("host_ts", data=host_ts_emg, dtype="float64")
        g_emg.create_dataset("rx_idx", data=rxidx_emg, dtype="uint32")
        g_emg.create_dataset("sn", data=sn_emg, dtype="uint8")
        g_emg.create_dataset("data", data=emg_arr, dtype="float32")
        g_emg.create_dataset("raw", data=raw_emg, dtype="uint8")

        g_imu = h5.create_group("weili/imu")
        g_imu.create_dataset("ts", data=ts_imu, dtype="float64")
        g_imu.create_dataset("host_ts", data=host_ts_imu, dtype="float64")
        g_imu.create_dataset("rx_idx", data=rxidx_imu, dtype="uint32")
        g_imu.create_dataset("sn", data=sn_imu, dtype="uint8")
        g_imu.create_dataset("data", data=imu_arr, dtype="float32")
        g_imu.create_dataset("raw", data=raw_imu, dtype="uint8")

        h5.attrs["source"] = "唯理EMG腕带 + Arduino FSR 8ch v2（零处理，无固定采样率假设）"
        h5.attrs["host_clock"] = "time.perf_counter() 单调时钟（相对 t0），单位秒；host_ts = time.time() 墙上 epoch 秒"
        h5.attrs["timeline_note"] = (
            "emg/ts、imu/ts = host 逐包接收时间（相对 t0），即各流唯一时间轴；"
            "host_ts = 同帧墙上时钟（Unix epoch 秒），与 ts 同一时刻采样可互相换算；"
            "不重建时间轴、不假设固定采样率，实际采样率由 sync_check.py 依据 ts 实测；"
            "rx_idx = host 侧接收序号；sn = 硬件 device packet SN（第5字节，供丢包检测）；"
            "raw = N×29 uint8 原始帧（含 D2D2D2+marker+SN+载荷），可随时按新协议重新解析"
        )
        h5.attrs["emg_count"] = emg_count
        h5.attrs["imu_count"] = imu_count
        h5.attrs["force_count"] = force_count
        h5.attrs["force_error"] = force_error or ""
        h5.attrs["emg_error"] = emg_error or ""
    print(f"   weili/emg: ts={ts_emg.shape}, host_ts={host_ts_emg.shape}, raw={raw_emg.shape}, data={emg_arr.shape}")
    print(f"   weili/imu: ts={ts_imu.shape}, host_ts={host_ts_imu.shape}, raw={raw_imu.shape}, data={imu_arr.shape}")

    # ── 保存 FSR CSV（含 device_ms + host_s，8 通道 ADC 原始值，未重排未标定）──
    csv_path = out_dir / f"{name}_force.csv"
    if force_rows:
        print(f"💾 保存 FSR 原始 → {csv_path}")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["device_ms", "host_s"] + [f"a{i}" for i in range(8)])
            for i in range(len(dev_force)):
                w.writerow(
                    [f"{dev_force[i]}", f"{host_force[i]:.6f}"]
                    + [f"{v:.0f}" for v in force_arr[i]]
                )
    else:
        print("ℹ️  无 FSR 数据，跳过 {name}_force.csv")

    if l2:
        label_path = _write_l2_labels(out_dir, name)
        print(f"💾 保存 Level 2 标签 → {label_path}")
    elif makeup_risk:
        label_path = _write_makeup_risk_labels(out_dir, name)
        print(f"💾 保存 Makeup-risk 标签 → {label_path}")

    # ── 数据质量报告（实测采样率 + 丢包，不假设固定 Hz）──
    print(f"\n{'─'*50}")
    print(f"  数据质量报告（实测采样率 + 丢包，不假设固定 Hz）")
    print(f"{'─'*50}")
    _rate_and_quality(ts_emg, "腕带 EMG (host 接收时间)")
    _rate_and_quality(ts_imu, "腕带 IMU (host 接收时间)")

    # 合并 SN 真丢包检测：EMG+IMU 按 host 接收时间排序后，SN 应严格 +1（mod 256）
    if emg_count >= 1 and imu_count >= 1:
        merged = [(ts_emg[i], sn_emg[i]) for i in range(emg_count)]
        merged += [(ts_imu[i], sn_imu[i]) for i in range(imu_count)]
        merged.sort()
        msn = np.array([s for _, s in merged], dtype=np.int16)
        dmsn = np.diff(msn) % 256
        n_drop = int(np.sum(dmsn > 1))
        print(f"  合并 SN 丢包检测: 总帧={len(msn)}，SN 跳变>1 的帧数={n_drop}"
              f"（0=零丢包，>0 表示存在真实丢包/串口溢流）")

    if force_count >= 2:
        _rate_and_quality(host_force, "FSR (host 口径)")
        dev_s = dev_force / 1000.0
        _rate_and_quality(dev_s, "FSR (device 口径)")
        # device-host 时钟漂移：线性拟合 host_s ≈ a·(device_ms/1000) + b
        if len(dev_s) >= 3:
            a, b = np.polyfit(dev_s, host_force, 1)
            resid = host_force - (a * dev_s + b)
            print(f"  FSR device-host 时钟映射: host = {a:.6f}·device + {b:.3f}s")
            print(f"    斜率 a 偏离 1.0 = {abs(a - 1.0) * 1e6:.1f} ppm（≈晶振差）")
            print(f"    拟合残差 std = {resid.std()*1000:.2f} ms")

    print(f"\n  EMG 范围: [{emg_arr.min():.0f}, {emg_arr.max():.0f}] μV")
    print(f"  EMG DC偏置(每通道均值): {[f'{v:.1f}' for v in emg_arr.mean(axis=0)]} μV")
    if force_count >= 5:
        print(f"  FSR 范围: [{force_arr.min():.0f}, {force_arr.max():.0f}] ADC raw")
    print(f"{'─'*50}")
    print(f"\n✅ {name} 原始采集完成！")
    print(f"   下一步：cd ../02_处理 && python sync_check.py --name {name}")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="双串口同步采集：唯理 EMG 腕带 + Arduino FSR 力传感器（零处理，不重建时间轴）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python collect_sync.py --name session_01 --duration 25
  python collect_sync.py --name session_01 --duration 25 --emg-port COM4 --force-port COM5
  python collect_sync.py --name makeup_risk_s01 --makeup-risk
  python collect_sync.py --list-ports
        """,
    )
    parser.add_argument("--name", type=str, default="session_01", help="输出文件名前缀")
    parser.add_argument("--duration", type=float, default=25.0, help="采集时长（秒），默认 25")
    parser.add_argument("--emg-port", type=str, default=None, help="腕带 CP2102 串口（如 COM4），不指定则自动检测")
    parser.add_argument("--force-port", type=str, default=None, help="Arduino 串口（如 COM5），不指定则自动检测")
    parser.add_argument("--no-force", action="store_true",
                        help="无 FSR 力传感器模式（仅采集 EMG + IMU）。静止/动作验证测试无需 FSR 时使用")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录，默认 ./data/calibration/")
    parser.add_argument("--beat", action="store_true",
                        help="启用节拍提示（静息→握力→放松循环，蜂鸣+文字）。sync_test 同步验证建议开启")
    parser.add_argument("--pilot", action="store_true",
                        help="启用 pilot 节奏提示（P0静息30s→P1单指10次→P2握力5次，蜂鸣+文字）。pilot 采集建议开启")
    parser.add_argument("--bstage", action="store_true",
                        help="启用 B 阶段节奏提示（S0静息15s→S1五指独立自然力度15次→S2全手握力4次→S3静息15s，蜂鸣+文字）")
    parser.add_argument("--l2", action="store_true",
                        help="启用 Level 2 小数据节奏提示（五指/捏持/打粉/负样本），并保存 {name}_labels.csv")
    parser.add_argument("--makeup-risk", action="store_true",
                        help="启用化妆按压风险最小补采协议（按压/打粉/负样本），并保存 {name}_labels.csv")
    parser.add_argument("--list-ports", action="store_true", help="列出所有可用串口后退出")
    args = parser.parse_args()

    if args.list_ports:
        list_ports()
        return

    protocol_flags = [args.beat, args.pilot, args.bstage, args.l2, args.makeup_risk]
    if sum(bool(x) for x in protocol_flags) > 1:
        print("❌ --beat / --pilot / --bstage / --l2 / --makeup-risk 一次只能选一个协议")
        sys.exit(1)

    if args.makeup_risk and args.duration == 25.0:
        args.duration = MAKEUP_RISK_TOTAL
    elif args.l2 and args.duration == 25.0:
        args.duration = L2_TOTAL

    emg_port = args.emg_port or auto_detect_cp2102()
    if args.no_force:
        force_port = None
    else:
        force_port = args.force_port or auto_detect_arduino()

    if emg_port is None:
        print("❌ 未检测到 CP2102（唯理腕带）！")
        print("   请确认：1) 腕带已开机  2) 接收器已插入")
        print("   运行 --list-ports 查看，用 --emg-port 手动指定")
        sys.exit(1)

    if force_port is None and not args.no_force:
        print("❌ 未检测到 Arduino！")
        print("   请确认：1) Arduino 已连接  2) 驱动已安装")
        print("   运行 --list-ports 查看，用 --force-port 手动指定")
        print("   或加 --no-force 跳过 FSR（仅采集 EMG + IMU）")
        sys.exit(1)

    if force_port is not None and emg_port == force_port:
        print(f"⚠️  腕带和 Arduino 检测到同一个串口 ({emg_port})，请分别指定。")
        sys.exit(1)

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = Path(__file__).resolve().parent / "data" / "calibration"

    if force_port:
        print(f"腕带: {emg_port}  |  力传感器: {force_port}")
    else:
        print(f"腕带: {emg_port}  |  力传感器: 无（--no-force）")
    print(f"时长: {args.duration}s  |  输出: {out_dir / (args.name + '_raw.hdf5 / _force.csv')}\n")

    collect(
        emg_port=emg_port,
        force_port=force_port,
        duration=args.duration,
        name=args.name,
        out_dir=out_dir,
        beat=args.beat,
        pilot=args.pilot,
        bstage=args.bstage,
        l2=args.l2,
        makeup_risk=args.makeup_risk,
    )


if __name__ == "__main__":
    main()
