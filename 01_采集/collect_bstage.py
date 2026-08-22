#!/usr/bin/env python3
"""B 阶段 4-session 采集驱动：依次采集 b_stage_s01→s04，session 间暂停确认。

每个 session 采集前会显示完整动作提示，按回车后调用 collect_sync.py（含 3s 倒计时），
采集结束后提示下一步可运行的质量检查命令。

协议（B阶段方案 §3.3，自然力度变化，不做固定百分比力度等级）：
  S0 静息15s → S1 五指独立自然力度(5指×3次×8s, 每指连续渐变往返) → S2 全手握力4次(每握6s) → S3 静息15s
  4 个 session 同构，session-level 硬隔离供 train/val/test 划分。

用法：
  python collect_bstage.py                            # 自动检测串口
  python collect_bstage.py --emg-port COM4 --force-port COM5
  python collect_bstage.py --start 2                  # 从 session 2 继续（跳过 s01）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

SESSIONS = [
    "b_stage_s01",
    "b_stage_s02",
    "b_stage_s03",
    "b_stage_s04",
]
DURATION = 180

ACTION_GUIDE = """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  本 session 动作时序（共 {duration}s，屏幕会逐段喊动作）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  S0 静息 baseline   15s   手腕放松平放，手指自然悬空，别用力
  S1 五指独立自然力度 120s  拇指→食指→中指→无名指→小指，轮换 3 轮
                          每指每次约 8s：轻压 → 中等 → 最大舒适 → 缓慢释放（连续渐变）
                          ✨ 不要求固定百分比，做连续自然的力变化即可
  S2 全手握力         24s   自然握紧 → 保持 → 放松，共 4 次（补充多肌肉协同）
  S3 静息结尾         15s   放松，保持不动
  余量 ~6s                 核心动作完成后放松，可自由换动作补采
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ⚠️ 采集前确认：
   1) 腕带已开机、接收器已插好，指示灯正常
   2) Arduino 已连接，FSR 薄膜已贴好（A0=小指…A4=拇指）
   3) 手放平、坐姿舒适，整个 session 尽量不移动手腕
   4) 按回车后还有 3s 倒计时，倒计时结束立即进入 S0 静息
"""


def main():
    parser = argparse.ArgumentParser(description="B 阶段 4-session 采集驱动")
    parser.add_argument("--emg-port", type=str, default=None, help="腕带串口（如 COM4），不指定自动检测")
    parser.add_argument("--force-port", type=str, default=None, help="Arduino 串口（如 COM5），不指定自动检测")
    parser.add_argument("--start", type=int, default=1, choices=[1, 2, 3, 4],
                        help="从第几个 session 开始（默认 1）")
    args = parser.parse_args()

    python = sys.executable
    collect_py = SCRIPT_DIR / "collect_sync.py"

    for idx in range(args.start - 1, len(SESSIONS)):
        name = SESSIONS[idx]
        print(f"\n{'='*60}")
        print(f"  Session {idx+1}/4 : {name}")
        print(f"{'='*60}")
        print(ACTION_GUIDE.format(duration=DURATION))

        try:
            input("  ▶ 准备好了就按回车开始采集（Ctrl+C 退出）... ")
        except (KeyboardInterrupt, EOFError):
            print("\n⏹ 已退出。")
            return

        cmd = [python, str(collect_py), "--name", name, "--duration", str(DURATION),
               "--bstage"]
        if args.emg_port:
            cmd += ["--emg-port", args.emg_port]
        if args.force_port:
            cmd += ["--force-port", args.force_port]

        print(f"\n  ▶ 启动采集：{' '.join(cmd)}\n")
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"\n⚠️  {name} 采集异常退出（返回码 {rc}），请检查串口/硬件后重试。")
            return

        print(f"\n  ✅ {name} 采集完成。建议立即运行质量检查：")
        print(f"     cd ../02_处理 && python pilot_quality_check.py --name {name} --protocol bstage --rest-sec 15\n")

        if idx < len(SESSIONS) - 1:
            try:
                input("  ▶ 按回车继续下一个 session（可先休息/检查数据，Ctrl+C 退出）... ")
            except (KeyboardInterrupt, EOFError):
                print("\n⏹ 已暂停，剩余 session 可稍后用 --start 参数继续。")
                return

    print(f"\n{'='*60}")
    print("  ✅ 4 个 session 全部采集完成！")
    print(f"  数据已落盘到 01_采集/data/calibration/ 下：")
    for name in SESSIONS:
        print(f"    - {name}_raw.hdf5 + {name}_force.csv")
    print("  下一步：对每个 session 跑质量检查，通过后进入 convert → 微调。")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
