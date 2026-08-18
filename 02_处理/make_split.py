#!/usr/bin/env python3
"""make_split.py — 把「处理」产出的标准 HDF5 切成微调用的 train/val split

作用：扫描 convert_to_forceband.py 转换出的标准 HDF5（weili_demo_*.hdf5），
     随机划分训练/验证集，生成微调入口 finetune.py 所需的 split txt（绝对路径），
     并打印可直接复制的微调命令。

为什么需要它：finetune.py 不吃文件夹，只吃一个 split txt（每行一个 HDF5 路径）。
    本脚本就是「处理」和「微调」之间缺的那块胶水。

用法（在 02_处理/ 目录下）：
  python make_split.py                                   # 默认扫 02_处理/data/demos_weili，20% 验证
  python make_split.py --demos-dir <目录> --val-ratio 0.3 # 指定目录 / 30% 验证
  python make_split.py --demos-dir <目录> --val-ratio 0   # 数据很少时全部进训练（不推荐，微调需验证集）

生成的 split txt 默认写到 04_微调/data/splits_weili/ 下。
零依赖（只用标准库），无需 numpy/scipy。
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

# 脚本所在目录 = 02_处理/
SCRIPT_DIR = Path(__file__).resolve().parent
# 新文件夹根 = 02_处理 的上一级
WORKFLOW_ROOT = SCRIPT_DIR.parent

DEFAULT_DEMOS_DIR = SCRIPT_DIR / "data" / "demos_weili"
DEFAULT_SPLIT_DIR = WORKFLOW_ROOT / "04_微调" / "data" / "splits_weili"


def collect_hdf5(demos_dir: Path) -> list[Path]:
    """扫描标准 HDF5（优先 weili_demo_*.hdf5，兼容 *.hdf5）"""
    demos_dir = Path(demos_dir)
    files = sorted(demos_dir.glob("weili_demo_*.hdf5"))
    if not files:
        files = sorted(demos_dir.glob("*.hdf5"))
    return files


def main() -> None:
    ap = argparse.ArgumentParser(
        description="把转换后的标准 HDF5 切成微调用的 train/val split",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--demos-dir", type=str, default=str(DEFAULT_DEMOS_DIR),
                    help=f"标准 HDF5 所在目录（默认 {DEFAULT_DEMOS_DIR}）")
    ap.add_argument("--val-ratio", type=float, default=0.2,
                    help="验证集占比（0~1，默认 0.2；设 0 则全部进训练）")
    ap.add_argument("--split-dir", type=str, default=str(DEFAULT_SPLIT_DIR),
                    help=f"split txt 输出目录（默认 {DEFAULT_SPLIT_DIR}）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    args = ap.parse_args()

    files = collect_hdf5(args.demos_dir)
    if not files:
        print(f"❌ 在 {args.demos_dir} 下没找到标准 HDF5（weili_demo_*.hdf5）")
        print("   请先运行 convert_to_forceband.py --all 完成转换。")
        return

    n = len(files)
    print(f"找到 {n} 段标准 HDF5：")
    for f in files:
        print(f"  - {f.name}")

    # ── 划分 train / val ──
    if args.val_ratio <= 0 or n < 2:
        train, val = files, []
        print("\n⚠️  数据不足（<2 段）或 --val-ratio 0：全部进训练集。")
        print("   微调需要验证集做 EarlyStopping，强烈建议至少采 2 段以上。")
    else:
        n_val = max(1, int(round(n * args.val_ratio)))
        idx = list(range(n))
        rng = random.Random(args.seed)
        rng.shuffle(idx)
        val_idx = set(idx[:n_val])
        train = [files[i] for i in idx if i not in val_idx]
        val = [files[i] for i in idx if i in val_idx]

    split_dir = Path(args.split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    def write(lines: list[Path], name: str) -> Path:
        p = split_dir / name
        # 写绝对路径，read_split 里 is_absolute() 直接采用，不依赖 04_微调 的 ROOT
        p.write_text("\n".join(str(f.resolve()) for f in lines) + "\n", encoding="utf-8")
        return p

    train_p = write(train, "train_weili.txt")
    val_p = write(val, "val_weili.txt")

    print(f"\n✅ train ({len(train)} 段) → {train_p}")
    print(f"✅ val   ({len(val)} 段) → {val_p}")

    # ── 打印微调命令 ──
    finetune_dir = WORKFLOW_ROOT / "04_微调"
    print("\n" + "=" * 60)
    print("微调命令（复制到终端执行）：")
    print("=" * 60)
    print(f'cd "{finetune_dir}"')
    if val:
        print(f'python scripts/finetune.py '
              f'--train-split "{train_p}" --val-split "{val_p}" --num-workers 0')
    else:
        print(f'python scripts/finetune.py '
              f'--train-split "{train_p}" --val-split "{train_p}" --num-workers 0')
        print("  ↑ 数据不足，验证集暂用训练集（不理想，建议多采几段）")
    print("=" * 60)
    print("备注：Windows 上必须 --num-workers 0；微调前先确认 04_微调 环境装好")
    print("      （双击 04_微调/setup_thinkpad.bat，再用 run_finetune.bat 的同一环境）。")


if __name__ == "__main__":
    main()
