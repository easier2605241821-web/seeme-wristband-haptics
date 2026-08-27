#!/usr/bin/env python3
"""Fine-tune (calibrate) the released checkpoint on robot-demonstration data.

Loads the released BasicTransformer weights, then continues training (short
warmup, low LR) on a small calibration set. The defaults reproduce the
calibration tutorial in the README: fit on the April robot demos 0–35
(``calib.txt``) and validate on the held-out demos 36–93 (``demo_val.txt``).

  # Calibrate the default (DINOv2) checkpoint on demos 0–35, validate on 36–93:
  python scripts/finetune.py

  # Same, but starting from the Apache-2.0 DINOv2 checkpoint:
  python scripts/finetune.py --config dinov2

  # Your own sessions (HDF5 layout as documented in the README):
  python scripts/finetune.py --train-split my_train.txt --val-split my_val.txt

After training it writes a clean, self-describing checkpoint (state_dict +
backbone id) that ``scripts/evaluate.py`` can load directly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from _common import ROOT, read_split
from emg2force import DEFAULT_MODEL, Emg2ForceDataModule, Emg2ForceModule, get_config, list_models
from emg2force.model import build_force_model

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def compute_adc_response_scale(sessions: list[Path], percentile: float = 99.0) -> float:
    """Label normalization scale = percentile(ADC_rel, 99) over TRAIN sessions.

    The HDF5 ``force`` field is already baseline-corrected (ADC_rel) upstream in
    convert_to_forceband.py. Dividing the target by this scale maps it to a
    unitless **normalized FSR ADC response** whose bulk of mass falls within
    ~[0, 1] (values above the 99th percentile may exceed 1). Small negative
    values below the resting baseline are kept (not clipped).

    A high percentile (99) instead of the global max makes the scale robust to a
    single outlier spike. It is computed from TRAIN sessions ONLY so no
    validation/test information leaks into the normalization.

    The same ``adc_response_scale`` slot is the future FSR→Newton calibration
    hook: pass ``--adc-response-scale <ADC_per_Newton>`` to make the label
    physical Newtons. Stage 1 does NOT calibrate — the current target is sensor
    response adaptation, not absolute force estimation.
    """
    import h5py
    import numpy as np

    chunks: list[np.ndarray] = []
    for p in sessions:
        with h5py.File(p, "r") as f:
            force = f["forceband"]["timeseries"]["force"][:]
        chunks.append(np.asarray(force, dtype=np.float64).ravel())
    if not chunks:
        return 1.0
    scale = float(np.percentile(np.concatenate(chunks), percentile))
    if scale <= 0:
        scale = 1.0
    return scale


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_MODEL,
                    help=f"named model config {list_models()} — picks the pretrained checkpoint + backbone")
    ap.add_argument("--pretrained", default=None, help="explicit checkpoint to fine-tune from (overrides --config)")
    ap.add_argument("--backbone", default=None, help="explicit backbone id (else read from the checkpoint)")
    ap.add_argument("--train-split", default="calib.txt", help="calibration sessions (default: demos 0–35)")
    ap.add_argument("--val-split", default="demo_val.txt", help="held-out demos to validate on (default: 36–93)")
    ap.add_argument("--test-split", default=None,
                    help="held-out test sessions (default: None → test=val). For a proper "
                         "session-level split, pass a disjoint test session list so no session "
                         "appears in more than one of train/val/test.")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--window-length", type=int, default=10000)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "lightning_logs"))
    ap.add_argument("--name", default="emg2force_finetune")
    ap.add_argument("--freeze-backbone", action=argparse.BooleanOptionalAction, default=True,
                    help="freeze DINO backbone; train only conv+transformer+head (default: freeze)")
    ap.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction, default=False,
                    help="freeze Transformer encoder; train only conv adapter + output head")
    ap.add_argument("--adc-response-scale", type=float, default=None,
                    help="label scale: label=(ADC_rel-offset)/scale. None (default) = auto → "
                         "percentile(ADC_rel, 99) over TRAIN sessions, normalizing the target "
                         "to ~[0,1] (unitless normalized FSR ADC response). "
                         "Set =ADC_per_Newton to output physical Newtons later (calibration hook; "
                         "NOT used in stage 1)")
    ap.add_argument("--adc-response-offset", type=float, default=0.0,
                    help="label offset (ADC_rel already baseline-corrected upstream, default 0)")
    ap.add_argument("--no-scheduler", action="store_true",
                    help="disable the linear-warmup + cosine LR schedule")
    ap.add_argument("--accelerator", default="gpu", choices=["gpu", "cpu", "auto"],
                    help="trainer accelerator (use cpu for a quick smoke test)")
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="limit training steps for a smoke run (-1 = full epochs)")
    args = ap.parse_args()
    cfg = get_config(args.config)
    pretrained = args.pretrained or str(cfg.checkpoint_path)

    pl.seed_everything(42, workers=True)
    train_sessions, val_sessions = read_split(args.train_split), read_split(args.val_split)
    test_sessions = read_split(args.test_split) if args.test_split else []
    print(f"fine-tune: train={len(train_sessions)} val={len(val_sessions)} "
          f"test={len(test_sessions) if test_sessions else '=val'} sessions")

    # Session-level split guard: no session may appear in more than one split.
    # Windowing happens INSIDE a session's dataset, so sharing a session across
    # train/val/test would leak temporally adjacent windows between splits.
    def _resolved(paths: list[Path]) -> set[str]:
        return {str(p.resolve()) for p in paths}

    tr, va, te = _resolved(train_sessions), _resolved(val_sessions), _resolved(test_sessions)
    if tr & va:
        raise SystemExit("ERROR: train/val splits share sessions → temporal leakage. "
                         "Use disjoint session-level splits.")
    if te:
        if tr & te or va & te:
            raise SystemExit("ERROR: test split shares sessions with train/val → temporal leakage. "
                             "Use disjoint session-level splits.")
    elif not test_sessions:
        print("  ⚠ --test-split not given: test set = val set. "
              "For the formal run, provide a disjoint test split (session-level).")

    # Resolve label normalization scale. Default = auto: scale = percentile(ADC_rel, 99)
    # over TRAIN sessions only, making the target a unitless normalized relative FSR
    # response (bulk of mass within ~[0,1]). Future FSR→Newton calibration only requires
    # --adc-response-scale <ADC_per_Newton>.
    adc_response_scale = args.adc_response_scale
    if adc_response_scale is None:
        adc_response_scale = compute_adc_response_scale(train_sessions)
        print(f"label normalization (auto): ADC_response_scale = percentile(ADC_rel, 99) = "
              f"{adc_response_scale:.1f}  (train sessions only)")
        print(f"  → label = ADC_rel / {adc_response_scale:.1f}  ≈ [0, 1]  normalized FSR ADC response")
    else:
        print(f"label scale (explicit): {adc_response_scale}  offset = {args.adc_response_offset}")

    datamodule = Emg2ForceDataModule(
        window_length=args.window_length, batch_size=args.batch_size, num_workers=args.num_workers,
        train_sessions=train_sessions, val_sessions=val_sessions,
        test_sessions=test_sessions or val_sessions,
        adc_response_scale=adc_response_scale, adc_response_offset=args.adc_response_offset,
    )

    # Resolve the pretrained checkpoint + its backbone, then build a matching
    # model and load the weights (backbone built untrained, then overwritten — no
    # download needed). --backbone overrides; otherwise use the checkpoint's own
    # stored backbone id, falling back to the --config default.
    ckpt = torch.load(pretrained, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    backbone = args.backbone
    if backbone is None and isinstance(ckpt, dict):
        backbone = ckpt.get("config", {}).get("backbone_timm_id")
    backbone = backbone or cfg.backbone
    print(f"backbone: {backbone}  | pretrained: {pretrained}")
    net = build_force_model(use_prev_force=True, backbone=backbone, pretrained_backbone=False,
                            freeze_backbone=args.freeze_backbone)
    model = Emg2ForceModule(net, lr=args.lr, use_scheduler=not args.no_scheduler,
                            warmup_epochs=1, max_epochs=args.epochs)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded pretrained weights ({len(state)} tensors; "
          f"missing={len(missing)}, unexpected={len(unexpected)})")
    if args.freeze_encoder:
        for p in model.model.network.encoder.parameters():
            p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} / {total:,} "
          f"({100 * trainable / max(1, total):.1f}%)  "
          f"[freeze_backbone={args.freeze_backbone}, freeze_encoder={args.freeze_encoder}, "
          f"ADC_response_scale={adc_response_scale:.1f}]")

    monitor_metric = "train_loss" if args.max_steps > 0 else "val_loss"
    callbacks = [
        ModelCheckpoint(monitor=monitor_metric, mode="min", save_top_k=1,
                        filename=f"best-{{epoch:02d}}-{{{monitor_metric}:.2f}}", save_last=True),
    ]
    if args.max_steps <= 0:
        callbacks.append(EarlyStopping(monitor="val_loss", mode="min", patience=20, verbose=True))
    trainer = pl.Trainer(
        max_epochs=args.epochs, callbacks=callbacks,
        logger=TensorBoardLogger(args.out, name=args.name),
        accelerator=args.accelerator, devices=args.devices, log_every_n_steps=10,
        num_sanity_val_steps=0, precision="32-true",
        max_steps=args.max_steps if args.max_steps > 0 else -1,
    )
    trainer.fit(model, datamodule)
    trainer.test(model, datamodule)

    # Re-save the best epoch as a clean, self-describing checkpoint (state_dict +
    # backbone id) — same format as the released checkpoints, so evaluate.py can
    # auto-detect the backbone for the calibrated model.
    best_path = trainer.checkpoint_callback.best_model_path
    if best_path:
        state = torch.load(best_path, map_location="cpu")["state_dict"]
        clean_ckpt = Path(best_path).parent / "emg2force_finetuned.ckpt"
        torch.save({
            "state_dict": state,
            "config": {
                "backbone_timm_id": backbone,
                "label": {
                    "type": "normalized_fsr_adc_response",
                    "adc_response_scale": float(adc_response_scale),
                    "adc_response_offset": float(args.adc_response_offset),
                },
            },
            "metadata": {"finetuned_from": pretrained, "epochs": args.epochs, "lr": args.lr,
                         "adc_response_scale": float(adc_response_scale)},
        }, clean_ckpt)
        print(f"\nSaved calibrated checkpoint → {clean_ckpt}")
        print("Evaluate + visualize it on the held-out demos:")
        print(f"  python scripts/evaluate.py --checkpoint {clean_ckpt} "
              f"--split {args.val_split} --out results/finetune_eval")


if __name__ == "__main__":
    main()
