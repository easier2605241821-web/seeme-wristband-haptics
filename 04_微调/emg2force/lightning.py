"""PyTorch-Lightning module wrapping the response-prediction network.

Keeps the training recipe that produced the released checkpoint:
loss = ``MAE + 0.01 * MSE`` on the 5 FSR ADC responses, AdamW (lr, weight_decay=1e-2),
optional linear-warmup → cosine-decay schedule.

Task: **EMG+IMU → normalized FSR ADC response** (NOT Newton force). All metrics
are computed against the **normalized FSR ADC response** (ADC_rel /
adc_response_scale ≈ [0,1]), NOT absolute Newtons.

Metric ordering:
  * primary   — MAE, RMSE, Pearson correlation (continuous time-series response).
  * secondary — R².
The same metrics and loss apply unchanged after a future FSR→Newton calibration —
only the label scale (``adc_response_scale``) changes.

The wrapped ``ForcePredictionModule`` is stored as ``self.model`` so its
parameters appear under ``model.network.*`` — matching the released
``state_dict``. The network object is **not** saved into the checkpoint
hyperparameters, so re-trained checkpoints stay free of pickled module classes.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import pytorch_lightning as pl
import torch
from torch import nn

log = logging.getLogger(__name__)


class Emg2ForceModule(pl.LightningModule):
    def __init__(self, network: nn.Module, lr: float = 1e-4, weight_decay: float = 1e-2,
                 use_scheduler: bool = False, warmup_epochs: int = 10,
                 max_epochs: int = 300, min_lr: float = 1e-6):
        super().__init__()
        self.save_hyperparameters(ignore=["network"])
        self.model = network
        self.mae_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        # Epoch-level accumulators for exact MAE / MSE / RMSE / R² / Pearson.
        self._metric_accum = {s: self._new_acc() for s in ("train", "val", "test")}

    @staticmethod
    def _new_acc() -> dict[str, float]:
        return {"n": 0.0, "sum_abs": 0.0, "sum_sq": 0.0,
                "sum_y": 0.0, "sum_y2": 0.0,
                "sum_x": 0.0, "sum_x2": 0.0, "sum_xy": 0.0}

    def forward(self, batch: Mapping[str, torch.Tensor]):
        return self.model(batch, provide_initial_pos=False)

    def _step(self, batch: Mapping[str, torch.Tensor], stage: str) -> torch.Tensor:
        preds, targets, _ = self.forward(batch)
        assert torch.isfinite(preds).all(), "NaN/Inf in prediction"
        assert torch.isfinite(targets).all(), "NaN/Inf in target"
        mae = self.mae_loss(preds, targets)
        mse = self.mse_loss(preds, targets)
        loss = mae + 0.01 * mse
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        # Accumulate exact epoch statistics (weighted by element count).
        acc = self._metric_accum[stage]
        n = float(preds.numel())
        pred = preds.detach()
        tgt = targets.detach()
        acc["n"] += n
        acc["sum_abs"] += mae.item() * n
        acc["sum_sq"] += mse.item() * n
        acc["sum_y"] += tgt.sum().item()
        acc["sum_y2"] += (tgt ** 2).sum().item()
        acc["sum_x"] += pred.sum().item()
        acc["sum_x2"] += (pred ** 2).sum().item()
        acc["sum_xy"] += (pred * tgt).sum().item()
        return loss

    def _log_epoch_metrics(self, stage: str) -> None:
        acc = self._metric_accum[stage]
        n = acc["n"]
        if n <= 0:
            return
        mae = acc["sum_abs"] / n
        mse = acc["sum_sq"] / n
        rmse = mse ** 0.5
        ss_tot = acc["sum_y2"] - acc["sum_y"] ** 2 / n
        r2 = 1.0 - acc["sum_sq"] / ss_tot if ss_tot > 1e-12 else float("nan")
        # Pearson correlation (continuous time-series response prediction).
        sx, sx2 = acc["sum_x"], acc["sum_x2"]
        sy, sy2, sxy = acc["sum_y"], acc["sum_y2"], acc["sum_xy"]
        cov = sxy - sx * sy / n
        var_x = sx2 - sx * sx / n
        var_y = sy2 - sy * sy / n
        denom = (var_x * var_y) ** 0.5
        pearson = cov / denom if denom > 1e-12 else float("nan")
        prog = stage == "val"
        # Primary metrics (prog_bar): MAE, RMSE, Pearson correlation.
        self.log(f"{stage}_mae", mae, on_step=False, on_epoch=True, prog_bar=prog)
        self.log(f"{stage}_rmse", rmse, on_step=False, on_epoch=True, prog_bar=prog)
        self.log(f"{stage}_pearson", pearson, on_step=False, on_epoch=True, prog_bar=prog)
        # Secondary metric: R² (and internal MSE).
        self.log(f"{stage}_r2", r2, on_step=False, on_epoch=True)
        self.log(f"{stage}_mse", mse, on_step=False, on_epoch=True)
        self._metric_accum[stage] = self._new_acc()

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    def on_train_epoch_end(self):
        self._log_epoch_metrics("train")

    def on_validation_epoch_end(self):
        self._log_epoch_metrics("val")

    def on_test_epoch_end(self):
        self._log_epoch_metrics("test")

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr,
                                weight_decay=self.hparams.weight_decay)
        if not self.hparams.use_scheduler:
            return opt
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
        warmup = LinearLR(opt, start_factor=1e-2, end_factor=1.0,
                          total_iters=self.hparams.warmup_epochs)
        cosine = CosineAnnealingLR(opt, T_max=max(1, self.hparams.max_epochs - self.hparams.warmup_epochs),
                                   eta_min=self.hparams.min_lr)
        sched = SequentialLR(opt, schedulers=[warmup, cosine],
                             milestones=[self.hparams.warmup_epochs])
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}
