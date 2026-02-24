#!/usr/bin/env python3
#
# LightningModule for DIRESA
# License: MIT
#
import logging
from typing import Optional

import torch
import torch.nn as nn
from lightning import LightningModule
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch.optim import Adam

from diresa_torch.arch.models import Diresa
from diresa_torch.losses.loss_funcs import LatentCovLoss
from diresa_torch.training.trainer import order_diresa
from diresa_torch.utils.utils import save_diresa, load_diresa


class DiresaModule(LightningModule):
    """
    PyTorch Lightning wrapper for DIRESA.

    Supports two training modes:
      - Joint training (staged_training=False): all three losses (reconstruction,
        covariance, distance) are optimised end-to-end in every step.
      - Staged training (staged_training=True): the encoder is trained first for
        ``encoder_epochs`` epochs with covariance + distance losses only, then
        frozen while the decoder is trained with reconstruction loss only for
        the remaining epochs.

    Twin data (needed for the distance loss) can be supplied in two ways:
      1. The dataloader yields a tuple ``(data, twin)`` and ``user_shuffle=True``.
      2. The dataloader yields a single tensor and ``user_shuffle=False`` — a
         twin batch is created automatically by shuffling along the batch dim.
    """

    def __init__(
        self,
        # --- architecture ---
        input_shape: list[int] = [1, 48, 96],
        stack: list[int] = [1, 1, 1, 1],
        stack_filters: list[int] = [256, 128, 64, 32],
        kernel_size: list[int] = [3, 3],
        dense_units: list[int] = [16],
        activation: nn.Module = None,  # Hydra instantiates this via _target_
        # --- training ---
        lr: float = 1e-3,
        staged_training: bool = False,
        encoder_epochs: int = 10,
        user_shuffle: bool = False,
        # --- losses ---
        recon_loss_weight: float = 1.0,
        cov_loss_weight: float = 0.3,
        dist_loss_weight: float = 1.0,
        recon_loss_fn: Optional[nn.Module] = None,
        cov_loss_fn: Optional[nn.Module] = None,
        dist_loss_fn: Optional[nn.Module] = None,
        # --- data filters ---
        input_filter: Optional[callable] = None,
        target_filter: Optional[callable] = None,
        # --- misc ---
        model_weights: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        # ── Resolve activation ────────────────────────────────────────
        if activation is None:
            activation = nn.ReLU()

        # ── Model ─────────────────────────────────────────────────────
        self.diresa = Diresa.from_hyper_param(
            input_shape=input_shape,
            stack=stack,
            stack_filters=stack_filters,
            kernel_size=kernel_size,
            dense_units=dense_units,
            activation=activation,
        )
        if model_weights is not None:
            self.diresa = load_diresa(model_weights)

        # ── Loss functions ────────────────────────────────────────────
        # Users can inject custom loss modules via config; sensible defaults otherwise.
        self.recon_loss_fn = recon_loss_fn or nn.MSELoss()
        self.cov_loss_fn = cov_loss_fn or LatentCovLoss()
        self.dist_loss_fn = dist_loss_fn or nn.MSELoss()

        # Ordered: [recon, cov, dist]
        self.loss_weights = [recon_loss_weight, cov_loss_weight, dist_loss_weight]

        # ── Filters ───────────────────────────────────────────────────
        self._input_filter = input_filter or (lambda x: x)
        self._target_filter = target_filter or (lambda x: x)

        # ── Staged training state ─────────────────────────────────────
        self._encoder_frozen = False

    # ════════════════════════════════════════════════════════════════════
    #  Helpers
    # ════════════════════════════════════════════════════════════════════

    def _unpack_batch(self, batch):
        """
        Return (data, twin_data).

        If user_shuffle=True the dataloader yields (data, twin).
        Otherwise we create a twin by shuffling the batch dimension.
        """
        if self.hparams.user_shuffle:
            data, twin = batch
        else:
            data = batch
            perm = torch.randperm(data.size(0), device=data.device)
            twin = data[perm]
        return data, twin

    def _compute_losses(self, outputs, targets, criteria, weights):
        """Mirror of the original __compute_losses helper."""
        individual = [c(o, t) for c, o, t in zip(criteria, outputs, targets)]
        weighted = [w * l for w, l in zip(weights, individual)]
        total = torch.stack(weighted).sum()
        return individual, total

    def _freeze_encoder(self):
        """Freeze encoder weights for the decoder phase of staged training."""
        for param in self.diresa.base_encoder.parameters():
            param.requires_grad = False
        self._encoder_frozen = True
        logging.info("Staged training: encoder frozen, switching to decoder phase.")

    def _unfreeze_encoder(self):
        """Restore encoder gradients (useful for re-training / fine-tuning)."""
        for param in self.diresa.base_encoder.parameters():
            param.requires_grad = True
        self._encoder_frozen = False

    @property
    def _in_encoder_phase(self) -> bool:
        """True while we should still be training the encoder in staged mode."""
        return (
            self.hparams.staged_training
            and self.current_epoch < self.hparams.encoder_epochs
        )

    @property
    def _in_decoder_phase(self) -> bool:
        """True once we've switched to training the decoder in staged mode."""
        return (
            self.hparams.staged_training
            and self.current_epoch >= self.hparams.encoder_epochs
        )

    # ════════════════════════════════════════════════════════════════════
    #  Lightning hooks
    # ════════════════════════════════════════════════════════════════════

    def on_train_epoch_start(self) -> None:
        """Handle the encoder → decoder phase transition in staged training."""
        if not self.hparams.staged_training:
            return

        # Transition point: first decoder epoch
        if self.current_epoch == self.hparams.encoder_epochs and not self._encoder_frozen:
            self._freeze_encoder()

    # ════════════════════════════════════════════════════════════════════
    #  Forward
    # ════════════════════════════════════════════════════════════════════

    def forward(self, x, twin=None):
        """Full forward pass (reconstruction + latent + distance)."""
        if twin is not None:
            return self.diresa.forward(x, twin)
        return self.diresa.forward(x)

    # ════════════════════════════════════════════════════════════════════
    #  Training step
    # ════════════════════════════════════════════════════════════════════

    def training_step(self, batch, batch_idx):
        data, twin = self._unpack_batch(batch)
        input_data = self._input_filter(data)
        input_twin = self._input_filter(twin)
        target_data = self._target_filter(data)

        # ── Staged: encoder phase (cov + dist only) ─────────────────
        if self._in_encoder_phase:
            outputs = self.diresa._encode_with_distance(input_data, input_twin)
            targets = (None, None)
            criteria = [self.cov_loss_fn, self.dist_loss_fn]
            weights = self.loss_weights[1:]
            prefix = "encoder"

        # ── Staged: decoder phase (recon only) ──────────────────────
        elif self._in_decoder_phase:
            latent = self.diresa.base_encoder(input_data)
            recon = self.diresa.base_decoder(latent)
            outputs = (recon,)
            targets = (target_data,)
            criteria = [self.recon_loss_fn]
            weights = self.loss_weights[:1]
            prefix = "decoder"

        # ── Joint training (all three losses) ───────────────────────
        else:
            outputs = self.diresa.forward(input_data, input_twin)
            targets = (target_data, None, None)
            criteria = [self.recon_loss_fn, self.cov_loss_fn, self.dist_loss_fn]
            weights = self.loss_weights
            prefix = "joint"

        individual_losses, total_loss = self._compute_losses(
            outputs, targets, criteria, weights
        )

        # ── Logging ─────────────────────────────────────────────────
        loss_names = ["recon", "cov", "dist"]
        if self._in_encoder_phase:
            loss_names = ["cov", "dist"]
        elif self._in_decoder_phase:
            loss_names = ["recon"]

        for name, loss_val in zip(loss_names, individual_losses):
            self.log(
                f"train/{prefix}_{name}_loss",
                loss_val,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )
        self.log(
            f"train/{prefix}_total_loss",
            total_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        return total_loss

    # ════════════════════════════════════════════════════════════════════
    #  Validation step
    # ════════════════════════════════════════════════════════════════════

    def validation_step(self, batch, batch_idx):
        data, twin = self._unpack_batch(batch)
        input_data = self._input_filter(data)
        input_twin = self._input_filter(twin)
        target_data = self._target_filter(data)

        outputs = self.diresa.forward(input_data, input_twin)
        targets = (target_data, None, None)
        criteria = [self.recon_loss_fn, self.cov_loss_fn, self.dist_loss_fn]

        individual_losses, total_loss = self._compute_losses(
            outputs, targets, criteria, self.loss_weights
        )

        for name, loss_val in zip(["recon", "cov", "dist"], individual_losses):
            self.log(f"val/{name}_loss", loss_val, on_step=False, on_epoch=True)
        self.log("val/total_loss", total_loss, on_step=False, on_epoch=True, prog_bar=True)

        return total_loss

    # ════════════════════════════════════════════════════════════════════
    #  Test step
    # ════════════════════════════════════════════════════════════════════

    def test_step(self, batch, batch_idx):
        data, twin = self._unpack_batch(batch)
        input_data = self._input_filter(data)
        input_twin = self._input_filter(twin)
        target_data = self._target_filter(data)

        outputs = self.diresa.forward(input_data, input_twin)
        targets = (target_data, None, None)
        criteria = [self.recon_loss_fn, self.cov_loss_fn, self.dist_loss_fn]

        individual_losses, total_loss = self._compute_losses(
            outputs, targets, criteria, self.loss_weights
        )

        for name, loss_val in zip(["recon", "cov", "dist"], individual_losses):
            self.log(f"test/{name}_loss", loss_val, on_step=False, on_epoch=True)
        self.log("test/total_loss", total_loss, on_step=False, on_epoch=True)

        return total_loss

    # ════════════════════════════════════════════════════════════════════
    #  Predict step (fast inference — reconstruction only)
    # ════════════════════════════════════════════════════════════════════

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """Fast inference: encoder → decoder, no distance/covariance overhead."""
        if self.hparams.user_shuffle:
            data, _ = batch
        else:
            data = batch
        input_data = self._input_filter(data)
        return self.diresa.fast_eval(input_data)

    # ════════════════════════════════════════════════════════════════════
    #  Optimizer
    # ════════════════════════════════════════════════════════════════════

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return Adam(self.diresa.parameters(), lr=self.hparams.lr)

    # ════════════════════════════════════════════════════════════════════
    #  Convenience methods (ordering, save/load)
    # ════════════════════════════════════════════════════════════════════

    def compute_ordering(self, data_loader, cumul=False):
        """
        Wrapper around order_diresa — ranks latent dimensions by
        explanatory power (R²) and stores the result in the ordering layer.
        """
        return order_diresa(
            model=self.diresa,
            data_loader=data_loader,
            cumul=cumul,
            input_filter=self._input_filter,
            target_filter=self._target_filter,
        )

    def save_model(self, path: str):
        save_diresa(self.diresa, path)

    def load_model(self, path: str):
        self.diresa = load_diresa(path)
