#!/usr/bin/env python3
#
# LightningModule for DIRESA
# License: MIT
#

import logging
import torch
import torch.nn as nn
from lightning import LightningModule
from torch.optim import Adam
from diresa_torch.arch.models import Diresa
from diresa_torch.training.trainer import evaluate_diresa, order_diresa
from diresa_torch.losses.loss_funcs import LatentCovLoss
from diresa_torch.utils.utils import save_diresa, load_diresa


class DiresaModule(LightningModule):
    def __init__(self, model_cfg: dict) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.model_cfg = model_cfg

        # Define DIRESA model
        self.diresa = Diresa.from_hyper_param(
            input_shape=model_cfg["input_shape"],
            stack=model_cfg["stack"],
            stack_filters=model_cfg["stack_filters"],
            kernel_size=model_cfg["kernel_size"],
            dense_units=model_cfg["dense_units"],
            activation=model_cfg["activation"],
        )

        if model_cfg["model_weights"] is not None:
            self.diresa = load_diresa(model=self.diresa, path=model_cfg["model_weights"])

        # Losses
        self.recon_loss = nn.MSELoss()
        self.cov_loss = LatentCovLoss()
        self.dist_loss = model_cfg["dist_loss_fc"]

        self.loss_weights = [
            model_cfg["recon_loss_weight"],
            model_cfg["cov_loss_weight"],
            model_cfg["dist_loss_weight"],
        ]

        # Staged training state
        self.staged_training = model_cfg["staged_training"]
        self.user_shuffle = model_cfg["user_shuffle"]

    def forward(self, x):
        return self.diresa(x)

    def _compute_loss(self, batch, twin_batch=None, stage="train"):
        recon, latent = self.diresa(batch)

        # Reconstruction loss
        l_recon = self.recon_loss(recon, batch)

        # Covariance loss
        l_cov = self.cov_loss(latent)

        # Distance loss (twin)
        if twin_batch is not None:
            _, twin_latent = self.diresa(twin_batch)
            l_dist = self.dist_loss(latent, twin_latent)
        else:
            l_dist = torch.tensor(0.0, device=self.device)

        # Staged training: only recon + cov in early epochs, add dist later
        if self.staged_training and self.current_epoch == 0:
            total = self.loss_weights[0] * l_recon + self.loss_weights[1] * l_cov
        else:
            total = (
                self.loss_weights[0] * l_recon
                + self.loss_weights[1] * l_cov
                + self.loss_weights[2] * l_dist
            )

        self.log(f"{stage}/recon_loss", l_recon, prog_bar=False)
        self.log(f"{stage}/cov_loss", l_cov, prog_bar=False)
        self.log(f"{stage}/dist_loss", l_dist, prog_bar=False)
        self.log(f"{stage}/total_loss", total, prog_bar=True)

        return total

    def training_step(self, batch, batch_idx):
        return self._compute_loss(batch, twin_batch=None, stage="train")

    def validation_step(self, batch, batch_idx):
        self._compute_loss(batch, twin_batch=None, stage="val")

    def test_step(self, batch, batch_idx):
        self._compute_loss(batch, twin_batch=None, stage="test")

    def on_test_end(self):
        # Order DIRESA latent dimensions by explained variance
        test_loader = self.trainer.test_dataloaders
        logging.info(order_diresa(model=self.diresa, data_loader=test_loader))

        # Save model
        save_diresa(model=self.diresa, path="diresa.pt")
        logging.info("Model saved to diresa.pt")

    def configure_optimizers(self):
        return Adam(self.diresa.parameters(), lr=self.model_cfg["learning_rate"])