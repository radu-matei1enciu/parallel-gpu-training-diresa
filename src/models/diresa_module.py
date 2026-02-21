#!/usr/bin/env python3
#
# LightningModule for DIRESA
# License: MIT
#

import logging
import torch
import torch.nn as nn
from lightning import LightningModule
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch.optim import Adam
from diresa_torch.arch.models import Diresa
from diresa_torch.training.trainer import evaluate_diresa, order_diresa
from diresa_torch.losses.loss_funcs import LatentCovLoss
from diresa_torch.utils.utils import save_diresa, load_diresa


class DiresaModule(LightningModule):
    def __init__(
            self,
            optimizer: torch.optim.Optimizer,
            train: bool = True,
            model_weights: str | None = None,
            epochs: int = 1,
            input_shape: list[int] = [1, 48, 96],
            staged_training: bool = False,
            user_shuffle: bool = False,
            stack: list[int] = [1, 1, 1, 1],
            stack_filters: list[int] = [256, 128, 64, 32],
            kernel_size: list[int] = [3, 3],
            dense_units: list[int] = [16],
            activation: str = "${as_class:nn.ReLU()}",
            num_workers: int = 0,
            batch_size: int = 128,
            dist_loss_fc: str = "${as_class:MSEDistLoss()}",
            recon_loss_weight: float = 1.0,
            cov_loss_weight: float = 0.3,
            dist_loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.diresa = Diresa.from_hyper_param(
            input_shape=self.hparams.input_shape,
            stack=self.hparams.stack,
            stack_filters=self.hparams.stack_filters,
            kernel_size=self.hparams.kernel_size,
            dense_units=self.hparams.dense_units,
            activation=self.hparams.activation,
        )



    def setup(self, stage: str) -> None:
        pass

    def training_step(self, batch, batch_idx):
        pass

    def validation_step(self, batch, batch_idx):
        pass

    def test_step(self, batch, batch_idx):
        pass

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return self.hparams.optimizer(self.diresa.parameters())