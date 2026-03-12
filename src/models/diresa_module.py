#!/usr/bin/env python3
#
# LightningModule for DIRESA
import logging
from typing import Optional
import torch
import torch.nn as nn
from pytorch_lightning import LightningModule
from pytorch_lightning.utilities.types import OptimizerLRScheduler
from torch.optim import Adam
from diresa_torch.arch.models import Diresa
from diresa_torch.losses.loss_funcs import LatentCovLoss
from diresa_torch.training.trainer import order_diresa
from diresa_torch.utils.utils import load_diresa
from diresa_torch.losses.loss_funcs import MSEDistLoss

class DiresaModule(LightningModule):
    """
    PyTorch Lightning wrapper for DIRESA.

    This class encapsulates the entire training loop from trainer.py's
    train_diresa (lines 125-333), evaluate_diresa (lines 336-385),
    and predict_diresa (lines 388-414) into Lightning's hook-based system.

    Supports two training modes:
      - Joint training (staged_training=False): all three losses (reconstruction,
        covariance, distance) are optimised end-to-end in every step.
        Mirrors: trainer.py lines 314-333 (the 'else' branch of train_diresa).

      - Staged training (staged_training=True): the encoder is trained first for
        'encoder_epochs' epochs with covariance + distance losses only, then
        frozen while the decoder is trained with reconstruction loss only for
        the remaining epochs.
        Mirrors: trainer.py lines 279-312 (the 'if staged_training' branch).

    Twin data (needed for the distance loss) can be supplied in two ways:
      1. The dataloader yields a tuple '(data, twin)' and 'user_shuffle=True'.
         This mirrors the original 'train_twin_loader' parameter (trainer.py
         lines 134, 198-199, 209-212).

      2. The dataloader yields a single tensor and 'user_shuffle=False' — the
         model's own forward pass handles twin creation internally (single-arg
         call). This mirrors when train_twin_loader is None (trainer.py lines
         206-207, 282, 298-299, 316-317).

    Epoch semantics for staged training:
      The original trainer runs 'num_epochs' for the encoder, then 'num_epochs'
      for the decoder (two separate calls to __train_for_epochs at lines 285-292
      and 302-309). To replicate this, set 'encoder_epochs = N' and
      'trainer.max_epochs = 2 * N'.
    """

    def __init__(
        self,
        # --- architecture ---
        # These params are forwarded to Diresa.from_hyper_param().
        # In trainer.py, the model is constructed externally and passed in (line 126).
        # Here Hydra + the module handle construction.
        input_shape: list[int] = [1, 48, 96],
        stack: list[int] = [1, 1, 1, 1],
        stack_filters: list[int] = [256, 128, 64, 32],
        kernel_size: list[int] = [3, 3],
        dense_units: list[int] = [16],
        activation: nn.Module = None,       # Hydra instantiates via _target_ in yaml.

        # --- training ---
        lr: float = 1e-3,                   # Learning rate for Adam. Original accepts
                                            # any pre-configured optimizer (line 129).
        staged_training: bool = False,      # Mirrors: trainer.py line 155,
                                            # controls the if/else at line 279.
        encoder_epochs: int = 10,           # How many epochs for encoder phase.
                                            # Mirrors: trainer.py's num_epochs param
                                            # (line 130) used in the first
                                            # __train_for_epochs call (line 285).
        user_shuffle: bool = False,         # If True, dataloader yields (data, twin).
                                            # Mirrors: train_twin_loader is not None.

        # --- losses ---
        # In trainer.py, criteria and loss_weights are passed as lists (lines 128, 131).
        # Here they're broken into individual params for Hydra configurability.
        recon_loss_weight: float = 1.0,     # loss_weights[0] in trainer.py line 131.
        cov_loss_weight: float = 0.3,       # loss_weights[1].
        dist_loss_weight: float = 1.0,      # loss_weights[2].
        recon_loss_fn: Optional[nn.Module] = None,   # criteria[0] in trainer.py line 128.
        cov_loss_fn: Optional[nn.Module] = None,     # criteria[1].
        dist_loss_fn: Optional[nn.Module] = None,    # criteria[2].

        # --- data filters ---
        # Mirrors: trainer.py lines 136-137.
        # input_filter and target_filter with default lambda data: data.
        input_filter: Optional[callable] = None,
        target_filter: Optional[callable] = None,

        # --- misc ---
        model_weights: Optional[str] = None,         # Path to pretrained weights.
    ) -> None:
        super().__init__()
        # save_hyperparameters stores all __init__ args as self.hparams for
        # checkpointing and logging. We exclude non-serializable objects
        # (nn.Modules, callables) that would break pickling.
        self.save_hyperparameters(
            ignore=[
                "input_filter",      # callable — not serializable
                "target_filter",     # callable — not serializable
                "recon_loss_fn",     # nn.Module — stored as self.recon_loss_fn instead
                "cov_loss_fn",       # nn.Module — stored as self.cov_loss_fn instead
                "dist_loss_fn",      # nn.Module — stored as self.dist_loss_fn instead
                "activation",        # nn.Module — only needed during construction
            ],
            logger=False,
        )

        # ── Resolve activation ────────────────────────────────────────
        # If Hydra didn't instantiate an activation (null in yaml), default to ReLU.
        if activation is None:
            activation = nn.ReLU()

        # ── Model ─────────────────────────────────────────────────────
        # In trainer.py the model is built externally and passed to train_diresa
        # (line 126: 'model: Diresa'). Here we construct it inside the module
        # so Hydra can control the architecture from yaml.
        self.diresa = Diresa.from_hyper_param(
            input_shape=input_shape,
            stack=stack,
            stack_filters=stack_filters,
            kernel_size=kernel_size,
            dense_units=dense_units,
            activation=activation,
        )
        # Optionally load pretrained weights.
        if model_weights is not None:
            self.diresa = load_diresa(model=self.diresa, path=model_weights)

        # ── Loss functions ────────────────────────────────────────────
        # In trainer.py these are passed as 'criteria: list' (line 128) in the
        # order [ReconstructionLoss, CovarianceLoss, DistanceLoss].
        # Here we store them individually with defaults, allowing Hydra overrides.
        self.recon_loss_fn = recon_loss_fn or nn.MSELoss()   # criteria[0]
        self.cov_loss_fn = cov_loss_fn or LatentCovLoss()    # criteria[1]
        self.dist_loss_fn = dist_loss_fn or MSEDistLoss()     # criteria[2]

        # Mirrors: trainer.py line 131 'loss_weights: list = [1.0, 1.0, 1.0]'
        # Ordered [recon, cov, dist] — same indexing used in staged slicing below.
        self.loss_weights = [recon_loss_weight, cov_loss_weight, dist_loss_weight]

        # ── Filters ───────────────────────────────────────────────────
        # Mirrors: trainer.py lines 136-137:
        #   input_filter: callable = lambda data: data
        #   target_filter: callable = lambda data: data
        # _identity is a static method equivalent to the identity lambda.
        self._input_filter = input_filter or self._identity
        self._target_filter = target_filter or self._identity

        # ── Staged training state ─────────────────────────────────────
        # Tracks whether we've already frozen the encoder. In trainer.py this
        # is implicit: __set_non_trainable is called once between the two
        # __train_for_epochs calls (line 295). Here we need an explicit flag
        # because Lightning controls the epoch loop.
        self._encoder_frozen = False

    # ════════════════════════════════════════════════════════════════════
    #  Helpers
    # ════════════════════════════════════════════════════════════════════

    @staticmethod
    def _identity(x):
        """
        Identity function used as default filter.
        Mirrors: trainer.py lines 136-137  'lambda data: data'.
        """
        return x

    def _has_twin(self) -> bool:
        """
        True when the dataloader supplies an explicit twin batch.
        Mirrors the check: 'if train_twin_loader is None' (trainer.py line 206).
        user_shuffle=True  ↔  train_twin_loader is not None.
        user_shuffle=False ↔  train_twin_loader is None.
        """
        return self.hparams.user_shuffle

    def _unpack_batch(self, batch):
        """
        Return (data, twin_data | None).

        When user_shuffle=True ( train_twin_loader is not None):
          The dataloader yields (data, twin). We unpack both.
          Mirrors: trainer.py lines 209-212 where data_twin = next(iter_twin).

        When user_shuffle=False ( train_twin_loader is None):
          Return (data, None). The model's forward/encode methods will be
          called with a single argument, and the model handles twin creation
          internally via batch shuffling.
          Mirrors: trainer.py lines 206-207 where `outputs = produce_output(input_data)`
          is called with one arg.
        """
        if self._has_twin():
            data, twin = batch
            return data, twin
        # Return None for twin — model handles it internally.
        return batch, None

    def _compute_losses(self, outputs, targets, criteria, weights):
        """
        Mirrors: trainer.py lines 10-24, the __compute_losses function.

        individual = [c(o, t) for c, o, t in zip(criteria, outputs, targets)]
          > trainer.py line 20: individual_losses = [c(o, t) for c, o, t in zip(criteria, outputs, targets)]

        weighted = [w * l for w, l in zip(weights, individual)]
          > trainer.py line 21: weighted_losses = [w * l for w, l in zip(loss_weights, individual_losses)]

        total = torch.stack(weighted).sum()
          > trainer.py line 22: total_weighted_loss = torch.stack(weighted_losses).sum()

        Returns (individual_losses_list, total_weighted_scalar).
        """
        individual = [c(o, t) for c, o, t in zip(criteria, outputs, targets)]
        weighted = [w * l for w, l in zip(weights, individual)]
        total = torch.stack(weighted).sum()
        return individual, total

    def _freeze_encoder(self):
        """
        Freeze encoder weights for the decoder phase of staged training.
        Mirrors: trainer.py lines 27-29, the __set_non_trainable function,
        called at line 295: '__set_non_trainable(model.base_encoder)'.

        The original freezes all params of model.base_encoder.
        We do the same on self.diresa.base_encoder.
        """
        for param in self.diresa.base_encoder.parameters():
            param.requires_grad = False
        self._encoder_frozen = True
        logging.info("Staged training: encoder frozen, switching to decoder phase.")

    def _unfreeze_encoder(self):
        """
        Restore encoder gradients (useful for re-training / fine-tuning).
        NOT in the original trainer.py — added as a convenience for Lightning
        workflows where we might want to unfreeze and continue training.
        """
        for param in self.diresa.base_encoder.parameters():
            param.requires_grad = True
        self._encoder_frozen = False

    @property
    def _in_encoder_phase(self) -> bool:
        """
        True while we should still be training the encoder in staged mode.

        Mirrors the first half of staged training in trainer.py (lines 279-292):
        the encoder is trained for num_epochs, which here corresponds to
        epochs 0 .. encoder_epochs-1.
        """
        return (
            self.hparams.staged_training
            and self.current_epoch < self.hparams.encoder_epochs
        )

    @property
    def _in_decoder_phase(self) -> bool:
        """
        True once we've switched to training the decoder in staged mode.

        Mirrors the second half of staged training in trainer.py (lines 297-309):
        the decoder is trained for num_epochs after the encoder phase,
        which here corresponds to epochs encoder_epochs .. max_epochs-1.
        """
        return (
            self.hparams.staged_training
            and self.current_epoch >= self.hparams.encoder_epochs
        )

    # ── Produce output helpers ────────────────────────────────────────
    # These mirror the `produce_output` lambdas/closures defined in
    # train_diresa. The original defines them conditionally based on
    # whether train_twin_loader is None (single-arg vs two-arg call).

    def _produce_output_joint(self, input_data, input_twin):
        """
        Joint training: full forward pass > (reconstructed, latent, dist).

        Mirrors trainer.py lines 316-319:
          if train_twin_loader is None:
              def produce_output(data): return model.forward(data)
          else:
              def produce_output(data, twin_data): return model.forward(data, twin_data)
        """
        if input_twin is not None:
            return self.diresa.forward(input_data, input_twin)
        return self.diresa.forward(input_data)

    def _produce_output_encoder(self, input_data, input_twin):
        """
        Encoder phase: encode + distance > (latent, dist).

        Mirrors trainer.py lines 281-284:
          if train_twin_loader is None:
              def produce_output(data): return model._encode_with_distance(data)
          else:
              def produce_output(data, twin_data): return model._encode_with_distance(data, twin_data)
        """
        if input_twin is not None:
            return self.diresa._encode_with_distance(input_data, input_twin)
        return self.diresa._encode_with_distance(input_data)

    def _produce_output_decoder(self, input_data, input_twin):
        """
        Decoder phase: encoder (frozen) > decoder > (recon,).
        Twin data is irrelevant here (only reconstruction loss is used).

        Mirrors trainer.py lines 298-301:
          if train_twin_loader is None:
              def produce_output(data): return model.base_decoder(model.base_encoder(data))
          else:
              def produce_output(data, _): return model.base_decoder(model.base_encoder(data))

        Note: original's `_` in the else branch explicitly ignores the twin.
        We do the same by not using input_twin.

        Returns a 1-tuple (recon,) so it can be zipped with criteria=[(recon_loss,)]
        and targets=[(target_data,)] in _compute_losses.
        """
        return (self.diresa.base_decoder(self.diresa.base_encoder(input_data)),)

    # ════════════════════════════════════════════════════════════════════
    #  Lightning hooks
    # ════════════════════════════════════════════════════════════════════

    def on_train_epoch_start(self) -> None:
        """
        Handle the encoder > decoder phase transition in staged training.

        Mirrors trainer.py line 295:
          __set_non_trainable(model.base_encoder)
        which is called once, between the two __train_for_epochs calls.

        In Lightning we don't have two sequential training loops, so instead
        we detect the transition point (epoch == encoder_epochs) and freeze
        at the start of that epoch. The 'not self._encoder_frozen' guard
        ensures this only fires once.
        """
        if not self.hparams.staged_training:
            return

        if self.current_epoch == self.hparams.encoder_epochs and not self._encoder_frozen:
            self._freeze_encoder()

    # ════════════════════════════════════════════════════════════════════
    #  Forward
    # ════════════════════════════════════════════════════════════════════

    def forward(self, x, twin=None):
        """
        Full forward pass (reconstruction + latent + distance).
        This is the public-facing forward for use outside of training
        (e.g. scripting, tracing, manual inference).

        Mirrors the produce_output lambdas in joint mode (trainer.py lines 316-319).
        """
        if twin is not None:
            return self.diresa.forward(x, twin)
        return self.diresa.forward(x)

    # ════════════════════════════════════════════════════════════════════
    #  Shared step logic
    # ════════════════════════════════════════════════════════════════════

    def _phase_config(self, input_data, input_twin, target_data):
        """
        Return (outputs, targets, criteria, weights, prefix, loss_names) for
        the current training phase. Used by both training_step and
        validation_step to guarantee phase-matched evaluation.

        WHY THIS EXISTS:
        In trainer.py, __train_for_epochs (lines 167-272) is the inner training
        loop. It calls __evaluate (lines 248-259) for validation using the
        SAME produce_output, produce_target, criteria, and loss_weights that
        were passed in for training. This means validation during the encoder
        phase only evaluates cov+dist, and validation during the decoder phase
        only evaluates recon.

        By extracting phase logic into _phase_config and calling it from BOTH
        training_step and validation_step, we replicate this exact behavior.
        """

        # ── Staged: encoder phase (cov + dist only) ─────────────────
        # Mirrors trainer.py lines 281-292:
        #   produce_output = model._encode_with_distance
        #   produce_target = lambda _: (None, None)
        #   criteria = criteria[1:]        (cov and dist)
        #   loss_weights = loss_weights[1:]
        if self._in_encoder_phase:
            outputs = self._produce_output_encoder(input_data, input_twin)
            targets = (None, None)                       # lambda _: (None, None)   [line 288]
            criteria = [self.cov_loss_fn, self.dist_loss_fn]  # criteria[1:]        [line 289]
            weights = self.loss_weights[1:]               # loss_weights[1:]        [line 289]
            prefix = "encoder"                            # prepend_log="Encoder"   [line 291]
            loss_names = ["cov", "dist"]

        # ── Staged: decoder phase (recon only) ──────────────────────
        # Mirrors trainer.py lines 298-309:
        #   produce_output = model.base_decoder(model.base_encoder(data))
        #   produce_target = lambda data: data
        #   criteria = criteria[:1]        (recon only)
        #   loss_weights = loss_weights[:1]
        elif self._in_decoder_phase:
            outputs = self._produce_output_decoder(input_data, input_twin)
            targets = (target_data,)                     # lambda data: data        [line 305]
            criteria = [self.recon_loss_fn]               # criteria[:1]            [line 305]
            weights = self.loss_weights[:1]               # loss_weights[:1]        [line 306]
            prefix = "decoder"                            # prepend_log="Decoder"   [line 308]
            loss_names = ["recon"]

        # ── Joint training (all three losses) ───────────────────────
        # Mirrors trainer.py lines 316-327:
        #   produce_output = model.forward
        #   produce_target = lambda data: (data, None, None)
        #   criteria = criteria           (all three)
        #   loss_weights = loss_weights   (all three)
        else:
            outputs = self._produce_output_joint(input_data, input_twin)
            targets = (target_data, None, None)          # lambda data: (data, None, None)  [line 321]
            criteria = [self.recon_loss_fn, self.cov_loss_fn, self.dist_loss_fn]  # all 3
            weights = self.loss_weights                   # all 3 weights
            prefix = "joint"                              # prepend_log="Encoder_Decoder"  [line 326]
            loss_names = ["recon", "cov", "dist"]

        return outputs, targets, criteria, weights, prefix, loss_names

    # ════════════════════════════════════════════════════════════════════
    #  Training step
    # ════════════════════════════════════════════════════════════════════

    def training_step(self, batch, batch_idx):
        """
        Single training step. Mirrors the inner 'for data in train_loader' loop
        inside __train_for_epochs (trainer.py lines 202-233).

        Lightning handles:
          - model.train(True)        → trainer.py line 201
          - optimizer.zero_grad()    → trainer.py line 217
          - loss.backward()          → trainer.py line 224
          - optimizer.step()         → trainer.py line 226
          - epoch averaging          → trainer.py lines 240-243 (Lightning does
                                       this automatically with on_epoch=True)
        """
        # ── Unpack batch ────────────────────────────────────────────
        # Mirrors: trainer.py lines 202-212.
        # 'data = data.to(device)' is handled by Lightning's device placement.
        data, twin = self._unpack_batch(batch)

        # 'input_data = input_filter(data)' > trainer.py line 204.
        input_data = self._input_filter(data)

        # 'input_data_twin = input_filter(data_twin)' > trainer.py line 211.
        # Only applied when twin is not None (mirrors the 'else' branch at line 209).
        input_twin = self._input_filter(twin) if twin is not None else None

        # 'target_data = target_filter(data)' → trainer.py line 214.
        target_data = self._target_filter(data)

        # ── Get phase-specific config ───────────────────────────────
        # This replaces the three separate if/else blocks in train_diresa
        # (lines 279-327) that set up produce_output, produce_target,
        # criteria, and loss_weights before calling __train_for_epochs.
        outputs, targets, criteria, weights, prefix, loss_names = self._phase_config(
            input_data, input_twin, target_data
        )

        # ── Compute losses ──────────────────────────────────────────
        # Mirrors: trainer.py lines 218-220:
        #   outputs_losses, loss = __compute_losses(outputs, target, criteria, loss_weights)
        individual_losses, total_loss = self._compute_losses(
            outputs, targets, criteria, weights
        )

        # ── Logging ─────────────────────────────────────────────────
        # Mirrors: trainer.py lines 267-270 where each epoch's avg losses
        # are logged via logging.info. Lightning's self.log with on_epoch=True
        # handles the averaging automatically.
        # The original uses __loss_string_repr (lines 32-52) to generate names
        # like "ReconMSELoss()_train". Here we use cleaner names for Lightning's
        # logging system.
        for name, loss_val in zip(loss_names, individual_losses):
            self.log(
                f"train/{name}_loss",
                loss_val,
                sync_dist=True,
                on_step=False,       # Don't log every batch (matches original which
                on_epoch=True,       # only logs epoch averages at line 270).
                prog_bar=False,
            )
        # The total weighted loss.
        # Mirrors the "WeightedLoss" entry in __loss_string_repr (line 40).
        self.log(
            f"train/total_loss",
            total_loss,
            sync_dist=True,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        # Returning total_loss tells Lightning to call loss.backward() and
        # optimizer.step() — mirrors trainer.py lines 224-226.
        return total_loss

    # ════════════════════════════════════════════════════════════════════
    #  Validation step
    # ════════════════════════════════════════════════════════════════════

    def validation_step(self, batch, batch_idx):
        """
        Phase-matched validation step.

        Mirrors: the __evaluate call inside __train_for_epochs at trainer.py
        lines 246-264.  the original calls __evaluate with the
        SAME produce_output, produce_target, criteria, and loss_weights
        that are active for the current training phase:

          val_dict = __evaluate(
              produce_output=produce_output,    < same as training
              produce_target=produce_target,    < same as training
              criteria=criteria,                < same as training
              loss_weights=loss_weights,        < same as training
              ...
              loss_suffix="_val",
          )

        By calling _phase_config here (same as in training_step), we get
        the exact same criteria/weights/outputs for the current phase.

        Lightning handles torch.no_grad() automatically for validation_step.
        This mirrors: trainer.py line 90 'with torch.no_grad():' inside __evaluate.
        """
        # Same data unpacking as training_step.
        # Mirrors: __evaluate lines 91-101.
        data, twin = self._unpack_batch(batch)
        input_data = self._input_filter(data)          # line 93: input_data = input_filter(data)
        input_twin = self._input_filter(twin) if twin is not None else None  # line 100
        target_data = self._target_filter(data)        # line 103: target_data = target_filter(data)

        # Get the SAME phase config as training
        outputs, targets, criteria, weights, prefix, loss_names = self._phase_config(
            input_data, input_twin, target_data
        )

        # Mirrors: __evaluate lines 107-109:
        #   outputs_losses, loss = __compute_losses(outputs, targets, criteria, loss_weights)
        individual_losses, total_loss = self._compute_losses(
            outputs, targets, criteria, weights
        )

        # Mirrors: __evaluate lines 118-120 where avg_losses are computed and
        # returned as a dict. Lightning handles averaging via on_epoch=True.
        # The "_val" suffix mirrors loss_suffix="_val" at trainer.py line 258.
        for name, loss_val in zip(loss_names, individual_losses):
            self.log(f"val/{name}_loss", loss_val, sync_dist=True, on_step=False, on_epoch=True)
        self.log(f"val/total_loss", total_loss, sync_dist=True, on_step=False, on_epoch=True, prog_bar=True)

        return total_loss

    # ════════════════════════════════════════════════════════════════════
    #  Test step
    # ════════════════════════════════════════════════════════════════════

    def test_step(self, batch, batch_idx):
        """
        Full-model evaluation with all 3 criteria.

        Mirrors: evaluate_diresa (trainer.py lines 336-385).

        Key difference from validation_step: evaluate_diresa ALWAYS uses all
        3 criteria regardless of training phase:
          assert len(criteria) == 3    > trainer.py line 359-361
          produce_output = model.forward(data)  > lines 367-369
          produce_target = lambda data: (data, None, None)  > line 373

        This is the post-training evaluation function, so it always does
        the full forward pass.
        """
        # Mirrors: evaluate_diresa lines 363-380.
        data, twin = self._unpack_batch(batch)
        input_data = self._input_filter(data)
        input_twin = self._input_filter(twin) if twin is not None else None
        target_data = self._target_filter(data)

        # Always full forward — mirrors lines 367-369:
        #   def produce_output(data): return model.forward(data)
        #   def produce_output(data, twin_data): return model.forward(data, twin_data)
        outputs = self._produce_output_joint(input_data, input_twin)

        # targets = (data, None, None) — mirrors line 373:
        #   produce_target=lambda data: (data, None, None)
        targets = (target_data, None, None)

        # All 3 criteria — mirrors the assert at line 359-361.
        criteria = [self.recon_loss_fn, self.cov_loss_fn, self.dist_loss_fn]

        # Mirrors: __evaluate call at lines 370-382.
        individual_losses, total_loss = self._compute_losses(
            outputs, targets, criteria, self.loss_weights
        )

        # loss_suffix="_eval" in the original (line 381).
        # Here we use "test/" prefix for Lightning convention.
        for name, loss_val in zip(["recon", "cov", "dist"], individual_losses):
            self.log(f"test/{name}_loss", loss_val, sync_dist=True, on_step=False, on_epoch=True)
        self.log("test/total_loss", total_loss, sync_dist=True, on_step=False, on_epoch=True)

        return total_loss

    # ════════════════════════════════════════════════════════════════════
    #  Predict step
    # ════════════════════════════════════════════════════════════════════

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """
        Fast inference: encoder → decoder, no distance/covariance overhead.

        Mirrors: predict_diresa (trainer.py lines 388-414).

        The original:
          model.eval()                              < Lightning does this automatically
          with torch.no_grad():                     < Lightning does this automatically
              for data in data_loader:
                  data = data.to(device)            < Lightning handles device
                  input_data = input_filter(data)   < line 410
                  outputs = model.fast_eval(input_data)  < line 411
                  predictions.append(outputs.cpu())      < line 412
          return torch.cat(predictions, dim=0)      < Lightning concatenates automatically

        Lightning's Trainer.predict() handles the loop, device, no_grad,
        and concatenation. We just need to process one batch.
        """
        # predict_diresa doesn't use twin data at all (no distance/cov needed).
        # We just need to extract the data tensor from the batch.
        if self._has_twin():
            data, _ = batch         # Discard twin — not needed for fast_eval.
        else:
            data = batch

        # Mirrors: trainer.py line 410: input_data = input_filter(data)
        input_data = self._input_filter(data)

        # Mirrors: trainer.py line 411: outputs = model.fast_eval(input_data)
        # fast_eval skips distance and covariance computation for speed.
        return self.diresa.fast_eval(input_data)

    # ════════════════════════════════════════════════════════════════════
    #  Optimizer
    # ════════════════════════════════════════════════════════════════════

    def configure_optimizers(self) -> OptimizerLRScheduler:
        """
        Return the optimizer for Lightning's training loop.

        In trainer.py the optimizer is passed in externally (line 129):
          optimizer: torch.optim.Optimizer
        and used at lines 217 and 226:
          optimizer.zero_grad()
          optimizer.step()

        Here we hardcode Adam but make lr configurable via Hydra.
        Lightning calls optimizer.zero_grad(), loss.backward(), and
        optimizer.step() automatically.
        """
        return Adam(self.diresa.parameters(), lr=self.hparams.lr)

    # ════════════════════════════════════════════════════════════════════
    #  Convenience methods (ordering)
    # ════════════════════════════════════════════════════════════════════

    def compute_ordering(self, data_loader, cumul=False):
        """
        Wrapper around order_diresa — ranks latent dimensions by
        explanatory power (R²) and stores the result in the ordering layer.

        Mirrors: order_diresa (trainer.py lines 417-527) in its entirety.
        We reuse the original function directly rather than reimplementing it,
        since it's a standalone post-training utility that:
          1. Computes R² per latent dimension (lines 446-470)
          2. Sorts by R² descending (line 475)
          3. Optionally does cumulative iterative selection (lines 482-521)
          4. Writes the ordering into model.ordering_layer.order (line 524)

        The input_filter and target_filter are passed through to match
        whatever filtering was used during training.
        """
        return order_diresa(
            model=self.diresa,
            data_loader=data_loader,
            cumul=cumul,
            input_filter=self._input_filter,
            target_filter=self._target_filter,
        )