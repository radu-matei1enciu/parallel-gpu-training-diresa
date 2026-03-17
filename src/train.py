#!/usr/bin/env python3

from typing import Any, Dict, List, Optional, Tuple
import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
import hydra
import pytorch_lightning as L
import rootutils
from pytorch_lightning import Callback, LightningDataModule, LightningModule, Trainer
from pytorch_lightning.loggers import Logger
from omegaconf import DictConfig
from torch import set_float32_matmul_precision
import wandb
import os


def init_shared_wandb(cfg: DictConfig):
    """Initialize W&B shared mode on every rank/node for system graphs in one run."""
    # Get ranks from launcher env (srun propagates these)
    global_rank = int(os.environ.get("SLURM_PROCID", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    node_rank = int(os.environ.get("SLURM_NODEID", 0))  # Node index for multi-node

    # Unique label per GPU: node0-rank2-gpu0
    x_label = f"node{node_rank}-rank{global_rank}-gpu{local_rank}"

    # Consistent run ID across all processes (from env or auto-generate on rank 0)
    run_id = os.environ.get("WANDB_RUN_ID")
    if run_id is None and global_rank == 0:
        run_id = wandb.util.generate_id()  # Unique ID on primary
        os.environ["WANDB_RUN_ID"] = run_id  # Propagate? But srun doesn't share post-start

    # Shared settings
    settings = wandb.Settings(
        mode="shared",
        start_method="fork",  # Safe for Lightning DDP
    )

    # Init on every process with same project/entity/run_id
    wandb.init(
        project=cfg.logger.wandb.project,
        entity=cfg.logger.wandb.entity,
        id=run_id,
        config=cfg,  # Log full Hydra config
        tags=list(cfg.logger.wandb.tags) + [f"gpus{cfg.trainer.devices}_nodes{cfg.trainer.num_nodes}"],
        group=cfg.logger.wandb.group,
        job_type=cfg.logger.wandb.job_type,
        settings=settings,
        x_label=x_label,
        x_primary=(global_rank == 0),  # Only rank 0 is primary
        reinit=True  # Safe to reinit if needed
    )

    # Patch logger config to reuse this run
    cfg.logger.wandb.id = wandb.run.id
    cfg.logger.wandb.x_label = x_label
    print(f"W&B shared init: {wandb.run.id} | label: {x_label} | primary: {global_rank == 0}")


rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #

from src.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trains the model. Can additionally evaluate on a testset, using best weights obtained during
    training.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple with metrics and dict with all instantiated objects.
    """
    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    if cfg.get("precision"):
        set_float32_matmul_precision(cfg.precision)

    if cfg.get("logger") and "wandb" in cfg.logger:
        init_shared_wandb(cfg)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = trainer.callback_metrics

    # merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    # train the model
    metric_dict, _ = train(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()
