import subprocess
import pytorch_lightning as L
import torch
import torch.distributed as dist
import wandb
from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.loggers import WandbLogger

class MultiNodeCallback(Callback):
    def __init__(self, log_every_n_steps: int = 10):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        rank = trainer.global_rank
        local_rank = trainer.local_rank

        run_id_list = [None]

        if rank == 0:
            wandb_logger = next(
                (l for l in trainer.loggers if isinstance(l, WandbLogger)),
                None
            )
            if wandb_logger is None:
                print("No WandbLogger found — skipping shared mode")
                return
            run_id_list = [wandb_logger.experiment.id]
        # Broadcast run ID from rank 0 to ALL ranks across all nodes
        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(run_id_list, src=0)

        run_id = run_id_list[0]

        # Only non-zero ranks need to init wandb — rank 0 is already running
        if rank != 0:
            wandb.init(
                id=run_id,
                settings=wandb.Settings(
                    mode="shared",
                    x_primary=False,
                    x_label=f"rank_{rank}",
                    x_stats_gpu_device_ids=[local_rank],
                    x_update_finish_state=False,
                ),
            )


    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # Only finish non-zero ranks; rank 0 is managed by WandbLogger/Lightning
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            if wandb.run is not None:
                wandb.finish()

    # def _get_local_gpu_metrics(self):
    #     """Poll nvidia-smi for local GPU stats."""
    #     try:
    #         result = subprocess.run(
    #             ["nvidia-smi",
    #              "--query-gpu=index,power.draw,utilization.gpu,memory.used",
    #              "--format=csv,noheader,nounits"],
    #             capture_output=True, text=True
    #         )
    #         metrics = []
    #         for line in result.stdout.strip().split("\n"):
    #             idx, power, util, mem = [x.strip() for x in line.split(",")]
    #             metrics.append((int(idx), float(power), float(util), float(mem)))
    #         return metrics
    #     except Exception:
    #         return []
    #
    # def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
    #     if batch_idx % self.log_every_n_steps != 0:
    #         return
    #     if not dist.is_initialized():
    #         return
    #
    #     local_metrics = self._get_local_gpu_metrics()
    #     node_rank = trainer.node_rank
    #     world_size = dist.get_world_size()
    #
    #     # Pack local metrics into a tensor: [node_rank, gpu_idx, power, util, mem]
    #     # Max 8 GPUs per node should be plenty
    #     max_gpus = 8
    #     local_tensor = torch.zeros(max_gpus, 5, device=pl_module.device)
    #     for i, (gpu_idx, power, util, mem) in enumerate(local_metrics):
    #         local_tensor[i] = torch.tensor([node_rank, gpu_idx, power, util, mem])
    #
    #     # Gather from all ranks to rank 0
    #     if trainer.global_rank == 0:
    #         gathered = [torch.zeros_like(local_tensor) for _ in range(world_size)]
    #         dist.gather(local_tensor, gather_list=gathered, dst=0)
    #
    #         # Log all unique node/gpu combos
    #         seen = set()
    #         for tensor in gathered:
    #             for row in tensor:
    #                 n, g, power, util, mem = row.tolist()
    #                 n, g = int(n), int(g)
    #                 if (n, g) in seen or (power == 0 and util == 0 and mem == 0):
    #                     continue
    #                 seen.add((n, g))
    #                 prefix = f"node{n}/gpu{g}"
    #                 pl_module.log(f"{prefix}/power_w", power)
    #                 pl_module.log(f"{prefix}/util_pct", util)
    #                 pl_module.log(f"{prefix}/mem_mb", mem)
    #     else:
    #         dist.gather(local_tensor, dst=0)