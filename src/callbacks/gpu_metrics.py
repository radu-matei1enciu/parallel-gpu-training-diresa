import subprocess
import pytorch_lightning as L


class AllGPUMetricsCallback(L.Callback):
    def __init__(self, log_every_n_steps: int = 10):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx % self.log_every_n_steps != 0:
            return
        try:
            result = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,power.draw,utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True
            )
            for line in result.stdout.strip().split("\n"):
                idx, power, util, mem = [x.strip() for x in line.split(",")]
                prefix = f"node{trainer.node_rank}/gpu{idx}"
                pl_module.log(f"{prefix}/power_w", float(power), rank_zero_only=False)
                pl_module.log(f"{prefix}/util_pct", float(util), rank_zero_only=False)
                pl_module.log(f"{prefix}/mem_mb", float(mem), rank_zero_only=False)
        except Exception:
            print("Custom Callback is not working!")