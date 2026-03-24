# Parallel GPU Training for DIRESA

This project focuses on parallel GPU training for DIRESA, enabling faster and more scalable model training by distributing computation across multiple GPUs. It is designed to improve training efficiency, speed up experimentation, and support larger datasets and models.

## Setup

### Local setup

For local and small-scale experiments, create a Python virtual environment and install the dependencies from `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### VUB HPC setup

For experiments on the VUB HPC cluster, most of the environment is prepared automatically by `scripts/train.sbatch`.

Before submitting jobs, review the variables defined at the top of the script and update them if needed for your own environment:

- `DATA`: Path to the dataset directory in `$VSC_DATA`
- `SCRATCH`: Scratch directory, usually based on `$VSC_SCRATCH`
- `EXPERIMENT_DIR`: Directory containing the experiment config files
- `WANDB_API_KEY_DIR`: Path to the file containing your Weights & Biases API key

You may also need to adapt the following parts of the script depending on your account or environment:

- `#SBATCH --mail-user`: Email address for Slurm notifications
- `source /data/.../bin/activate`: Path to the Python virtual environment
- `#SBATCH` resource settings such as time, GPUs, CPUs, memory, and partition

Make sure the W&B API key file exists before launching a job, since the script reads it and exports it as `WANDB_API_KEY`.
## Usage

For both local and HPC runs, start by selecting an existing experiment configuration or creating a new one.

### Local runs

Run a local experiment with:

```bash
python train.py experiment=experiment_name
```

### HPC runs

Submit an experiment to the cluster with:

```bash
sbatch scripts/train.sbatch -e experiment_name
```

Replace `experiment_name` with the name of the experiment file, without the `.yaml` extension.

## Creating an experiment file

Experiment configurations are stored in `configs/experiment`. To create a new experiment, add a new YAML file in that directory and use an existing experiment file as a template.

Each experiment file overrides selected parts of the default configuration, allowing you to define a complete training setup without modifying the base config files. This is useful for testing different datasets, model settings, logging options, and training strategies.

A typical experiment file includes the following sections:

- `defaults`: Selects which base configs to override, such as `data`, `model`, `logger`, and `trainer`.
- `trainer`: Defines hardware and training settings such as the number of GPUs, number of nodes, and training epochs.
- `logger`: Configures logging metadata such as tags and run names.
- `model`: Contains architecture choices and training hyperparameters.
- `data`: Defines dataset settings, batch size, worker count, input shape, and data splits.

For example, if your file is located at `configs/experiment/ddp_test.yaml`, you can run it locally with:

```bash
python train.py experiment=ddp_test
```

## Notes

- Use local runs for quick debugging and small experiments.
- Use HPC runs for larger training jobs and multi-GPU experiments.
- When creating a new experiment file, it is usually easiest to copy an existing one and modify only the values you need.
