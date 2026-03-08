#!/bin/bash

# Slurm options are put here:
#SBATCH --job-name=parallel_diresa
#SBATCH --output=./logs/nvidia-smi/%x.%j.log
#SBATCH --time=0:02:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --partition=ampere_gpu

# Module commands
module purge

# TODO If statement from the argument and the config file passed to see which module for the dataset we need
module load PyTorch-Lightning/2.5.2-foss-2024a-CUDA-12.6.0
#module load netcdf4-python/1.7.1.post2-foss-2024a
module load Anemoi-Framework/2025.06-foss-2024a-CUDA-12.6.0
module load pytest/8.3.3-GCCcore-13.3.0

# Source commands
source /data/brussel/vo/000/bvo00029/apps/Diresa/ampere_gpu/bin/activate

# TODO Use data path set up from config
rsync -av "$VSC_DATA/parallel-gpu-training-diresa/data" "$VSC_SCRATCH"

nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.total,memory.used,memory.free --format=csv -l 1 &
GPU_MONITOR_PID=$!

# TODO use the argument which holds the config to set the training script up correctly
python src/train.py data.data_dir=$VSC_SCRATCH/data/era5_test.zarr

kill $GPU_MONITOR_PID