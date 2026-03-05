#!/bin/bash

# Slurm options are put here:
#SBATCH --job-name=parallel_diresa
#SBATCH --output=%x.%j.log
#SBATCH --time=0:30:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --partition=ampere_gpu

# Module commands
module purge


module load Hydra/1.3.2-GCCcore-13.3.0
module load PyTorch-bundle/2.6.0-foss-2024a-CUDA-12.6.0
module load Anemoi-Framework/2025.06-foss-2024a-CUDA-12.6.0
#netcdf4 module
#module load netcdf4-python/1.7.1.post2-foss-2024a
module load PyTorch-Lightning/2.5.2-foss-2024a-CUDA-12.6.0

module load pytest/8.3.3-GCCcore-13.3.0
module load setuptools/80.9.0-GCCcore-13.3.0

# Source commands
source /data/brussel/vo/000/bvo00029/apps/Diresa/ampere_gpu/bin/activate

# Nvidia??
