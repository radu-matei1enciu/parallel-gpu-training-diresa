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


# Source commands


# Nvidia??
