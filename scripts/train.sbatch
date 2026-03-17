#!/bin/bash

# Slurm options are put here:
#SBATCH --job-name=era20c
#SBATCH --output=./logs/python/%x.%j.log
#SBATCH --time=0:10:00

#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1

#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=2G

#SBATCH --partition=ampere_gpu
#SBATCH --mail-user=radu-matei.enciu@student.kdg.be
#SBATCH --mail-type=ALL

DATA="$VSC_DATA/parallel-gpu-training-diresa/data"
SCRATCH="$VSC_SCRATCH"
EXPERIMENT_DIR=./configs/experiment
WANDB_API_KEY_DIR=$HOME/.secrets/wandb_api_key

usage() {
    echo "Usage: sbatch $(basename $0) -e <experiment> [-s]"
    echo ""
    echo "  -e  Experiment name e.g. 'example'"
    echo "  -s  (optional) Sync data from VSC_DATA to VSC_SCRATCH before training"
    echo ""
    echo "Examples:"
    echo "  sbatch $(basename $0) -e example"
    echo "  sbatch $(basename $0) -e example -s"
    exit 1
}

while getopts "se:" flag; do
    case $flag in
        e) experiment=$OPTARG ;;
        s) sync=true ;;
        *) usage ;;
    esac
done

if [ -z "$experiment" ]; then
    echo "Error: -e is required"
    usage
fi

format=$(grep 'override /data:' $EXPERIMENT_DIR/$experiment.yaml | awk '{print $NF}')

if [ -z "$format" ]; then
    echo "Error: could not extract format from $EXPERIMENT_DIR/$experiment.yaml"
    exit 1
fi

module purge
case $format in
    anemoi)  module load Anemoi-Framework/2025.06-foss-2024a-CUDA-12.6.0 ;;
    netcdf)  module load netcdf4-python/1.7.1.post2-foss-2024a ;;
esac
module load wandb/0.20.1-GCC-13.3.0
module load PyTorch-Lightning/2.5.2-foss-2024a-CUDA-12.6.0
module load pytest/8.3.3-GCCcore-13.3.0

source /data/brussel/vo/000/bvo00029/apps/Diresa/ampere_gpu/bin/activate

export WANDB_API_KEY=$(cat $WANDB_API_KEY_DIR)

if [ "$sync" = "true" ]; then
  rsync -av $DATA $SCRATCH
fi

nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.total,memory.used,memory.free --format=csv -l 1 > ./logs/nvidia-smi/${SLURM_JOB_NAME}.${SLURM_JOB_ID}.log &
GPU_MONITOR_PID=$!
trap "kill $GPU_MONITOR_PID" EXIT

echo "GPUS_PER_NODE=$SLURM_GPUS_PER_NODE"
echo "NNODES=$SLURM_NNODES"

if [ -z "$WANDB_RUN_ID" ]; then
  WANDB_RUN_ID=$(python -c "import wandb; print(wandb.util.generate_id())")
  export WANDB_RUN_ID
fi
echo "Shared WANDB_RUN_ID: $WANDB_RUN_ID

srun python src/train.py experiment=$experiment trainer.devices=$SLURM_GPUS_PER_NODE trainer.num_nodes=$SLURM_NNODES
