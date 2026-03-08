#!/bin/bash

# Slurm options are put here:
#SBATCH --job-name=parallel_diresa
#SBATCH --output=./logs/python/%x.%j.log
#SBATCH --time=0:01:00
#SBATCH --nodes=1
##SBATCH --gpus-per-node=2
##SBATCH --partition=ampere_gpu
#SBATCH --mail-user=radu-matei.enciu@student.kdg.be
#SBATCH --mail-type=ALL

usage() {
    echo "Usage: sbatch $(basename $0) -f <format> -e <experiment> [-s]"
    echo ""
    echo "  -f  Data format: 'anemoi' or 'netcdf'"
    echo "  -e  Experiment name e.g. 'example'"
    echo "  -s  (optional) Sync data from VSC_DATA to VSC_SCRATCH before training"
    echo ""
    echo "Examples:"
    echo "  sbatch $(basename $0) -f anemoi -e example"
    echo "  sbatch $(basename $0) -f anemoi -e example -s"
    exit 1
}

while getopts "sf:e:" flag; do
    case $flag in
        f) format=$OPTARG ;;
        e) experiment=$OPTARG ;;
        s) sync=true ;;
        *) usage ;;
    esac
done

if [ -z "$format" ] || [ -z "$experiment" ]; then
    echo "Error: both -f and -e are required"
    usage
fi

if [[ "$format" != "anemoi" && "$format" != "netcdf" ]]; then
    echo "Error: -f must be 'anemoi' or 'netcdf'"
    usage
fi

module purge
case $format in
    anemoi)  module load Anemoi-Framework/2025.06-foss-2024a-CUDA-12.6.0 ;;
    netcdf)  module load netcdf4-python/1.7.1.post2-foss-2024a ;;
esac
module load PyTorch-Lightning/2.5.2-foss-2024a-CUDA-12.6.0
module load pytest/8.3.3-GCCcore-13.3.0

source /data/brussel/vo/000/bvo00029/apps/Diresa/ampere_gpu/bin/activate

if [ "$sync" = "true" ]; then
  rsync -av "$VSC_DATA/parallel-gpu-training-diresa/data" "$VSC_SCRATCH"
fi

nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.total,memory.used,memory.free --format=csv -l 1 > ./logs/nvidia-smi/${SLURM_JOB_NAME}.${SLURM_JOB_ID}.log &
GPU_MONITOR_PID=$!
trap "kill $GPU_MONITOR_PID" EXIT

sleep 5

#python src/train.py experiment=$format/$experiment