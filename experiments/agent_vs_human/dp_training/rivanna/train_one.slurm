#!/bin/bash
#SBATCH -J avh_dp
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 12:00:00
#SBATCH -o /scratch/%u/avh_dp/logs/%x_%j.out
#
# One policy. Allocation, partition, GPU type, cores, memory and time can be given at submit time, e.g.
#   smoke run:  sbatch -A lia-lab-members -p gpu --gres=gpu:1 -c 4 --mem=24G -t 01:00:00 -J smoke \
#                   train_one.slurm agent butter 3000 /scratch/$USER/avh_dp/smoke
#   formal:     sbatch -A lia-lab-members --gres=gpu:<type>:1 -t <HH:MM:SS> train_one.slurm agent butter <steps>
# Arguments: <source: agent|agent_1b> <task_key: ketchup|tomato_sauce|butter|bowl> <total_steps> [output_root]
# Data-loading workers = cores - 1 (only speed changes, not what is learned).
# Submitting the same command again resumes from the run folder's latest.ckpt.
set -euo pipefail
SOURCE=$1
TASK=$2
STEPS=$3
OUT=${4:-/scratch/$USER/avh_dp/runs}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-4} - 1 ))
if [ "$WORKERS" -lt 1 ]; then WORKERS=1; fi

set +u  # module and conda activate scripts read unset variables
module purge
module load miniforge
eval "$(conda shell.bash hook)"
conda activate avh_dp
set -u
export AVH_DP_ROOT="$HOME/avh_dp/diffusion_policy"
cd "$HOME/avh_dp/dp_training"

echo "job $SLURM_JOB_ID on $(hostname): $SOURCE $TASK steps=$STEPS out=$OUT cpus=${SLURM_CPUS_PER_TASK:-?} workers=$WORKERS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python train.py source="$SOURCE" task_key="$TASK" training.total_steps="$STEPS" \
    data_root="/scratch/$USER/avh_dp/datasets" output_root="$OUT" dataloader.num_workers="$WORKERS"
