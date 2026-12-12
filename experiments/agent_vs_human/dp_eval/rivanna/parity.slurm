#!/bin/bash
#SBATCH -J avh_parity
#SBATCH -p gpu-a40,gpu-a6000,gpu-a100-40,gpu-a100-80,gpu-rtxpro6000,gpu-v100,interactive-rtx3090
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:45:00
#SBATCH -o /scratch/%u/avh_eval/logs/%x_%j.out
#
# The check before the formal evaluation (submit from a shell without conda; pass your Slurm allocation with -A):
#   sbatch -A <allocation> /scratch/$USER/avh_eval/code/experiments/agent_vs_human/dp_eval/rivanna/parity.slurm
# 1. parity_probe.py: pictures here vs the training images, physics here vs the laptop (parity_ref.npz);
# 2. the laptop's speed test again (human_tomato_sauce + agent_butter, layouts 0-2) into results/parity_speed.
set -euo pipefail
BASE=/scratch/$USER/avh_eval
set +u  # module and conda activate scripts read unset variables
module purge
module load miniforge
eval "$(conda shell.bash hook)"
conda activate avh_eval
set -u
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
# the env's editable LIBERO install maps no package (LIBERO's top folder has no __init__.py), so put the
# checkout on the path, as the laptop's install does
export PYTHONPATH="$BASE/code/third_party/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
cd "$BASE/code"

echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python -u experiments/agent_vs_human/dp_eval/rivanna/parity_probe.py check --datasets "/scratch/$USER/avh_dp/datasets"
python -u experiments/agent_vs_human/dp_eval/eval_policies.py --policy-root "$BASE/policies" \
    --policies human_tomato_sauce,agent_butter --layouts 3 --video none --states all \
    --out "$BASE/results/parity_speed"
echo PARITY_DONE
