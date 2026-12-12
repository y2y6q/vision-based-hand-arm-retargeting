#!/bin/bash
#SBATCH -J avh_eval
#SBATCH -p gpu-a40,gpu-a6000,gpu-a100-40,gpu-a100-80,gpu-rtxpro6000,gpu-v100,interactive-rtx3090
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:45:00
#SBATCH -o /scratch/%u/avh_eval/logs/%x_%A_%a.out
#
# The formal evaluation, one policy per array task; numbers as in eval_policies.py --list
# (submit from a shell without conda; pass your Slurm allocation with -A):
#   sbatch -A <allocation> --array=1-16 /scratch/$USER/avh_eval/code/experiments/agent_vs_human/dp_eval/rivanna/eval_one.slurm
# Each policy gets its own folder results/seed2030_<N>layouts/<policy>/ (attempts.csv, summary.csv,
# run_info.json, states/ of every attempt; videos are drawn later on the laptop with --render-states).
# Submitting the same task again continues where it stopped. After all tasks (login node, conda env active):
#   python experiments/agent_vs_human/dp_eval/eval_policies.py --policy-root $BASE/policies --summary --out <folder>
#   python experiments/agent_vs_human/dp_eval/eval_policies.py --policy-root $BASE/policies --pick-states --out <folder>
# Arguments (optional): [policy number, default the array index] [layouts, default 50]
set -euo pipefail
N=${1:-${SLURM_ARRAY_TASK_ID:-}}
LAYOUTS=${2:-50}
BASE=/scratch/$USER/avh_eval
if [ -z "$N" ]; then echo "give a policy number or submit with --array" >&2; exit 2; fi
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
EVAL=experiments/agent_vs_human/dp_eval/eval_policies.py

NAME=$(python "$EVAL" --policy-root "$BASE/policies" --list | awk -v n="$N" '$1 == n {print $2}')
if [ -z "$NAME" ]; then echo "no policy number $N in $BASE/policies" >&2; exit 2; fi
OUT="$BASE/results/seed2030_${LAYOUTS}layouts/$NAME"
echo "job ${SLURM_JOB_ID:-?} on $(hostname): policy $N $NAME, $LAYOUTS layouts -> $OUT, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python -u "$EVAL" --policy-root "$BASE/policies" --policies "$NAME" --layouts "$LAYOUTS" \
    --video none --states all --out "$OUT"
echo EVAL_DONE
