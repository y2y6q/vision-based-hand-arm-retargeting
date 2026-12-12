#!/bin/bash
# Submit all 8 policies (1A, 1B x 4 tasks) with the same settings.
#   bash submit_all.sh <allocation, lia-lab-members> <total_steps> <time HH:MM:SS> <gres, e.g. gpu:a100:1>
set -euo pipefail
ACCOUNT=$1
STEPS=$2
TIME=$3
GRES=$4
HERE="$(cd "$(dirname "$0")" && pwd)"
for SOURCE in agent agent_1b; do
    for TASK in ketchup tomato_sauce butter bowl; do
        sbatch -A "$ACCOUNT" --gres="$GRES" -t "$TIME" -J "dp_${SOURCE}_${TASK}" \
            "$HERE/train_one.slurm" "$SOURCE" "$TASK" "$STEPS"
    done
done
squeue -u "$USER"
