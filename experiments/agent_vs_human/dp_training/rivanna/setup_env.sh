#!/bin/bash
# One-time setup on a Rivanna login node:  bash ~/avh_dp/dp_training/rivanna/setup_env.sh
# Creates conda env "avh_dp", clones the official Diffusion Policy code (fixed commit) to
# ~/avh_dp/diffusion_policy, and makes the scratch folders. Safe to re-run.
set -euo pipefail
DP_COMMIT=5ba07ac6661db573af695b419a7947ecb704690f
HERE="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "/scratch/$USER/avh_dp/datasets" "/scratch/$USER/avh_dp/runs" "/scratch/$USER/avh_dp/logs"

if [ ! -d "$HOME/avh_dp/diffusion_policy/.git" ]; then
    git clone https://github.com/real-stanford/diffusion_policy.git "$HOME/avh_dp/diffusion_policy"
fi
git -C "$HOME/avh_dp/diffusion_policy" checkout -q "$DP_COMMIT"
echo "diffusion_policy at $(git -C "$HOME/avh_dp/diffusion_policy" rev-parse --short HEAD)"

set +u  # module and conda activate scripts read unset variables
module purge
module load miniforge
eval "$(conda shell.bash hook)"
if ! conda env list | grep "^avh_dp " > /dev/null; then
    conda create -y -n avh_dp python=3.9
fi
conda activate avh_dp
set -u
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.1.2 torchvision==0.16.2
pip install -r "$HERE/requirements.txt"
pip install --no-deps robomimic==0.2.0

export AVH_DP_ROOT="$HOME/avh_dp/diffusion_policy"
cd "$HERE/.."
python - <<'EOF'
import paths
paths.setup()
import torch, diffusers, zarr, numba, robomimic, hydra
from avh_dp.workspace import AvhDpWorkspace  # imports the whole training path
print("torch", torch.__version__, "cuda build", torch.version.cuda, "| diffusers", diffusers.__version__,
      "| zarr", zarr.__version__, "| numba", numba.__version__, "| robomimic", robomimic.__version__)
print("ENV OK")
EOF
