"""Puts this folder and the official Diffusion Policy code on sys.path.

The official code is looked up in $AVH_DP_ROOT, else in the repo's third_party/diffusion_policy.
"""
from __future__ import annotations

import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
CONFIG_DIR = HERE / "config"


def setup() -> pathlib.Path:
    dp_root = pathlib.Path(os.environ.get("AVH_DP_ROOT", str(HERE.parents[2] / "third_party" / "diffusion_policy")))
    if not (dp_root / "diffusion_policy" / "workspace" / "base_workspace.py").is_file():
        raise SystemExit("official Diffusion Policy code not found at {} (set AVH_DP_ROOT)".format(dp_root))
    for p in (str(HERE), str(dp_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    return dp_root
