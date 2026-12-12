"""Train one Diffusion Policy (one source, one task).

    python train.py source=agent task_key=ketchup training.total_steps=100000 \
        data_root=/scratch/$USER/avh_dp/datasets output_root=/scratch/$USER/avh_dp/runs

Output: <output_root>/<source>_<task_key>/{logs.json.txt, checkpoints/latest.ckpt, DONE.json}.
Running the same command again resumes from latest.ckpt.
"""
from __future__ import annotations

import paths

paths.setup()

import hydra  # noqa: E402


@hydra.main(version_base=None, config_path=str(paths.CONFIG_DIR), config_name="avh_dp_cnn")
def main(cfg):
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
