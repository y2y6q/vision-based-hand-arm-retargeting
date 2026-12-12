"""Quick end-to-end check before training (Rivanna check 2): data, normalizer, model, one step.

    python check_pipeline.py source=agent task_key=butter data_root=/scratch/$USER/avh_dp/datasets

Loads 3 demos only, builds the model, runs one loss + backward and one sampling call, and
converts the predicted actions back to the 26-D abs_actions format. Writes nothing.
"""
from __future__ import annotations

import sys
import time

import paths

paths.setup()

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from avh_dp.core import policy_to_abs_actions  # noqa: E402
from diffusion_policy.common.pytorch_util import dict_apply  # noqa: E402


def main(overrides):
    with initialize_config_dir(config_dir=str(paths.CONFIG_DIR), version_base=None):
        cfg = compose(config_name="avh_dp_cnn", overrides=["dataset.max_demos=3"] + list(overrides))
    print("dataset_path:", cfg.dataset.dataset_path)
    t0 = time.time()
    dataset = hydra.utils.instantiate(cfg.dataset)
    print("loaded 3 demos in {:.1f} s, {} samples".format(time.time() - t0, len(dataset)))
    normalizer = dataset.get_normalizer()
    for key in ["action"] + dataset.lowdim_keys:
        scale = normalizer[key].params_dict["scale"]
        print("normalizer", key, "scale[:4]", [round(float(s), 3) for s in scale[:4]])

    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    for key, value in batch["obs"].items():
        print("obs", key, tuple(value.shape), value.dtype, "min {:.3f} max {:.3f}".format(value.min().item(), value.max().item()))
    print("action", tuple(batch["action"].shape))
    nb = normalizer["action"].normalize(batch["action"])
    print("normalized action range {:.3f} .. {:.3f} (positions should be in -1..1)".format(nb.min().item(), nb.max().item()))

    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")
    policy = hydra.utils.instantiate(cfg.policy)
    policy.set_normalizer(normalizer)
    policy.to(device)
    print("device", device, "params {:.1f} M".format(sum(p.numel() for p in policy.parameters()) / 1e6))
    batch = dict_apply(batch, lambda x: x.to(device))
    loss = policy.compute_loss(batch)
    loss.backward()
    print("loss {:.4f} (finite: {})".format(loss.item(), bool(torch.isfinite(loss))))
    policy.eval()
    with torch.no_grad():
        result = policy.predict_action(batch["obs"])
    act = result["action"].cpu().numpy()
    print("predict_action action", act.shape, "action_pred", tuple(result["action_pred"].shape))
    abs26 = policy_to_abs_actions(act)
    print("as abs_actions", abs26.shape, "finite", bool(np.all(np.isfinite(abs26))))
    if device.type == "cuda":
        print("peak GPU memory (batch 8) {:.2f} GB".format(torch.cuda.max_memory_allocated(device) / 1e9))
    ok = bool(torch.isfinite(loss)) and act.shape[1:] == (cfg.n_action_steps, 29) and abs26.shape[-1] == 26
    print("CHECK OK" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
