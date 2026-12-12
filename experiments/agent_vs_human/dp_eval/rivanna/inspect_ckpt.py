"""Look inside one Diffusion Policy checkpoint and summarize the training logs (Rivanna, CPU, read-only).

    python inspect_ckpt.py <run_dir> [<run_dir> ...]

The first run's checkpoint: its parts, parameter counts, sizes, action ranges and settings.
Every run: mean training loss per 2000 steps (LOSS lines) and the EMA policy's action error (MSE lines).
"""
import json
import pathlib
import sys

import dill
import numpy as np
import torch
from omegaconf import OmegaConf

PARTS = (("agentview camera encoder", "obs_encoder.obs_nets.agentview_rgb"),
         ("hand camera encoder", "obs_encoder.obs_nets.eye_in_hand_rgb"),
         ("denoising network (1D U-Net)", "model."),
         ("normalizer", "normalizer."))
SETTINGS = ("horizon", "n_obs_steps", "n_action_steps", "policy.num_inference_steps", "policy.crop_shape",
            "dataloader.batch_size", "optimizer.lr", "training.num_epochs", "ema.power")


def unique(tensors):
    """Drop repeats: robomimic's VisualCore lists the same backbone weights under two names."""
    seen, out = set(), []
    for v in tensors:
        if v.data_ptr() not in seen:
            seen.add(v.data_ptr())
            out.append(v)
    return out


def mb(tensors):
    return sum(v.numel() * v.element_size() for v in tensors) / 1e6


def show_checkpoint(run):
    path = run / "checkpoints" / "latest.ckpt"
    print("checkpoint {} ({:.0f} MB on disk)".format(path, path.stat().st_size / 1e6))
    ck = torch.load(str(path), map_location="cpu", pickle_module=dill)
    print("top level:", list(ck), "| state_dicts:", list(ck["state_dicts"]), "| pickles:",
          {k: dill.loads(v) for k, v in ck["pickles"].items() if k != "_output_dir"})
    for name, sd in ck["state_dicts"].items():
        if name == "optimizer":
            state = [v for s in sd["state"].values() for v in s.values() if torch.is_tensor(v) and v.dim() > 0]
            print("  optimizer (AdamW moments, only for training): {:.0f} MB".format(mb(state)))
            continue
        tensors = {k: v for k, v in sd.items() if torch.is_tensor(v)}
        every = unique(tensors.values())
        print("  {}: {:.0f} MB, {:.1f} M numbers ({} names for {} distinct tensors)".format(
            name, mb(every), sum(v.numel() for v in every) / 1e6, len(tensors), len(every)))
        for label, prefix in PARTS:
            part = unique(v for k, v in tensors.items() if k.startswith(prefix))
            print("    {:<30} {:>7.2f} M numbers {:>7.1f} MB".format(label, sum(v.numel() for v in part) / 1e6, mb(part)))
    sd = ck["state_dicts"]["ema_model"]
    stats = "normalizer.params_dict.action.input_stats."
    lo, hi = sd[stats + "min"].numpy(), sd[stats + "max"].numpy()
    print("action range seen in training (29 numbers = position 3 + rotation 6 + hand 20):")
    print("  position x/y/z (m): min {} max {}".format(np.round(lo[:3], 3).tolist(), np.round(hi[:3], 3).tolist()))
    print("  rotation 6D: min {} max {}".format(np.round(lo[3:9], 2).tolist(), np.round(hi[3:9], 2).tolist()))
    print("  hand 20 targets: min {} max {}".format(np.round(lo[9:], 2).tolist(), np.round(hi[9:], 2).tolist()))
    obs = sorted({k.split(".")[2] for k in sd if k.startswith("normalizer.params_dict.") and ".action." not in k})
    print("normalized observations:", obs)
    cfg = ck["cfg"]
    print("settings:", {k: OmegaConf.select(cfg, k) for k in SETTINGS})
    print("data:", OmegaConf.select(cfg, "dataset.dataset_path"))


def show_losses(run):
    bins, mse = {}, {}
    for line in (run / "logs.json.txt").read_text().splitlines():
        row = json.loads(line)
        step = row.get("global_step", 0)
        if "train_loss" in row:
            bins.setdefault((step - 1) // 2000, []).append(row["train_loss"])
        if "train_action_mse_error" in row:
            mse[(step - 1) // 2000] = row["train_action_mse_error"]
    for b in sorted(bins):
        print("LOSS {} {} {:.6g}".format(run.name, (b + 1) * 2000, float(np.mean(bins[b]))))
    for b in sorted(mse):
        print("MSE {} {} {:.6g}".format(run.name, (b + 1) * 2000, mse[b]))


def main():
    runs = [pathlib.Path(a) for a in sys.argv[1:]]
    show_checkpoint(runs[0])
    for run in runs:
        show_losses(run)


if __name__ == "__main__":
    main()
