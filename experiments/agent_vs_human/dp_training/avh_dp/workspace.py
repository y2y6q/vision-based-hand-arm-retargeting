"""Training workspace: the official hybrid (CNN) Diffusion Policy loop with a fixed step budget.

Adapted from ``TrainDiffusionUnetHybridWorkspace`` in the official Diffusion Policy code
(https://github.com/real-stanford/diffusion_policy, MIT License, Copyright (c) 2023
Columbia Artificial Intelligence and Robotics Lab). Changes:

- stops after exactly ``training.total_steps`` gradient steps (same for every policy) and the
  cosine LR schedule is laid over those steps, instead of a number of epochs;
- no wandb and no simulator rollouts during training; the loss goes to ``logs.json.txt``;
- only ``checkpoints/latest.ckpt`` is kept (saved every few epochs and at the end, through a
  temp file so a killed job never leaves a half-written one); the evaluation uses that last
  checkpoint, never a picked one;
- logs steps/sec and peak GPU memory per epoch, writes ``DONE.json`` when finished;
- on resume the EMA decay continues from the saved step, and a run directory refuses to
  resume with a different step budget.

Model, loss, optimizer, EMA and data sampling are unchanged.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import random
import time

import hydra
import numpy as np
import torch
import tqdm
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.lr_scheduler import get_scheduler
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.policy.diffusion_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy
from diffusion_policy.workspace.base_workspace import BaseWorkspace


class AvhDpWorkspace(BaseWorkspace):
    include_keys = ["global_step", "epoch"]

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        self.model: DiffusionUnetHybridImagePolicy = hydra.utils.instantiate(cfg.policy)
        self.ema_model: DiffusionUnetHybridImagePolicy = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)
        self.optimizer = hydra.utils.instantiate(cfg.optimizer, params=self.model.parameters())
        self.global_step = 0
        self.epoch = 0

    def _check_run_info(self, total_steps: int):
        path = pathlib.Path(self.output_dir) / "run_info.json"
        info = {"total_steps": total_steps, "dataset_path": str(self.cfg.dataset.dataset_path)}
        if path.is_file():
            old = json.loads(path.read_text())
            if old != info:
                raise RuntimeError("{} was started with {}, now {}; use another output_root".format(
                    self.output_dir, old, info))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(info, indent=1))

    def _save_latest(self):
        # write to a temp file, then rename: a job killed mid-save keeps the previous latest.ckpt
        latest = self.get_checkpoint_path()
        tmp = latest.with_name(latest.name + ".tmp")
        latest.parent.mkdir(parents=True, exist_ok=True)
        self.save_checkpoint(path=tmp, use_thread=False)
        os.replace(str(tmp), str(latest))

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        total_steps = int(cfg.training.total_steps)
        self._check_run_info(total_steps)

        if cfg.training.resume:
            latest = self.get_checkpoint_path()
            if latest.is_file():
                print("Resuming from checkpoint {}".format(latest), flush=True)
                self.load_checkpoint(path=latest)
        if self.global_step >= total_steps:
            print("Already finished: global_step {} >= {}".format(self.global_step, total_steps), flush=True)
            return

        dataset: BaseImageDataset = hydra.utils.instantiate(cfg.dataset)
        assert isinstance(dataset, BaseImageDataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader) if len(val_dataset) > 0 else None

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=total_steps,
            last_epoch=self.global_step - 1,
        )
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(cfg.ema, model=self.ema_model)
            ema.optimization_step = self.global_step

        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        n_params = sum(p.numel() for p in self.model.parameters())
        print("[avh_dp] params {:.1f} M, batches/epoch {}, steps {} -> {}".format(
            n_params / 1e6, len(train_dataloader), self.global_step, total_steps), flush=True)

        train_sampling_batch = None
        log_path = os.path.join(self.output_dir, "logs.json.txt")
        session_t0, session_step0 = time.time(), self.global_step
        with JsonLogger(log_path) as json_logger:
            while self.global_step < total_steps:
                epoch_t0, epoch_step0 = time.time(), self.global_step
                train_losses = list()
                with tqdm.tqdm(train_dataloader, desc="Training epoch {}".format(self.epoch), leave=False,
                               mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch in tepoch:
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:
                            train_sampling_batch = batch
                        loss = self.model.compute_loss(batch)
                        loss.backward()
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        lr_scheduler.step()
                        if cfg.training.use_ema:
                            ema.step(self.model)
                        loss_cpu = loss.item()
                        tepoch.set_postfix(loss=loss_cpu, refresh=False)
                        train_losses.append(loss_cpu)
                        self.global_step += 1
                        json_logger.log({"train_loss": loss_cpu, "global_step": self.global_step,
                                         "epoch": self.epoch, "lr": lr_scheduler.get_last_lr()[0]})
                        if self.global_step >= total_steps:
                            break

                done = self.global_step >= total_steps
                epoch_sec = time.time() - epoch_t0
                step_log = {
                    "global_step": self.global_step,
                    "epoch": self.epoch,
                    "train_loss_epoch": float(np.mean(train_losses)),
                    "steps_per_sec": (self.global_step - epoch_step0) / max(epoch_sec, 1e-6),
                    "steps_per_sec_session": (self.global_step - session_step0) / max(time.time() - session_t0, 1e-6),
                }
                if device.type == "cuda":
                    step_log["gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9

                policy = self.ema_model if cfg.training.use_ema else self.model
                policy.eval()
                if val_dataloader is not None and (self.epoch % cfg.training.val_every == 0 or done):
                    with torch.no_grad():
                        val_losses = [self.model.compute_loss(dict_apply(b, lambda x: x.to(device, non_blocking=True))).item()
                                      for b in val_dataloader]
                    step_log["val_loss"] = float(np.mean(val_losses))
                if self.epoch % cfg.training.sample_every == 0 or done:
                    with torch.no_grad():
                        result = policy.predict_action(train_sampling_batch["obs"])
                        mse = torch.nn.functional.mse_loss(result["action_pred"], train_sampling_batch["action"])
                        step_log["train_action_mse_error"] = mse.item()
                policy.train()

                if self.epoch % cfg.training.checkpoint_every == 0 or done:
                    self._save_latest()
                json_logger.log(step_log)
                print("[avh_dp] " + " ".join("{}={:.4g}".format(k, v) for k, v in step_log.items()), flush=True)
                self.epoch += 1

        done_info = {"global_step": self.global_step, "total_steps": total_steps, "epochs": self.epoch,
                     "hours_this_session": (time.time() - session_t0) / 3600.0,
                     "checkpoint": str(self.get_checkpoint_path())}
        (pathlib.Path(self.output_dir) / "DONE.json").write_text(json.dumps(done_info, indent=1))
        print("[avh_dp] done " + json.dumps(done_info), flush=True)
