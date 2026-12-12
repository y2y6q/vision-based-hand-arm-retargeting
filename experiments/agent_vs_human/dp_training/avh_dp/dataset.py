"""Image dataset for the agent-vs-human hdf5 files.

Adapted from ``RobomimicReplayImageDataset`` in the official Diffusion Policy code
(https://github.com/real-stanford/diffusion_policy, MIT License, Copyright (c) 2023
Columbia Artificial Intelligence and Robotics Lab). Changes:

1. reads ``abs_actions`` (26-D) instead of ``actions`` and converts it to 29-D with our own
   rotation code (``core.py``), so pytorch3d is not needed;
2. the action normalizer is always the single-arm one (positions min-max, the other 26 dims
   unchanged); the official code picks the dual-arm one for any action wider than 10;
3. low-dim keys ending in ``_states`` get the range normalizer (the official code raises);
4. images are kept as plain uint8 arrays in memory (the official code stores them JPEG2000
   compressed in zarr, which needs imagecodecs and decodes every sample on the CPU).

Sampling, padding, the validation split and ``__getitem__`` are unchanged.
"""
from __future__ import annotations

import copy
from typing import Dict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from diffusion_policy.common.normalize_util import (
    array_to_stats,
    get_identity_normalizer_from_stat,
    get_image_range_normalizer,
    get_range_normalizer_from_stat,
    robomimic_abs_action_only_normalizer_from_stat,
)
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler, get_val_mask
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer

from avh_dp.core import POLICY_ACTION_DIM, load_demos, lowdim_normalizer_kind, split_obs_keys


class AvhReplayImageDataset(BaseImageDataset):
    def __init__(self, shape_meta: dict, dataset_path: str, horizon: int = 1, pad_before: int = 0,
                 pad_after: int = 0, n_obs_steps: int = None, action_key: str = "abs_actions",
                 seed: int = 42, val_ratio: float = 0.0, max_demos: int = None):
        data, episode_ends = load_demos(dataset_path, shape_meta, action_key=action_key, max_demos=max_demos)
        replay_buffer = ReplayBuffer({"data": data, "meta": {"episode_ends": episode_ends}})
        rgb_keys, lowdim_keys = split_obs_keys(shape_meta)
        for key in lowdim_keys:
            lowdim_normalizer_kind(key)  # fail at start-up, not after the first epoch

        key_first_k = dict()
        if n_obs_steps is not None:
            for key in rgb_keys + lowdim_keys:
                key_first_k[key] = n_obs_steps

        val_mask = get_val_mask(n_episodes=replay_buffer.n_episodes, val_ratio=val_ratio, seed=seed)
        train_mask = ~val_mask
        self.sampler = SequenceSampler(replay_buffer=replay_buffer, sequence_length=horizon,
                                       pad_before=pad_before, pad_after=pad_after,
                                       episode_mask=train_mask, key_first_k=key_first_k)
        self.replay_buffer = replay_buffer
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.n_obs_steps = n_obs_steps
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        print("[avh_dp] {}: {} demos ({} train), {} steps, {} training samples".format(
            dataset_path, replay_buffer.n_episodes, int(train_mask.sum()), int(episode_ends[-1]),
            len(self.sampler)), flush=True)

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(replay_buffer=self.replay_buffer, sequence_length=self.horizon,
                                          pad_before=self.pad_before, pad_after=self.pad_after,
                                          episode_mask=~self.train_mask)
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()
        stat = array_to_stats(self.replay_buffer["action"])
        assert stat["mean"].shape[-1] == POLICY_ACTION_DIM
        normalizer["action"] = robomimic_abs_action_only_normalizer_from_stat(stat)
        for key in self.lowdim_keys:
            stat = array_to_stats(self.replay_buffer[key])
            if lowdim_normalizer_kind(key) == "range":
                normalizer[key] = get_range_normalizer_from_stat(stat)
            else:
                normalizer[key] = get_identity_normalizer_from_stat(stat)
        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer["action"])

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        threadpool_limits(1)
        data = self.sampler.sample_sequence(idx)
        t_slice = slice(self.n_obs_steps)
        obs_dict = dict()
        for key in self.rgb_keys:
            # T,H,W,C uint8 -> T,C,H,W float in 0..1
            obs_dict[key] = np.moveaxis(data[key][t_slice], -1, 1).astype(np.float32) / 255.0
            del data[key]
        for key in self.lowdim_keys:
            obs_dict[key] = data[key][t_slice].astype(np.float32)
            del data[key]
        return {
            "obs": dict_apply(obs_dict, torch.from_numpy),
            "action": torch.from_numpy(data["action"].astype(np.float32)),
        }
