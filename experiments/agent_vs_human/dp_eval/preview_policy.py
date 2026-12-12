"""Load an exported Diffusion Policy (``policy.pt`` from ``rivanna/export_policy.py``) and run it.

Runs in .venv-dp (GPU torch 1.11 + diffusers 0.11.1; LIBERO, robosuite and robomimic come from
.venv-libero through ``libero_overlay.pth``).

Two local adjustments, both outside the official code (nothing in third_party is changed):

- ``zarr``: the official normalizer imports it for type hints and its training-time fit only;
  when it is not installed a placeholder module stands in (never used at inference).
- normalizer parameters: the official loader nests ``nn.ParameterDict``s, which torch 1.11
  refuses (the official environment pins torch 1.12). The same ``scale`` / ``offset`` tensors
  are put into a ``ModuleDict`` of ``ParameterDict``s instead; ``normalize`` / ``unnormalize``
  read only those two. ``input_stats`` (training statistics, unused at inference) is left out.
"""
from __future__ import annotations

import pathlib
import sys
import types
from typing import Any, Dict, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
DP_ROOT = ROOT / "third_party" / "diffusion_policy"
NORMALIZER_PREFIX = "normalizer.params_dict."
NORMALIZER_FIELDS = ("scale", "offset")


def _setup_imports() -> None:
    if str(DP_ROOT) not in sys.path:
        sys.path.insert(0, str(DP_ROOT))
    try:
        import zarr  # noqa: F401
    except ImportError:
        stub = types.ModuleType("zarr")
        stub.Array = type("Array", (), {})  # only named in isinstance checks of the training-time fit
        sys.modules["zarr"] = stub


def _normalizer_params(state: Dict[str, Any]):
    import torch.nn as nn

    fields: Dict[str, Dict[str, Any]] = {}
    for key, value in state.items():
        if key.startswith(NORMALIZER_PREFIX):
            parts = key[len(NORMALIZER_PREFIX):].split(".")
            if len(parts) == 2 and parts[1] in NORMALIZER_FIELDS:
                fields.setdefault(parts[0], {})[parts[1]] = value
    if not fields or any(set(p) != set(NORMALIZER_FIELDS) for p in fields.values()):
        raise ValueError("normalizer scale/offset missing in the exported state dict")
    return nn.ModuleDict({
        name: nn.ParameterDict({k: nn.Parameter(v.clone(), requires_grad=False) for k, v in params.items()})
        for name, params in fields.items()})


class LoadedPolicy:
    """One policy on one device, with its config and export info."""

    def __init__(self, path: pathlib.Path, device: str = "auto") -> None:
        _setup_imports()
        import hydra
        import torch
        from omegaconf import OmegaConf

        self.torch = torch
        payload = torch.load(str(path), map_location="cpu")
        self.cfg = OmegaConf.create(payload["cfg_yaml"])
        self.info = {k: payload.get(k) for k in ("global_step", "epoch", "source", "task_key", "exported_with_torch")}
        policy = hydra.utils.instantiate(self.cfg.policy)
        state = payload["state_dict"]
        body = {k: v for k, v in state.items() if not k.startswith(NORMALIZER_PREFIX)}
        missing, unexpected = policy.load_state_dict(body, strict=False)
        if missing or unexpected:
            raise ValueError("state dict mismatch: missing {} unexpected {}".format(missing[:5], unexpected[:5]))
        policy.normalizer.params_dict = _normalizer_params(state)
        self._check_loaded(policy, state)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.policy = policy.eval().to(self.device)
        self.n_obs_steps = int(self.cfg.n_obs_steps)
        self.n_action_steps = int(self.cfg.n_action_steps)
        self.obs_keys = list(self.cfg.shape_meta.obs.keys())

    @staticmethod
    def _check_loaded(policy: Any, state: Dict[str, Any]) -> None:
        """Every exported tensor except the training statistics is now in the policy, unchanged."""
        own = policy.state_dict()
        expected = {k for k in state if ".input_stats." not in k}
        if set(own) != expected:
            raise ValueError("loaded keys differ: {} / {}".format(sorted(set(own) - expected)[:5],
                                                                   sorted(expected - set(own))[:5]))
        for key in expected:
            if not bool((own[key].cpu() == state[key]).all()):
                raise ValueError("tensor {} changed while loading".format(key))

    def predict(self, obs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """obs: key -> (n_obs_steps, ...) float32. Returns (executed chunk (n_action_steps, 29), full plan (16, 29))."""
        torch = self.torch
        batch = {k: torch.from_numpy(np.ascontiguousarray(obs[k][None])).to(self.device) for k in self.obs_keys}
        with torch.no_grad():
            out = self.policy.predict_action(batch)
        return out["action"][0].cpu().numpy().astype(np.float64), out["action_pred"][0].cpu().numpy().astype(np.float64)

    def device_name(self) -> str:
        if self.device.type == "cuda":
            return self.torch.cuda.get_device_name(self.device)
        return "CPU"
