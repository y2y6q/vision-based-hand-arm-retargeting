"""Numpy/h5py-only helpers for Diffusion Policy training on the agent-vs-human datasets.

Kept free of torch, zarr and diffusers so they can be tested on the local machine.

Action layout (``abs_actions`` written by ``experiments/agent_vs_human/build_dataset.py``)::

    [0:3]  desired end-effector position, world frame (m)
    [3:6]  desired end-effector orientation, axis-angle, world frame (rad)
    [6:26] 20 Shadow hand targets, already in -1..1

Policy action (29-D) = position (3) + rotation 6D (6) + hand (20). The 6D rotation is the
first two ROWS of the rotation matrix, the same convention as pytorch3d's
``matrix_to_rotation_6d`` that the official Diffusion Policy code uses.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

# direction 1A (18 finger motors), 1B (7 finger knobs), 2 (full control), then the human demos (SpaceMouse + webcam)
SOURCES = ("agent", "agent_1b", "agent_2", "human")
TASK_FILES = {
    "ketchup": "libero_object/task04_pick_up_the_ketchup_and_place_it_in_the_basket.hdf5",
    "tomato_sauce": "libero_object/task05_pick_up_the_tomato_sauce_and_place_it_in_the_basket.hdf5",
    "butter": "libero_object/task06_pick_up_the_butter_and_place_it_in_the_basket.hdf5",
    "bowl": "libero_spatial/task02_pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate.hdf5",
}
RAW_ACTION_DIM = 26
POLICY_ACTION_DIM = 29


# ---------------------------------------------------------------- rotations
def axis_angle_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle -> (..., 3, 3) rotation matrix (Rodrigues)."""
    v = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(angle < 1e-12, 1.0, angle)
    axis = np.where(angle < 1e-12, 0.0, v / safe)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    k = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(v.shape[:-1] + (3, 3))
    s = np.sin(angle)[..., None]
    c = np.cos(angle)[..., None]
    eye = np.broadcast_to(np.eye(3), k.shape)
    return eye + s * k + (1.0 - c) * (k @ k)


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6): first two rows, as pytorch3d.transforms.matrix_to_rotation_6d."""
    m = np.asarray(matrix, dtype=np.float64)
    return m[..., :2, :].reshape(m.shape[:-2] + (6,))


def rotation_6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3) by Gram-Schmidt, as pytorch3d.transforms.rotation_6d_to_matrix."""
    d = np.asarray(d6, dtype=np.float64)
    a1, a2 = d[..., :3], d[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-2)


def matrix_to_axis_angle(matrix: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 3) axis-angle, angle in [0, pi]. Goes through a unit quaternion."""
    m = np.asarray(matrix, dtype=np.float64)
    flat = m.reshape(-1, 3, 3)
    quats = np.empty((flat.shape[0], 4))  # w, x, y, z
    for i, r in enumerate(flat):
        tr = np.trace(r)
        if tr > max(r[0, 0], r[1, 1], r[2, 2]):
            s = 2.0 * np.sqrt(1.0 + tr)
            q = (0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s)
        elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
            q = ((r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s)
        elif r[1, 1] >= r[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
            q = ((r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s)
        else:
            s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
            q = ((r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s)
        q = np.asarray(q)
        quats[i] = q / np.linalg.norm(q) * (1.0 if q[0] >= 0 else -1.0)
    w = np.clip(quats[:, 0], -1.0, 1.0)
    sin_half = np.linalg.norm(quats[:, 1:], axis=1)
    angle = 2.0 * np.arctan2(sin_half, w)
    scale = np.where(sin_half < 1e-12, 2.0, angle / np.where(sin_half < 1e-12, 1.0, sin_half))
    return (quats[:, 1:] * scale[:, None]).reshape(m.shape[:-2] + (3,))


# ---------------------------------------------------------------- actions
def abs_actions_to_policy(abs_actions: np.ndarray) -> np.ndarray:
    """(T, 26) abs_actions -> (T, 29) policy actions (position, rotation 6D, hand), float32."""
    a = np.asarray(abs_actions, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != RAW_ACTION_DIM:
        raise ValueError("expected (T, {}) abs_actions, got {}".format(RAW_ACTION_DIM, a.shape))
    rot6d = matrix_to_rotation_6d(axis_angle_to_matrix(a[:, 3:6]))
    return np.concatenate((a[:, :3], rot6d, a[:, 6:]), axis=1).astype(np.float32)


def policy_to_abs_actions(policy_actions: np.ndarray) -> np.ndarray:
    """(..., 29) policy actions -> (..., 26) abs_actions (for running a trained policy)."""
    p = np.asarray(policy_actions, dtype=np.float64)
    if p.shape[-1] != POLICY_ACTION_DIM:
        raise ValueError("expected (..., {}) policy actions, got {}".format(POLICY_ACTION_DIM, p.shape))
    rotvec = matrix_to_axis_angle(rotation_6d_to_matrix(p[..., 3:9]))
    return np.concatenate((p[..., :3], rotvec, p[..., 9:]), axis=-1)


# ---------------------------------------------------------------- normalizer rules
def lowdim_normalizer_kind(key: str) -> str:
    """Which normalizer a low-dim obs key gets: 'range' (min-max to -1..1) or 'identity'.

    The official code only knows keys ending in pos / qpos (range) and quat (identity) and
    raises on anything else; our joint_states / gripper_states get the range normalizer too.
    """
    if key.endswith("pos") or key.endswith("_states"):
        return "range"
    if key.endswith("quat"):
        return "identity"
    raise ValueError("no normalizer rule for low-dim key {!r}".format(key))


# ---------------------------------------------------------------- loading
def split_obs_keys(shape_meta: dict) -> Tuple[List[str], List[str]]:
    rgb, lowdim = [], []
    for key, attr in shape_meta["obs"].items():
        kind = attr.get("type", "low_dim")
        if kind == "rgb":
            rgb.append(key)
        elif kind == "low_dim":
            lowdim.append(key)
        else:
            raise ValueError("unsupported obs type {!r} for {!r}".format(kind, key))
    return rgb, lowdim


def load_demos(dataset_path: str, shape_meta: dict, action_key: str = "abs_actions",
               max_demos: int = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Read demo_0..demo_{N-1} into flat arrays (images stay uint8 HWC, no compression).

    Returns (data, episode_ends): data['action'] is (T, 29) float32, low-dim keys float32.
    """
    import h5py

    rgb_keys, lowdim_keys = split_obs_keys(shape_meta)
    act_dim = tuple(shape_meta["action"]["shape"])
    if act_dim != (POLICY_ACTION_DIM,):
        raise ValueError("shape_meta action must be [{}], got {}".format(POLICY_ACTION_DIM, list(act_dim)))
    with h5py.File(dataset_path, "r") as f:
        demos = f["data"]
        names = [k for k in demos.keys() if k.startswith("demo_")]
        n = len(names)
        if sorted(names) != sorted("demo_{}".format(i) for i in range(n)) or n == 0:
            raise ValueError("{}: demos must be demo_0..demo_N-1, found {}".format(dataset_path, sorted(names)[:5]))
        if max_demos is not None:
            n = min(n, max_demos)
        lengths = [demos["demo_{}".format(i)][action_key].shape[0] for i in range(n)]
        ends = np.cumsum(lengths).astype(np.int64)
        total = int(ends[-1])
        data = {}
        for key in rgb_keys:
            c, h, w = shape_meta["obs"][key]["shape"]
            data[key] = np.empty((total, h, w, c), dtype=np.uint8)
        for key in lowdim_keys:
            data[key] = np.empty((total,) + tuple(shape_meta["obs"][key]["shape"]), dtype=np.float32)
        data["action"] = np.empty((total, POLICY_ACTION_DIM), dtype=np.float32)
        start = 0
        for i in range(n):
            g = demos["demo_{}".format(i)]
            end = int(ends[i])
            data["action"][start:end] = abs_actions_to_policy(g[action_key][:])
            for key in rgb_keys + lowdim_keys:
                arr = g["obs"][key][:]
                if arr.shape[1:] != data[key].shape[1:] or arr.shape[0] != end - start:
                    raise ValueError("demo_{} obs/{} has shape {}, expected ({},)+{}".format(
                        i, key, arr.shape, end - start, data[key].shape[1:]))
                data[key][start:end] = arr
            start = end
    for key, arr in data.items():
        if arr.dtype != np.uint8 and not np.all(np.isfinite(arr)):
            raise ValueError("{}: non-finite values in {}".format(dataset_path, key))
    return data, ends
