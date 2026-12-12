"""Local tests that need no new packages (numpy, scipy, h5py, hydra/omegaconf).

    .venv-libero/Scripts/python.exe -m pytest experiments/agent_vs_human/dp_training/tests -q
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from avh_dp import core  # noqa: E402

DATA_ROOT = HERE.parents[2] / "data" / "agent_vs_human" / "datasets"
SHAPE_META = {
    "obs": {
        "agentview_rgb": {"shape": [3, 128, 128], "type": "rgb"},
        "eye_in_hand_rgb": {"shape": [3, 128, 128], "type": "rgb"},
        "joint_states": {"shape": [7]},
        "gripper_states": {"shape": [24]},
        "ee_pos": {"shape": [3]},
    },
    "action": {"shape": [29]},
}


def _random_rotvecs(n, seed=0):
    rng = np.random.default_rng(seed)
    v = Rotation.random(n, random_state=seed).as_rotvec()
    special = np.array([[0, 0, 0], [1e-9, 0, 0], [np.pi, 0, 0], [0, np.pi - 1e-7, 0], [1, 1, 1]])
    special[4] *= np.pi / np.linalg.norm(special[4])
    return np.concatenate((v, special, rng.normal(size=(5, 3)) * 0.01))


def test_axis_angle_to_matrix_matches_scipy():
    v = _random_rotvecs(200)
    assert np.allclose(core.axis_angle_to_matrix(v), Rotation.from_rotvec(v).as_matrix(), atol=1e-9)


def test_rotation_6d_is_first_two_rows_and_round_trips():
    m = Rotation.from_rotvec(_random_rotvecs(200)).as_matrix()
    d6 = core.matrix_to_rotation_6d(m)
    assert np.allclose(d6[:, :3], m[:, 0, :]) and np.allclose(d6[:, 3:], m[:, 1, :])
    assert np.allclose(core.rotation_6d_to_matrix(d6), m, atol=1e-9)
    noisy = d6 + np.random.default_rng(1).normal(size=d6.shape) * 0.05  # network output is not exact
    r = core.rotation_6d_to_matrix(noisy)
    assert np.allclose(r @ np.swapaxes(r, -1, -2), np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(r), 1.0)


def test_matrix_to_axis_angle_matches_scipy_rotation():
    v = _random_rotvecs(200)
    back = core.matrix_to_axis_angle(Rotation.from_rotvec(v).as_matrix())
    # same rotation (axis-angle is not unique at pi), angle in [0, pi]
    assert np.allclose(Rotation.from_rotvec(back).as_matrix(), Rotation.from_rotvec(v).as_matrix(), atol=1e-7)
    assert np.all(np.linalg.norm(back, axis=1) <= np.pi + 1e-9)
    small = np.linalg.norm(v, axis=1) < 3.0
    assert np.allclose(back[small], v[small], atol=1e-7)


def test_action_conversion_round_trip():
    rng = np.random.default_rng(2)
    a = np.concatenate((rng.uniform(-0.3, 0.4, (50, 3)), _random_rotvecs(45)[:50] * 0.9,
                        rng.uniform(-1, 1, (50, 20))), axis=1)
    p = core.abs_actions_to_policy(a)
    assert p.shape == (50, 29) and p.dtype == np.float32
    back = core.policy_to_abs_actions(p)
    assert np.allclose(back[:, :3], a[:, :3], atol=1e-6) and np.allclose(back[:, 6:], a[:, 6:], atol=1e-6)
    assert np.allclose(Rotation.from_rotvec(back[:, 3:6]).as_matrix(), Rotation.from_rotvec(a[:, 3:6]).as_matrix(), atol=1e-5)
    with pytest.raises(ValueError):
        core.abs_actions_to_policy(np.zeros((3, 7)))


def test_lowdim_normalizer_rules():
    assert [core.lowdim_normalizer_kind(k) for k in ("joint_states", "gripper_states", "ee_pos", "robot0_gripper_qpos")] == ["range"] * 4
    assert core.lowdim_normalizer_kind("robot0_eef_quat") == "identity"
    with pytest.raises(ValueError):
        core.lowdim_normalizer_kind("ee_ori")


def test_task_table_matches_files_on_disk():
    if not DATA_ROOT.is_dir():
        pytest.skip("datasets not built here")
    for source in core.SOURCES:
        for rel in core.TASK_FILES.values():
            assert (DATA_ROOT / source / rel).is_file(), (source, rel)


@pytest.mark.parametrize("source", core.SOURCES)
def test_load_demos_on_real_data(source):
    path = DATA_ROOT / source / core.TASK_FILES["tomato_sauce"]
    if not path.is_file():
        pytest.skip("datasets not built here")
    import h5py

    data, ends = core.load_demos(str(path), SHAPE_META, max_demos=2)
    with h5py.File(str(path), "r") as f:
        lens = [f["data/demo_{}/abs_actions".format(i)].shape[0] for i in range(2)]
        raw = np.concatenate([f["data/demo_{}/abs_actions".format(i)][:] for i in range(2)])
        img_last = f["data/demo_1/obs/agentview_rgb"][-1]
    assert ends.tolist() == np.cumsum(lens).tolist()
    assert data["agentview_rgb"].shape == (ends[-1], 128, 128, 3) and data["agentview_rgb"].dtype == np.uint8
    assert np.array_equal(data["agentview_rgb"][-1], img_last)
    assert data["joint_states"].shape == (ends[-1], 7) and data["gripper_states"].shape == (ends[-1], 24)
    assert data["action"].shape == (ends[-1], 29)
    assert np.allclose(data["action"][:, :3], raw[:, :3], atol=1e-6)
    assert np.allclose(data["action"][:, 9:], raw[:, 6:], atol=1e-6)
    rot = core.rotation_6d_to_matrix(data["action"][:, 3:9])
    assert np.allclose(rot, Rotation.from_rotvec(raw[:, 3:6]).as_matrix(), atol=1e-5)


@pytest.mark.parametrize("source", core.SOURCES)
def test_policy_action_back_to_delta_matches_stored_actions(source):
    """29-D policy action -> abs_actions -> delta (build_dataset.delta_from_abs) == stored executed action.

    The controller site pose: position = obs/ee_pos, rotation = R(obs/ee_ori) @ SITE_IN_EE (fixed).
    A trained policy must use the site pose read from the sim (site_xpos / site_xmat) the same way.
    """
    path = DATA_ROOT / source / core.TASK_FILES["bowl"]
    if not path.is_file():
        pytest.skip("datasets not built here")
    import h5py

    sys.path.insert(0, str(HERE.parent))
    import build_dataset as bd

    site_in_ee = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    with h5py.File(str(path), "r") as f:
        for i in (0, 49):
            g = f["data/demo_{}".format(i)]
            stored, abs26 = g["actions"][:], g["abs_actions"][:]
            pos, ori = g["obs/ee_pos"][:], g["obs/ee_ori"][:]
            back = core.policy_to_abs_actions(core.abs_actions_to_policy(abs26))
            for t in range(len(stored)):
                site_rot = Rotation.from_rotvec(ori[t]).as_matrix() @ site_in_ee
                d = bd.delta_from_abs(back[t], pos[t], site_rot)
                assert np.allclose(d[:3], stored[t, :3], atol=1e-6) and np.allclose(d[6:], stored[t, 6:], atol=1e-6)
                err = Rotation.from_rotvec(d[3:6]) * Rotation.from_rotvec(stored[t, 3:6]).inv()
                assert err.magnitude() < 1e-6


def test_config_composes_for_every_policy():
    hydra = pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    for source in core.SOURCES:
        for task in core.TASK_FILES:
            with initialize_config_dir(config_dir=str(HERE / "config"), version_base=None):
                cfg = compose(config_name="avh_dp_cnn", overrides=[
                    "source=" + source, "task_key=" + task, "data_root=" + str(DATA_ROOT)])
            assert cfg.dataset.dataset_path == str(DATA_ROOT) + "/" + source + "/" + core.TASK_FILES[task]
            if DATA_ROOT.is_dir():
                assert pathlib.Path(cfg.dataset.dataset_path).is_file()
            assert OmegaConf.to_container(cfg.shape_meta, resolve=True) == SHAPE_META
            assert cfg.dataset.pad_before == 1 and cfg.dataset.pad_after == 7
            assert cfg.policy.num_inference_steps == 10 and list(cfg.policy.crop_shape) == [116, 116]
            assert list(cfg.policy.down_dims) == [256, 512, 1024]
            assert cfg.dataset.action_key == "abs_actions" and cfg.training.total_steps == 100000
