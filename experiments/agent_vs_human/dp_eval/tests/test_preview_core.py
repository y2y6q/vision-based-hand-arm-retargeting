"""Tests of the preview's torch-free parts (run in .venv-libero or .venv-dp).

    .venv-libero/Scripts/python.exe -m pytest experiments/agent_vs_human/dp_eval/tests -q
"""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import preview_core as pc  # noqa: E402
from avh_dp.core import abs_actions_to_policy  # noqa: E402
from build_dataset import abs_from_delta  # noqa: E402


def test_run_names_and_tasks():
    assert pc.parse_run_name("agent_1b_tomato_sauce") == ("agent_1b", "tomato_sauce")
    assert pc.parse_run_name("agent_butter") == ("agent", "butter")
    assert pc.parse_run_name("agent_2_bowl") == ("agent_2", "bowl")
    assert pc.parse_run_name("human_tomato_sauce") == ("human", "tomato_sauce")
    assert pc.parse_run_name("agent_1b_cake") is None
    assert pc.parse_run_name("MD5SUMS") is None
    assert pc.task_location("tomato_sauce") == ("libero_object", 5)
    assert pc.task_location("butter") == ("libero_object", 6)
    assert pc.task_location("bowl") == ("libero_spatial", 2)


def test_find_policies_order(tmp_path):
    for name in ("agent_1b_butter", "human_butter", "agent_tomato_sauce", "agent_butter", "agent_1b_tomato_sauce",
                 "junk"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "policy.pt").write_bytes(b"")
    (tmp_path / "agent_ketchup").mkdir()  # no policy.pt: skipped
    names = [e.name for e in pc.find_policies(tmp_path)]
    assert names == ["agent_tomato_sauce", "agent_1b_tomato_sauce", "agent_butter", "agent_1b_butter", "human_butter"]
    assert pc.find_policies(tmp_path)[1].label == "1B · tomato sauce"
    assert pc.find_policies(tmp_path)[4].label == "human · butter"


def test_preview_seed_is_its_own():
    assert pc.PREVIEW_SEED not in (2026, 2027)


def test_obs_history_pads_with_the_first_frame():
    history = pc.ObsHistory(2)
    with pytest.raises(RuntimeError):
        history.stacked()
    history.push({"x": np.array([0.0])})
    assert history.stacked()["x"].tolist() == [[0.0], [0.0]]
    history.push({"x": np.array([1.0])})
    history.push({"x": np.array([2.0])})
    assert history.stacked()["x"].tolist() == [[1.0], [2.0]]


def test_obs_frame_matches_the_training_format():
    image = np.zeros((128, 128, 3), np.uint8)
    image[0] = 10  # top row of the upright picture
    image[-1] = 250
    robot = {"joint_states": np.arange(7.0), "gripper_states": np.arange(24.0), "ee_pos": np.arange(3.0),
             "ee_ori": np.zeros(3)}
    frame = pc.obs_frame(image, image, robot)
    assert set(frame) == {"agentview_rgb", "eye_in_hand_rgb", "joint_states", "gripper_states", "ee_pos"}
    img = frame["agentview_rgb"]
    assert img.shape == (3, 128, 128) and img.dtype == np.float32
    assert img[0, 0, 0] == pytest.approx(250 / 255.0)  # rows flipped as in the datasets ("opengl")
    assert img[0, -1, 0] == pytest.approx(10 / 255.0)
    assert frame["gripper_states"].shape == (24,) and frame["gripper_states"].dtype == np.float32
    big = np.zeros((256, 256, 3), np.uint8)  # e.g. libero_collection's IMAGE_SIZE: refused, not silently cropped
    with pytest.raises(ValueError):
        pc.obs_frame(big, big, robot)


def test_env_action_inverts_the_dataset_conversion():
    rng = np.random.default_rng(3)
    low = np.r_[-0.05 * np.ones(3), -0.5 * np.ones(3), -np.ones(20)]
    high = -low
    for _ in range(20):
        site_pos = rng.uniform(-0.5, 0.5, 3)
        site_rot = Rotation.random(random_state=rng.integers(1 << 30)).as_matrix()
        delta = np.r_[rng.uniform(-0.04, 0.04, 3), rng.uniform(-0.4, 0.4, 3), rng.uniform(-1, 1, 20)]
        abs_action = abs_from_delta(delta, site_pos, site_rot)
        policy = abs_actions_to_policy(abs_action[None])[0]  # float32, as in the training data
        action, clipped = pc.env_action(policy, site_pos, site_rot, low, high)
        assert action.shape == (26,)
        np.testing.assert_allclose(action, delta, atol=2e-5)
        assert not clipped
    far = abs_from_delta(np.r_[0.3, 0, 0, 0, 0, 0, np.zeros(20)], np.zeros(3), np.eye(3))
    action, clipped = pc.env_action(abs_actions_to_policy(far[None])[0], np.zeros(3), np.eye(3), low, high)
    assert clipped and action[0] == pytest.approx(0.05)


def test_table_and_tries(tmp_path):
    table = pc.PreviewTable(tmp_path / pc.CSV_NAME)
    entry = pc.PolicyEntry("agent_butter", "agent", "butter", tmp_path / "policy.pt")
    assert table.next_try("agent_butter", 0) == 1
    record = pc.AttemptRecord(entry=entry, layout=0, placement_seed=2030060000, try_no=1, model_xml="",
                              started="2026-11-28 22:00:00", states=[np.zeros(2)] * 41, holds=[0] * 41,
                              infer_ms=[110.0, 120.0], clipped_steps=1, result="timeout")
    record.video = pc.attempt_video_name("20261128_220000", record)
    assert record.video == "20261128_220000_agent_butter_layout000_try1_timeout.mp4"
    row = table.append(pc.csv_row(record, time_text=record.started, device="GPU"))
    assert row["robot_s"] == "2.00" and row["steps"] == "40" and row["mean_infer_ms"] == "115"
    table.append(pc.csv_row(record, time_text=record.started, device="GPU"))
    assert table.next_try("agent_butter", 0) == 2
    assert table.next_try("agent_butter", 1) == 1
    with (tmp_path / pc.CSV_NAME).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and list(rows[0]) == list(pc.CSV_FIELDS)


def test_window_frame_size():
    pytest.importorskip("PIL")
    pytest.importorskip("cv2")
    from preview_window import HEIGHT, WIDTH, Painter, Panel

    frame = Painter().compose(np.zeros((576, 768, 3), np.uint8), np.zeros((128, 128, 3), np.uint8),
                              np.zeros((128, 128, 3), np.uint8),
                              Panel("策略 1A · butter", "布局 0", "机器人时间 0.0 / 30 s", "思考中…"))
    assert frame.shape == (HEIGHT, WIDTH, 3) and frame.dtype == np.uint8
    assert HEIGHT % 16 == 0 and WIDTH % 16 == 0  # the video encoder's block size
