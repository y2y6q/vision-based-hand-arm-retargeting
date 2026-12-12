"""Offline tests of the unified dataset builder's pure parts (no rendering): pauses, success filter, actions."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR))

import build_dataset as bd  # noqa: E402


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    return bd.axisangle_to_matrix(rng.normal(size=3))


def test_rotation_helpers_match_each_other():
    rng = np.random.default_rng(0)
    for _ in range(200):
        rotvec = rng.normal(size=3)
        rotvec *= min(1.0, 3.1 / np.linalg.norm(rotvec))  # angle below pi: unique axis-angle
        assert np.allclose(bd.matrix_to_axisangle(bd.axisangle_to_matrix(rotvec)), rotvec, atol=1e-9)
    assert np.allclose(bd.matrix_to_axisangle(np.eye(3)), 0.0)
    flip = bd.axisangle_to_matrix([0.0, 0.0, np.pi])
    assert np.isclose(np.linalg.norm(bd.matrix_to_axisangle(flip)), np.pi)


def test_abs_actions_turn_back_into_the_executed_action():
    rng = np.random.default_rng(1)
    for _ in range(100):
        action = np.concatenate((rng.normal(scale=0.02, size=3), rng.normal(scale=0.1, size=3), rng.uniform(-1, 1, 20)))
        site_pos, site_rot = rng.normal(size=3), random_rotation(rng)
        absolute = bd.abs_from_delta(action, site_pos, site_rot)
        assert absolute.shape == (26,) and np.allclose(absolute[6:], action[6:])
        assert np.allclose(absolute[:3], site_pos + action[:3])
        assert np.allclose(bd.delta_from_abs(absolute, site_pos, site_rot), action, atol=1e-9)


def test_pause_frames_are_still_arm_and_unchanged_hand():
    actions = np.zeros((8, 26))
    actions[:, 6:] = 0.3
    actions[2, 0] = 0.01  # the arm moves
    actions[4, 6] = 0.5  # the hand changes at step 4 ...
    actions[5:, 6] = 0.5  # ... and then holds
    actions[6, 3] = 0.05  # the arm turns
    actions[7, :3] = 0.0004  # hold error inside the limit
    assert bd.pause_mask(actions).tolist() == [True, True, False, True, False, True, False, True]
    actions[7, 6:] += 0.005  # camera-hand jitter inside PAUSE_HAND
    assert bd.pause_mask(actions)[7]
    actions[7, 6:] += 0.02
    assert not bd.pause_mask(actions)[7]


def test_kept_steps_trim_before_the_first_command_and_keep_the_ends():
    actions = np.zeros((10, 26))
    actions[[1, 4, 5], 0] = 0.02
    kept = bd.kept_steps(actions, first=3)
    assert kept.tolist() == [3, 4, 5, 9]  # 3: first command step; 9: last step (the success)
    assert bd.kept_steps(actions, first=50).tolist() == [9]


def test_only_demos_that_end_in_a_success_are_used():
    assert bd.is_success({"success": np.array([0, 0, 1], dtype=bool)})
    assert not bd.is_success({"success": np.array([1, 1, 0], dtype=bool)})
    assert bd.is_success({})  # older demos without the record: the entries only save successes


def test_summary_merges_by_source_suite_task(tmp_path):
    path = tmp_path / "summary.csv"
    bd.write_summary(path, [{"source": "agent", "suite": "libero_object", "task_id": 4, "demos": 3}])
    bd.write_summary(path, [{"source": "human", "suite": "libero_object", "task_id": 4, "demos": 5},
                            {"source": "agent", "suite": "libero_object", "task_id": 4, "demos": 7}])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert tuple(rows[0]) == bd.SUMMARY_FIELDS
    assert [(r["source"], r["demos"]) for r in rows] == [("agent", "7"), ("human", "5")]


def test_owner_codes_extend_the_human_entry_codes():
    from wrist_teleop.libero_collection import ARM_OWNERS

    assert bd.ARM_OWNER_CODES[:len(ARM_OWNERS)] == tuple(ARM_OWNERS) and bd.ARM_OWNER_CODES[-1] == "agent"
    sys.path.insert(0, str(EXP_DIR / "agent"))
    from llm_agent.recorder import AGENT_ARM_OWNERS

    assert tuple(AGENT_ARM_OWNERS) == bd.ARM_OWNER_CODES


def test_both_agent_directions_are_sources(tmp_path, capsys):
    assert bd.AGENT_SOURCES == ("agent", "agent_1b", "agent_2") and bd.SOURCES == ("human",) + bd.AGENT_SOURCES
    assert bd.main(["--source", "agent_2", "--data-root", str(tmp_path)]) == 1  # no demos yet: nothing built
    assert bd.main(["--source", "agent_1b", "--data-root", str(tmp_path)]) == 1  # no demos yet: nothing built
    assert "no demos found" in capsys.readouterr().out
