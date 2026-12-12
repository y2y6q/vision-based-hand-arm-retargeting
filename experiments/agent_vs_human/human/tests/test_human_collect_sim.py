"""The human collection on the real collection entry and simulator (no SpaceMouse, no camera): a scripted
SpaceMouse moves the arm, a step hook presses keys and puts the object into its goal.

Checks: the robot-time limit (failed, "time limit N s"), M and S do nothing, every real attempt has a row and a
video, successes have raw demos, Q then the same command resumes on the next layout and stops at the target,
practice writes nothing into the data folder, and build_dataset's human source reads the demos into the same
layout as an agent dataset. Needs .venv-libero (robosuite 1.4); about 2-4 minutes.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pytest

HUMAN_DIR = Path(__file__).resolve().parents[1]
ROOT = HUMAN_DIR.parents[2]
sys.path.insert(0, str(ROOT / "src"))

robosuite = pytest.importorskip("robosuite")
if not robosuite.__version__.startswith("1.4"):
    pytest.skip("needs .venv-libero (robosuite 1.4)", allow_module_level=True)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


human = _load("run_human_collect", HUMAN_DIR / "run_human_collect.py")
build_dataset = _load("agent_vs_human_build_dataset", HUMAN_DIR.parent / "build_dataset.py")

LIMIT_S = 1.5  # a short robot-time limit for the test (the real one is 20 s)
AGENT_DATA = ROOT / "data" / "agent_vs_human" / "agent" / "libero_object"


def _teleport_into_goal(env) -> None:
    """Put each goal object 3-5 cm above its goal region / object, at rest (as tests/test_libero_collection.py)."""
    for state in env.parsed_problem["goal_state"]:
        name, target = state[1], state[2]
        joint = env.get_object(name).joints[-1]
        if target in env.object_sites_dict:
            place = np.array(env.sim.data.get_site_xpos(target), dtype=np.float64) + (0.0, 0.0, 0.03)
        else:
            place = np.array(env.sim.data.body_xpos[env.obj_body_id[target]], dtype=np.float64) + (0.0, 0.0, 0.05)
        qpos = np.array(env.sim.data.get_joint_qpos(joint), dtype=np.float64)
        qpos[:3] = place
        env.sim.data.set_joint_qpos(joint, qpos)
        env.sim.data.set_joint_qvel(joint, np.zeros(6))
    env.sim.forward()


class ScriptedDevice:
    """A SpaceMouse that pushes forward for the first 3 polls after each reset, then rests."""

    def __init__(self, config) -> None:
        self.raw = 0.6 * float(np.asarray(config.raw_ranges, dtype=np.float64)[0])
        self.polls = 0

    def open(self):
        return {"product_string": "scripted-test-device"}

    def reset_input_state(self) -> None:
        self.polls = 0

    def poll(self):
        from wrist_teleop.device import MotionSample

        self.polls += 1
        axes = np.zeros(6, dtype=np.float64)
        if self.polls <= 3:
            axes[0] = self.raw
        return MotionSample(axes.copy(), (False,) * 8, True, True, time.monotonic(), buttons_valid=True,
                            calibrated_axes=axes.copy(), zero_bias_axes=np.zeros(6), neutral_locked=True,
                            calibration_state="scripted")

    def close(self) -> None:
        return None


def script_hook(plan):
    """``plan[run_attempt]`` = "timeout" (only M and S, ignored), "success" (object into the goal) or "quit"."""
    mounts = []

    def hook(env, info):
        mounts.append(info.mount)
        what = plan.get(info.attempt)
        if what == "timeout" and info.step == 2:
            return "m"
        if what == "timeout" and info.step == 4:
            return "s"
        if what == "success" and info.step == 3:
            _teleport_into_goal(env)
        if what == "quit" and info.step == 5:
            return "q"
        return None

    hook.mounts = mounts
    return hook


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def h5_layout(path: Path) -> dict[str, tuple]:
    """Every dataset under data/demo_0 -> (shape[1:], dtype); and the data attrs' names."""
    import h5py

    out: dict[str, tuple] = {}
    with h5py.File(path, "r") as handle:
        out["data.attrs"] = tuple(sorted(handle["data"].attrs))
        out["demo.attrs"] = tuple(sorted(handle["data/demo_0"].attrs))

        def visit(name, node):
            if isinstance(node, h5py.Dataset):
                out[name] = (node.shape[1:], str(node.dtype))

        handle["data/demo_0"].visititems(visit)
    return out


def test_real_and_practice_runs_then_build_dataset(tmp_path):
    from wrist_teleop.config import WristConfig
    from wrist_teleop.libero_collection import read_demo_file

    config = WristConfig.load(ROOT / "configs" / "spacemouse_wrist.json")
    avh = tmp_path / "agent_vs_human"
    data_root, practice_root, logs = avh / "human", tmp_path / "practice", tmp_path / "logs"
    def settings(mode):
        entry_kwargs = dict(headless=True, camera_display=False, hand_control="off", view_size=(960, 540),
                            planner_backend="straight", duration_s=60.0,
                            device=ScriptedDevice(config))  # a new one per run: it pushes after each reset only
        return human.HumanSettings(task="ketchup", mode=mode, demos_per_task=2, max_robot_s=LIMIT_S, operator="test",
                                   data_root=data_root, practice_root=practice_root, log_root=logs,
                                   entry_kwargs=entry_kwargs)

    # Real run 1: time limit (M and S pressed: nothing happens), a success, then Q.
    hook = script_hook({1: "timeout", 2: "success", 3: "quit"})
    first = human.run_human_collect(config, settings("real"), language="ketchup", hook=hook)
    assert first.exit_code == 0 and first.reason == "stopped (Q: quit); the same command resumes"
    assert set(hook.mounts) == {"forward"}
    # Real run 2, the same command: resumes on the next layout and stops at the target.
    second = human.run_human_collect(config, settings("real"), language="ketchup", hook=script_hook({1: "success"}))
    assert second.exit_code == 0 and second.reason == "2 successes reached"
    third = human.run_human_collect(config, settings("real"), language="ketchup")
    assert third.reason == "already 2 successes"

    suite_root = data_root / "libero_object"
    rows = read_rows(suite_root / "attempts.csv")
    assert [(r["result"], r["ended_by"]) for r in rows] == [
        ("failed", "time limit 1.5 s"), ("success", "goal held 0.5 s"), ("quit", "Q: quit"),
        ("success", "goal held 0.5 s")]
    assert [r["layout"] for r in rows] == ["0", "1", "2", "3"]
    assert {(r["task_id"], r["hand_mount"], r["operator"]) for r in rows} == {("4", "forward", "test")}
    assert LIMIT_S < float(rows[0]["time_s"]) <= LIMIT_S + 0.1  # robot time, stopped at once
    assert all(r["video"] for r in rows)  # every attempt recorded, without S
    assert sorted(p.name for p in (suite_root / "videos").iterdir()) == sorted(r["video"] for r in rows)
    assert all((suite_root / "videos" / r["video"]).stat().st_size > 10_000 for r in rows)
    demos = sorted(suite_root.glob("task04_*/demo_*.hdf5"))
    assert [p.name for p in demos] == ["demo_000.hdf5", "demo_001.hdf5"]
    for path, row in zip(demos, (rows[1], rows[3])):
        arrays, attrs, _xml = read_demo_file(path)
        assert attrs["time_limit_s"] == LIMIT_S and attrs["hand_mount"] == "forward" and attrs["base_seed"] == 2026
        assert attrs["duration_s"] == pytest.approx(float(row["time_s"]), abs=0.01)  # the table shows robot time
        assert arrays["actions"].shape[1] == 26 and bool(arrays["success"][-1])
    events = [json.loads(line) for folder in sorted(logs.iterdir())
              for line in (folder / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events if e.get("event") in ("time_limit", "hand_mount_switch")] == ["time_limit"]

    # Practice: other layouts, the same limit, nothing into the data folder.
    before = sorted(p.relative_to(data_root).as_posix() for p in data_root.rglob("*"))
    practice = human.run_human_collect(config, settings("practice"), language="ketchup",
                                       hook=script_hook({1: "timeout", 2: "success", 3: "quit"}))
    assert practice.exit_code == 0 and practice.reason == "practice ended (Q: quit)"
    assert sorted(p.relative_to(data_root).as_posix() for p in data_root.rglob("*")) == before
    summary = human.read_practice_rows(practice_root / human.PRACTICE_CSV)
    assert [(r["suite"], r["task_id"], r["practice_attempts"], r["practice_successes"], r["ended_by"])
            for r in summary] == [("libero_object", "4", "3", "1", "Q: quit")]
    practice_rows = read_rows(next(practice_root.glob("*/libero_object/attempts.csv")))
    assert [r["ended_by"] for r in practice_rows] == ["time limit 1.5 s", "goal held 0.5 s", "Q: quit"]
    assert not list(practice_root.rglob("*.hdf5"))
    # Practice records nothing by itself; S (pressed in attempt 1) still records, into the practice folder.
    assert [p.name.split("_")[3:5] for p in practice_root.rglob("*.mp4")] == [["a001", "FAILED"]]

    # build_dataset's human source; an agent demo (if there is one locally) through the same builder for comparison.
    agent_demo = next(iter(sorted(AGENT_DATA.glob("task04_*/demo_000.hdf5"))), None)
    sources = ("human",)
    if agent_demo is not None:
        target = avh / "agent" / "libero_object" / agent_demo.parent.name / agent_demo.name
        target.parent.mkdir(parents=True)
        shutil.copy2(agent_demo, target)
        sources = ("human", "agent")
    built = build_dataset.build(avh, sources=sources, suites=("libero_object",), tasks=[4], log=lambda *_: None)
    by_source = {row["source"]: row for row in built}
    assert by_source["human"]["demos"] == 2 and by_source["human"]["skipped"] == 0
    human_file = Path(by_source["human"]["file"])
    layout = h5_layout(human_file)
    assert layout["actions"] == ((26,), "float64") and layout["abs_actions"] == ((26,), "float64")
    assert layout["obs/agentview_rgb"][0] == (128, 128, 3)
    if agent_demo is not None:
        agent_layout = h5_layout(Path(by_source["agent"]["file"]))
        assert layout == agent_layout  # the same keys, shapes and dtypes as the agent's dataset
