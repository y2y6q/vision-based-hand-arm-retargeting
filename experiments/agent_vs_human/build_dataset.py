"""Raw demos of every source -> one training dataset per source, suite and task, in one format.

Input (what the collection entries write; only successes have a demo):
    data/agent_vs_human/human/<suite>/taskNN_<task>/demo_NNN.hdf5      (run_human_collect.py)
    data/agent_vs_human/agent/<suite>/taskNN_<task>/demo_NNN.hdf5      (run_agent_collect.py, direction 1A)
    data/agent_vs_human/agent_1b/<suite>/taskNN_<task>/demo_NNN.hdf5   (run_agent_1b_collect.py, direction 1B)
    data/agent_vs_human/agent_2/<suite>/taskNN_<task>/demo_NNN.hdf5    (run_agent_2_collect.py, direction 2)
Output:
    data/agent_vs_human/datasets/<source>/<suite>/taskNN_<task>.hdf5
    data/agent_vs_human/datasets/summary.csv   (one row per dataset file)

Each demo goes through the same steps, whoever made it:

1. Only successes: a demo whose last step is not a success is skipped (the
   entries never save failures; this is the check). Failed and quit attempts
   stay in the attempts.csv tables for the success rates.
2. Trim: the steps before the first command (SpaceMouse move, planner key or
   the agent's first command) are dropped, as in the project's builder.
3. Pause frames dropped: a step where the arm command is ~zero (the desired
   pose is where the arm already is: under ``PAUSE_POS_M`` and
   ``PAUSE_ROT_RAD``) and the hand targets did not change from the step before
   (under ``PAUSE_HAND``). That is the operator looking or thinking, the arm
   holding at a planner arrival, the end-of-attempt success hold (the agent's
   thinking time is never recorded: the simulator waits). As OpenVLA's
   no-op filtering of LIBERO data; the first and last step always stay.
4. Images rendered from the saved states (agentview + eye-in-hand, 128 px,
   LIBERO's upside-down convention - the same as the environment gives the
   policy at test time), low-dim robot obs, and two action forms:
   ``actions`` = the 26-D action the simulator got (OSC_POSE delta to the
   desired pose + 20 Shadow targets) and ``abs_actions`` = the same step as
   the absolute desired pose (position + axis-angle, world frame) + the same
   20 hand targets (``delta_from_abs`` turns it back at test time).

The layout is LIBERO's (``data/demo_i/{actions, states, obs/...}``) plus
``abs_actions``, ``arm_owner`` (codes in ``data.attrs["arm_owner_codes"]``:
spacemouse / planner / agent) and per-demo bookkeeping attrs. Rebuilt only
when its source demos change (``--force`` always).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Optional, Sequence

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wrist_teleop.libero_collection import ARM_OWNERS, read_demo_file  # noqa: E402

# direction 1A (18 finger motors), direction 1B (7 finger knobs), direction 2 (arm speeds + 20 hand motors)
AGENT_SOURCES = ("agent", "agent_1b", "agent_2")
SOURCES = ("human",) + AGENT_SOURCES
SUITES = ("libero_object", "libero_spatial")
DATA_ROOT = ROOT / "data" / "agent_vs_human"
OUT_DIR = "datasets"
IMAGE_SIZE = 128  # LIBERO's own dataset size
# A pause step: arm command under both limits AND every hand target within PAUSE_HAND of the step before.
PAUSE_POS_M = 0.001  # 1 mm: the OSC hold error in free space is ~0.1 mm
PAUSE_ROT_RAD = 0.01  # 0.6 deg
PAUSE_HAND = 0.01  # normalized targets (range -1..1): a still camera hand stays well inside
ARM_OWNER_CODES = tuple(ARM_OWNERS) + ("agent",)  # 0 spacemouse, 1 planner (human entry), 2 agent
CAMERAS = (("agentview", "agentview_rgb"), ("robot0_eye_in_hand", "eye_in_hand_rgb"))
TAG = "agent_vs_human_dataset_v1"
SUMMARY_FIELDS = ("source", "suite", "task_id", "task", "demos", "skipped", "steps_trimmed", "steps_kept",
                  "pause_dropped", "mean_duration_s", "file")
_DEMO_GLOB = "demo_[0-9][0-9][0-9]*.hdf5"


# ------------------------------------------------------------------ rotations (numpy, robosuite's conventions)
def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def axisangle_to_matrix(rotvec: Sequence[float]) -> np.ndarray:
    v = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = _skew(v / angle)
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def matrix_to_axisangle(matrix: np.ndarray) -> np.ndarray:
    """Axis-angle with the angle in [0, pi] (via the unit quaternion, w >= 0)."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    sin_half = float(np.linalg.norm(q[1:]))
    if sin_half < 1e-12:
        return np.zeros(3)
    return q[1:] / sin_half * 2.0 * np.arctan2(sin_half, q[0])


def abs_from_delta(action: Sequence[float], site_pos: Sequence[float], site_rot: np.ndarray) -> np.ndarray:
    """26-D executed action -> desired pose (position, axis-angle) + the same hand targets.

    The entries' arm action is ``(goal_pos - site_pos, axisangle(goal_R @ site_R.T))`` at the OSC
    controller's end-effector site (``LiberoSpatialComposer.arm_action``).
    """
    a = np.asarray(action, dtype=np.float64)
    goal_rot = axisangle_to_matrix(a[3:6]) @ np.asarray(site_rot, dtype=np.float64)
    return np.concatenate((np.asarray(site_pos, dtype=np.float64) + a[:3], matrix_to_axisangle(goal_rot), a[6:]))


def delta_from_abs(abs_action: Sequence[float], site_pos: Sequence[float], site_rot: np.ndarray) -> np.ndarray:
    """The inverse, for running a policy that predicts ``abs_actions`` (clip to the action limits after)."""
    b = np.asarray(abs_action, dtype=np.float64)
    rotation = axisangle_to_matrix(b[3:6]) @ np.asarray(site_rot, dtype=np.float64).T
    return np.concatenate((b[:3] - np.asarray(site_pos, dtype=np.float64), matrix_to_axisangle(rotation), b[6:]))


# ------------------------------------------------------------------ which steps stay
def pause_mask(actions: np.ndarray, *, pos_m: float = PAUSE_POS_M, rot_rad: float = PAUSE_ROT_RAD,
               hand: float = PAUSE_HAND) -> np.ndarray:
    """True where a step is a pause: arm command ~zero and hand targets unchanged from the step before."""
    a = np.asarray(actions, dtype=np.float64)
    still_arm = (np.linalg.norm(a[:, :3], axis=1) < pos_m) & (np.linalg.norm(a[:, 3:6], axis=1) < rot_rad)
    hand_change = np.zeros(len(a))
    if len(a) > 1:
        hand_change[1:] = np.abs(np.diff(a[:, 6:], axis=0)).max(axis=1)
    return still_arm & (hand_change < hand)


def kept_steps(actions: np.ndarray, first: int, **limits: float) -> np.ndarray:
    """Raw step indices that go into the dataset: from ``first`` on, without pauses; first and last always."""
    a = np.asarray(actions)
    first = min(max(int(first), 0), len(a) - 1)
    keep = ~pause_mask(a, **limits)
    keep[:first] = False
    keep[first] = keep[-1] = True
    return np.flatnonzero(keep)


def is_success(arrays: dict[str, np.ndarray]) -> bool:
    success = arrays.get("success")
    return True if success is None else bool(np.asarray(success).reshape(-1)[-1])


# ------------------------------------------------------------------ rendering
class Renderer:
    """The project's offline renderer (saved model, robosuite's visible groups) + the OSC site pose."""

    def __init__(self, image_size: int) -> None:
        from wrist_teleop.libero_dataset_build import _RendererCache

        self.cache = _RendererCache(image_size)

    def demo_obs(self, arrays: dict[str, np.ndarray], attrs: dict[str, Any], xml: str,
                 steps: np.ndarray) -> dict[str, np.ndarray]:
        scene = self.cache.get(xml)
        mujoco = scene._mujoco
        states = np.asarray(arrays["states"], dtype=np.float64)
        scene.check_state_size(states.shape[1])
        site = int(mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_SITE, attrs["eef_site"]))
        out: dict[str, list[np.ndarray]] = {}
        for index in steps:
            scene.set_state(states[index])
            for camera, key in CAMERAS:
                out.setdefault(key, []).append(scene.render(camera)[::-1].copy())  # LIBERO "opengl" rows
            for key, value in scene.robot_obs(attrs).items():
                out.setdefault(key, []).append(value)
            out.setdefault("site_pos", []).append(np.array(scene.data.site_xpos[site], dtype=np.float64))
            out.setdefault("site_rot", []).append(np.array(scene.data.site_xmat[site], dtype=np.float64).reshape(3, 3))
        return {key: np.stack(values) for key, values in out.items()}

    def close(self) -> None:
        self.cache.close()


# ------------------------------------------------------------------ one task file
def task_demos(suite_root: Path) -> dict[int, list[Path]]:
    found: dict[int, list[Path]] = {}
    for folder in sorted(Path(suite_root).glob("task[0-9][0-9]_*")):
        if folder.is_dir():
            found[int(folder.name[4:6])] = sorted(folder.glob(_DEMO_GLOB))
    return {task: paths for task, paths in found.items() if paths}


def stamp(path: Path, suite_root: Path) -> list[Any]:
    stat = Path(path).stat()
    return [Path(path).relative_to(suite_root).as_posix(), int(stat.st_size), int(stat.st_mtime_ns)]


def is_current(target: Path, stamps: list, image_size: int) -> bool:
    if not target.is_file():
        return False
    try:
        import h5py

        with h5py.File(target, "r") as handle:
            attrs = handle["data"].attrs
            return json.loads(attrs["source_demos"]) == stamps and int(attrs["image_size"]) == int(image_size)
    except Exception:
        return False


def write_task_dataset(target: Path, source: str, suite_root: Path, paths: Sequence[Path], renderer: Renderer, *,
                       include_scripted: bool = False, log: Any = print) -> dict[str, Any]:
    """One task of one source -> ``target`` (atomic). Returns the summary row."""
    import h5py

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    row: dict[str, Any] = {"source": source, "demos": 0, "skipped": 0, "steps_trimmed": 0, "steps_kept": 0,
                           "pause_dropped": 0, "file": str(target)}
    durations: list[float] = []
    first_attrs: Optional[dict[str, Any]] = None
    used: list[list[Any]] = []
    try:
        with h5py.File(temporary, "w") as handle:
            data = handle.create_group("data")
            for path in paths:
                arrays, attrs, xml = read_demo_file(path)
                relative = Path(path).relative_to(suite_root).as_posix()
                why = ""
                if not is_success(arrays):
                    why = "does not end in a success"
                elif source in AGENT_SOURCES and str(attrs.get("operator", "")) == "scripted" and not include_scripted:
                    why = "made by the scripted stand-in, not the model"
                if why:
                    log("  skip {}: {}".format(relative, why))
                    row["skipped"] += 1
                    continue
                actions = np.asarray(arrays["actions"], dtype=np.float64)
                first = int(attrs.get("first_input_step") or 0)
                steps = kept_steps(actions, first)
                obs = renderer.demo_obs(arrays, attrs, xml, steps)
                site_pos, site_rot = obs.pop("site_pos"), obs.pop("site_rot")
                kept = actions[steps]
                group = data.create_group("demo_{}".format(row["demos"]))
                group.create_dataset("actions", data=kept)
                group.create_dataset("abs_actions", data=np.stack([abs_from_delta(a, p, r) for a, p, r in zip(
                    kept, site_pos, site_rot)]))
                group.create_dataset("states", data=np.asarray(arrays["states"], dtype=np.float64)[steps])
                ends = np.zeros(len(steps), dtype=np.uint8)
                ends[-1] = 1
                group.create_dataset("rewards", data=ends)
                group.create_dataset("dones", data=ends)
                group.create_dataset("robot_states", data=np.concatenate(
                    (obs["gripper_states"], obs["ee_pos"], obs["ee_quat"]), axis=1))
                owners = arrays.get("control/arm_owner")
                group.create_dataset("arm_owner", data=(np.zeros(len(actions)) if owners is None else np.asarray(
                    owners))[steps].astype(np.uint8))
                group.create_dataset("raw_step", data=steps.astype(np.int32))  # index in the raw demo
                obs_group = group.create_group("obs")
                for _camera, key in CAMERAS:
                    images = obs.pop(key)
                    obs_group.create_dataset(key, data=images, chunks=(1,) + images.shape[1:], compression="gzip",
                                             compression_opts=4)
                obs.pop("ee_quat")
                for key, value in obs.items():
                    obs_group.create_dataset(key, data=value)
                trimmed = len(actions) - min(max(first, 0), len(actions) - 1)
                duration = float(attrs.get("duration_s") or 0.0)
                group.attrs.update({
                    "num_samples": len(steps), "model_file": xml, "init_state": arrays["states"][steps[0]],
                    "source_demo": relative, "trimmed_leading_steps": first, "pause_steps_dropped": trimmed - len(steps),
                    "duration_s": duration, "hand_mount": str(attrs.get("hand_mount", "")),
                    "operator": str(attrs.get("operator", "")),
                    "disturbed_objects": json.dumps(attrs.get("disturbed_objects") or []),
                })
                row["demos"] += 1
                row["steps_trimmed"] += trimmed
                row["steps_kept"] += len(steps)
                durations.append(duration)
                used.append(stamp(path, suite_root))
                first_attrs = first_attrs or attrs
            if first_attrs is None:
                raise ValueError("no usable demo")
            env_kwargs = dict(first_attrs.get("env_kwargs") or {})
            env_kwargs.update({"camera_names": [camera for camera, _key in CAMERAS],
                               "camera_heights": renderer.cache.image_size, "camera_widths": renderer.cache.image_size})
            problem = dict(first_attrs.get("problem_info") or {})
            bddl = str(env_kwargs.get("bddl_file_name", first_attrs.get("bddl_file", "")))
            data.attrs.update({
                "env_name": str(problem.get("problem_name", "")), "problem_info": json.dumps(problem),
                "bddl_file_name": bddl,
                "env_args": json.dumps({"type": 1, "env_name": problem.get("problem_name", ""),
                                        "problem_name": problem.get("problem_name", ""), "bddl_file": bddl,
                                        "env_kwargs": env_kwargs}),
                "macros_image_convention": "opengl", "num_demos": row["demos"], "total": row["steps_kept"],
                "tag": TAG, "source": source, "arm_owner_codes": json.dumps(list(ARM_OWNER_CODES)),
                "hand_mount": str(first_attrs.get("hand_mount", "")),
                "action_layout": json.dumps(first_attrs.get("action_layout")),
                "abs_action_layout": json.dumps({"arm": [0, 6], "hand": [6, 26], "arm_meaning": (
                    "desired pose of the OSC end-effector site: position m (world), axis-angle rad (world)"),
                    "hand_meaning": "as actions[6:26]"}),
                "pause_rule": json.dumps({"pos_m": PAUSE_POS_M, "rot_rad": PAUSE_ROT_RAD, "hand": PAUSE_HAND}),
                "language": str(first_attrs.get("language", "")), "success_rule": json.dumps(
                    first_attrs.get("success_rule")),
                "source_demos": json.dumps(used), "image_size": renderer.cache.image_size,
                "control_freq_hz": float(first_attrs.get("control_freq_hz", 20.0)),
            })
        os.replace(temporary, target)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    row["pause_dropped"] = row["steps_trimmed"] - row["steps_kept"]
    row["mean_duration_s"] = round(float(np.mean(durations)), 2) if durations else ""
    row["task"] = str(first_attrs.get("task_name", ""))
    return row


def build(data_root: Path = DATA_ROOT, *, sources: Iterable[str] = SOURCES, suites: Iterable[str] = SUITES,
          tasks: Optional[Iterable[int]] = None, image_size: int = IMAGE_SIZE, force: bool = False,
          include_scripted: bool = False, log: Any = print) -> list[dict[str, Any]]:
    """Every (source, suite, task) with demos -> its dataset; returns the summary rows (also summary.csv)."""
    data_root = Path(data_root)
    out_root = data_root / OUT_DIR
    wanted = None if tasks is None else {int(task) for task in tasks}
    rows: list[dict[str, Any]] = []
    renderer = Renderer(image_size)
    try:
        for source in sources:
            for suite in suites:
                suite_root = data_root / source / suite
                for task, paths in sorted(task_demos(suite_root).items()):
                    if wanted is not None and task not in wanted:
                        continue
                    target = out_root / source / suite / "{}.hdf5".format(paths[0].parent.name)
                    stamps = [stamp(path, suite_root) for path in paths]
                    if not force and is_current(target, stamps, image_size):
                        log("{} {} task {}: up to date ({})".format(source, suite, task, target.name))
                        rows.append(summary_row_from_file(target, source, suite, task))
                        continue
                    log("{} {} task {}: {} demos -> {}".format(source, suite, task, len(paths), target))
                    try:
                        row = write_task_dataset(target, source, suite_root, paths, renderer,
                                                 include_scripted=include_scripted, log=log)
                    except ValueError as exc:
                        log("  no dataset: {}".format(exc))
                        continue
                    row.update(suite=suite, task_id=task)
                    rows.append(row)
    finally:
        renderer.close()
    if rows:
        write_summary(out_root / "summary.csv", rows)
    return rows


def summary_row_from_file(target: Path, source: str, suite: str, task: int) -> dict[str, Any]:
    import h5py

    with h5py.File(target, "r") as handle:
        data = handle["data"]
        demos = [data[name] for name in data]
        trimmed = sum(int(d.attrs["num_samples"]) + int(d.attrs["pause_steps_dropped"]) for d in demos)
        kept = int(data.attrs["total"])
        durations = [float(d.attrs["duration_s"]) for d in demos]
        return {"source": source, "suite": suite, "task_id": task, "task": target.stem[7:], "demos": len(demos),
                "skipped": "", "steps_trimmed": trimmed, "steps_kept": kept, "pause_dropped": trimmed - kept,
                "mean_duration_s": round(float(np.mean(durations)), 2) if durations else "", "file": str(target)}


def write_summary(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Merge into summary.csv by (source, suite, task)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[tuple, dict[str, Any]] = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                merged[(row["source"], row["suite"], str(row["task_id"]))] = row
    for row in rows:
        merged[(row["source"], row["suite"], str(row["task_id"]))] = row
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for key in sorted(merged):
            writer.writerow({field: merged[key].get(field, "") for field in SUMMARY_FIELDS})


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=SOURCES + ("both",), default="both",
                        help="both (default, the old name) = every source")
    parser.add_argument("--suite", choices=SUITES, default=None, help="default: both")
    parser.add_argument("--tasks", default=None, help="e.g. 4,5,6 (default: every task with demos)")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--force", action="store_true", help="rebuild even if the source demos did not change")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--include-scripted", action="store_true", help="keep scripted stand-in demos (testing)")
    args = parser.parse_args(argv)
    try:
        tasks = None if args.tasks is None else [int(part) for part in args.tasks.split(",") if part.strip()]
    except ValueError:
        parser.error("--tasks: comma-separated task numbers")
    rows = build(args.data_root, sources=SOURCES if args.source == "both" else (args.source,),
                 suites=SUITES if args.suite is None else (args.suite,), tasks=tasks, image_size=args.image_size,
                 force=args.force, include_scripted=args.include_scripted)
    if not rows:
        print("no demos found under {}".format(Path(args.data_root) / "<{}>".format("|".join(SOURCES)) / "<suite>"))
        return 1
    print("\nsource   suite           task  demos  steps kept / trimmed (pause dropped)  mean time")
    for row in rows:
        print("{:<8} {:<15} {:>4}  {:>5}  {:>6} / {:<6} ({})  {} s".format(
            row["source"], row["suite"], row["task_id"], row["demos"], row["steps_kept"], row["steps_trimmed"],
            row["pause_dropped"], row["mean_duration_s"]))
    print("summary: {}".format(Path(args.data_root) / OUT_DIR / "summary.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
