"""Batch evaluation of the trained policies without a window: formal success rates.

    .venv-dp\\Scripts\\python.exe experiments\\agent_vs_human\\dp_eval\\eval_policies.py
    .venv-dp\\Scripts\\python.exe experiments\\agent_vs_human\\dp_eval\\eval_policies.py --policies 4,human_butter --layouts 3
    .venv-dp\\Scripts\\python.exe experiments\\agent_vs_human\\dp_eval\\eval_policies.py --summary
    (Rivanna, no window or Chinese font there)  ... eval_policies.py --video none --states all --out <folder>/<policy>
    (Rivanna, afterwards)  ... --summary --out <folder>      ... --pick-states --out <folder>
    (back on this laptop, videos from the downloaded states)  ... eval_policies.py --render-states --out <folder>

Every chosen policy (default: all of ``run_policy.py --list``) runs once on each of the same layouts
0 .. N-1 (default 50): LIBERO's seeded placement with base seed 2030, the preview's layouts, which no
training demo used (collection 2026, practice 2027). Rollout, success and time limit are the preview's
(``preview_core``, ``preview_sim``): the policy sees the last 2 observations, predicts 16 actions, 8 run,
then it predicts again (the simulation waits meanwhile); success = the task's own check true for 10
steps in a row, as in the collection; at most 30 s of robot time. Nothing in the simulator is changed.
The diffusion noise is seeded per layout (torch seed = the layout's placement seed), so a rerun steps
through the same states and every policy gets the same noise on the same layout.

Disturbance, as in the collection (``DisturbanceMonitor``): an attempt counts as disturbing when an object
the task does not name moved more than 3 cm or tipped more than 30 deg at any time, measured from the
settled layout before the policy's first step.

Output folder (default outputs/agent_vs_human/policy_eval/seed2030_50layouts):
    attempts.csv   one row per attempt (with disturbed 0/1 and which objects); --summary also reads the
                   attempts.csv of per-policy subfolders (one per Rivanna job)
    summary.csv    per policy: successes / attempts, success rate with its 95% (Wilson) interval,
                   robot time of the successes (mean without the longest and the shortest one, plain
                   mean with fewer than 3 successes; longest; shortest; mean; median), disturbing attempts
    videos/        failed attempts only (``--video``), drawn afterwards from the recorded states with
                   the preview's picture
    states/        with ``--states``: the recorded simulator states of those attempts (.npz), so the
                   videos can be drawn later on another computer (``--render-states``)
    picked_states/ ``--pick-states``: one attempt per policy for the slides, the success nearest the
                   policy's median success time, or with no success the failure on the lowest layout
    run_info.json  the settings. The same command again continues where it stopped: finished
                   (policy, layout) rows are kept and skipped. Ctrl+C stops after the rows already written.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import preview_core as pc  # noqa: E402  (puts src/, the experiment and dp_training on sys.path)

EVAL_SEED = pc.PREVIEW_SEED  # 2030: layout seeds placement_seed(2030, task, layout)
DEFAULT_LAYOUTS = 50
OUT_ROOT = pc.ROOT / "outputs" / "agent_vs_human" / "policy_eval"
ATTEMPTS_CSV, SUMMARY_CSV, RUN_INFO, VIDEO_DIR = "attempts.csv", "summary.csv", "run_info.json", "videos"
STATE_DIR = "states"
RESULTS = ("success", "timeout", "error")  # error: the policy gave a non-finite action
VIDEO_MODES = ("failures", "none", "all")
STATE_MODES = ("none", "failures", "all")
TORCH_SEED_RULE = "placement seed of the layout"
TAIL_FRAMES = 10  # the final state stays 0.5 s in a video
Z95 = 1.959963984540054
ATTEMPT_FIELDS = ("time", "policy", "source", "task", "suite", "task_id", "layout", "placement_seed", "torch_seed",
                  "result", "robot_s", "steps", "policy_calls", "mean_infer_ms", "clipped_steps", "disturbed",
                  "disturbed_objects", "wall_s", "device", "video")
SUMMARY_FIELDS = ("number", "policy", "source", "task", "attempts", "successes", "success_rate", "ci95_low",
                  "ci95_high", "success_s_trimmed_mean", "trimmed_rule", "success_s_max", "success_s_min",
                  "success_s_mean", "success_s_median", "disturbed", "timeouts", "errors", "mean_infer_ms",
                  "clipped_steps_mean")
PICKED_DIR = "picked_states"  # one attempt per policy for the slides (``pick_attempts``), copied for download
TRIMMED_RULE = "longest and shortest success left out"
PLAIN_RULE = "fewer than 3 successes: plain mean"


def default_out(layouts: int) -> Path:
    return OUT_ROOT / "seed{}_{}layouts".format(EVAL_SEED, int(layouts))


# ---------------------------------------------------------------------- torch-free helpers (tested)
def wilson_interval(successes: int, n: int, z: float = Z95) -> Tuple[float, float]:
    """95% Wilson score interval of a success rate (stays inside 0..1, fine at 0/n and n/n)."""
    if n <= 0:
        return float("nan"), float("nan")
    if not 0 <= successes <= n:
        raise ValueError("successes must be within 0..n")
    p = successes / float(n)
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)  # exact ends (rounding left ~1e-17 there)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


def choose_policies(entries: Sequence[pc.PolicyEntry], text: str) -> List[pc.PolicyEntry]:
    """``all`` or a comma list of numbers (as in ``--list``) and run names -> entries, in list order."""
    text = (text or "all").strip()
    if text.lower() == "all":
        return list(entries)
    chosen: List[pc.PolicyEntry] = []
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        if part.isdigit():
            number = int(part)
            if not 1 <= number <= len(entries):
                raise ValueError("policy {} does not exist; there are {} (see --list)".format(number, len(entries)))
            entry = entries[number - 1]
        else:
            matches = [e for e in entries if e.name == part]
            if not matches:
                raise ValueError("no policy named {!r} (see --list)".format(part))
            entry = matches[0]
        if entry not in chosen:
            chosen.append(entry)
    if not chosen:
        raise ValueError("no policy chosen")
    return sorted(chosen, key=list(entries).index)


def read_rows(path: Path) -> List[Dict[str, str]]:
    if not Path(path).is_file():
        return []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def append_row(path: Path, row: Dict[str, Any]) -> Dict[str, str]:
    """One attempt to ``attempts.csv`` (header on the first row; Excel reads it)."""
    path = Path(path)
    clean = {key: "" if row.get(key) is None else str(row.get(key)) for key in ATTEMPT_FIELDS}
    new = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ATTEMPT_FIELDS))
        if new:
            writer.writeheader()
        writer.writerow(clean)
    return clean


def finished_keys(rows: Iterable[Dict[str, str]]) -> Set[Tuple[str, int]]:
    """(policy, layout) pairs that already have a result: a rerun skips them."""
    return {(r["policy"], int(r["layout"])) for r in rows
            if r.get("result") in RESULTS and str(r.get("layout", "")).isdigit()}


def trimmed_mean(times: Sequence[float]) -> Tuple[Optional[float], str]:
    """Mean success time without the longest and the shortest one; with fewer than 3 successes the plain
    mean (and the rule says so). (None, "") without successes."""
    values = sorted(float(t) for t in times)
    if not values:
        return None, ""
    if len(values) < 3:
        return float(np.mean(values)), PLAIN_RULE
    return float(np.mean(values[1:-1])), TRIMMED_RULE


def latest_rows(rows: Iterable[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    """policy -> its rows, one per layout (the last row of a layout counts), in layout order."""
    latest: Dict[Tuple[str, int], Dict[str, str]] = {}
    for row in rows:
        if row.get("result") in RESULTS and str(row.get("layout", "")).isdigit():
            latest[(row["policy"], int(row["layout"]))] = row
    by_policy: Dict[str, List[Dict[str, str]]] = {}
    for (name, _layout), row in sorted(latest.items()):
        by_policy.setdefault(name, []).append(row)
    return by_policy


def pick_attempts(rows: Iterable[Dict[str, str]]) -> Dict[str, Tuple[int, str]]:
    """One attempt per policy for the slides: the success whose robot time is nearest the policy's median
    success time (a typical success; the lower layout on a tie), or, with no success, the failure on the
    lowest layout. policy -> (layout, result)."""
    picked: Dict[str, Tuple[int, str]] = {}
    for name, rows_p in latest_rows(rows).items():
        wins = [r for r in rows_p if r["result"] == "success" and r.get("robot_s")]
        if wins:
            median = float(np.median([float(r["robot_s"]) for r in wins]))
            best = min(wins, key=lambda r: (abs(float(r["robot_s"]) - median), int(r["layout"])))
        else:
            best = rows_p[0]
        picked[name] = (int(best["layout"]), best["result"])
    return picked


def attempt_csvs(out: Path) -> List[Path]:
    """``attempts.csv`` of a folder and of its per-policy subfolders (the Rivanna jobs write one each)."""
    out = Path(out)
    return [p for p in [out / ATTEMPTS_CSV] + sorted(out.glob("*/" + ATTEMPTS_CSV)) if p.is_file()]


def read_tree_rows(out: Path) -> List[Dict[str, str]]:
    return [row for path in attempt_csvs(out) for row in read_rows(path)]


def summarize(rows: Iterable[Dict[str, str]], entries: Sequence[pc.PolicyEntry]) -> List[Dict[str, Any]]:
    """Per policy (in ``--list`` order): counts, success rate and its 95% interval, success times,
    attempts that moved or tipped a non-goal object."""
    numbers = {e.name: i + 1 for i, e in enumerate(entries)}
    by_policy = latest_rows(rows)
    summary = []
    for name in sorted(by_policy, key=lambda n: (numbers.get(n, 10 ** 6), n)):
        rows_p = by_policy[name]
        n = len(rows_p)
        wins = [r for r in rows_p if r["result"] == "success"]
        low, high = wilson_interval(len(wins), n)
        times = [float(r["robot_s"]) for r in wins if r.get("robot_s")]
        infer = [float(r["mean_infer_ms"]) for r in rows_p if r.get("mean_infer_ms")]
        clipped = [int(r["clipped_steps"]) for r in rows_p if str(r.get("clipped_steps", "")).isdigit()]
        trimmed, rule = trimmed_mean(times)
        summary.append({
            "number": numbers.get(name, ""), "policy": name, "source": rows_p[0].get("source", ""),
            "task": rows_p[0].get("task", ""), "attempts": n, "successes": len(wins),
            "success_rate": "{:.3f}".format(len(wins) / n), "ci95_low": "{:.3f}".format(low),
            "ci95_high": "{:.3f}".format(high),
            "success_s_trimmed_mean": "{:.2f}".format(trimmed) if trimmed is not None else "", "trimmed_rule": rule,
            "success_s_max": "{:.2f}".format(max(times)) if times else "",
            "success_s_min": "{:.2f}".format(min(times)) if times else "",
            "success_s_mean": "{:.2f}".format(float(np.mean(times))) if times else "",
            "success_s_median": "{:.2f}".format(float(np.median(times))) if times else "",
            "disturbed": sum(r.get("disturbed") == "1" for r in rows_p),
            "timeouts": sum(r["result"] == "timeout" for r in rows_p),
            "errors": sum(r["result"] == "error" for r in rows_p),
            "mean_infer_ms": "{:.0f}".format(float(np.mean(infer))) if infer else "",
            "clipped_steps_mean": "{:.1f}".format(float(np.mean(clipped))) if clipped else "",
        })
    return summary


def write_summary(path: Path, summary: Sequence[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        for row in summary:
            writer.writerow({key: row.get(key, "") for key in SUMMARY_FIELDS})


def format_summary(summary: Sequence[Dict[str, Any]]) -> str:
    lines = ["  #  policy                  successes   rate   95% interval    trimmed mean / longest / shortest   "
             "disturbed"]
    for row in summary:
        if row["success_s_trimmed_mean"]:
            times = "{}{} / {} / {} s".format(row["success_s_trimmed_mean"],
                                              "*" if row["trimmed_rule"] == PLAIN_RULE else "",
                                              row["success_s_max"], row["success_s_min"])
        else:
            times = "-"
        lines.append(" {:>2}  {:<22} {:>4} / {:<4} {:>5.0%}   [{:>4.0%}, {:>4.0%}]    {:<35} {} / {}".format(
            row["number"], row["policy"], row["successes"], row["attempts"], float(row["success_rate"]),
            float(row["ci95_low"]), float(row["ci95_high"]), times, row["disturbed"], row["attempts"]))
    if any(row["trimmed_rule"] == PLAIN_RULE for row in summary):
        lines.append("  * " + PLAIN_RULE)
    return "\n".join(lines)


def settings(max_robot_s: float) -> Dict[str, Any]:
    """What must match for rows to be counted together (a rerun in the same folder checks it)."""
    return {"layout_seed": EVAL_SEED, "max_robot_s": float(max_robot_s), "hold_steps": pc.HOLD_STEPS,
            "torch_seed": TORCH_SEED_RULE}


def settings_conflict(path: Path, wanted: Dict[str, Any]) -> Optional[str]:
    """A message if ``run_info.json`` in this folder was written with other settings, else None."""
    path = Path(path)
    if not path.is_file():
        return None
    old = json.loads(path.read_text(encoding="utf-8"))
    for key, value in wanted.items():
        if old.get(key) != value:
            return "{} has {}={!r}, this run {!r}; use another --out".format(path, key, old.get(key), value)
    return None


def write_run_info(path: Path, wanted: Dict[str, Any], layouts: int, policies: Sequence[str], video: str,
                   states: str = "none") -> None:
    path = Path(path)
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    info = dict(old)
    info.update(wanted)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    info["first_started"] = old.get("first_started", now)
    info["last_started"] = now
    info["layouts"] = max(int(old.get("layouts", 0)), int(layouts))
    info["policies"] = sorted(set(old.get("policies", [])) | set(policies))
    info["video"] = video
    info["states"] = states
    info["success"] = "the task's own check true for {} steps in a row".format(pc.HOLD_STEPS)
    info["rollout"] = "last 2 observations, 16 predicted, 8 run (preview_core)"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def eta_text(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return "{}:{:02d}:{:02d}".format(seconds // 3600, seconds // 60 % 60, seconds % 60)


def wanted_for(mode: str, result: str) -> bool:
    """``--video`` / ``--states``: does an attempt with this result get one?"""
    return mode == "all" or (mode == "failures" and result != "success")


def attempt_file_name(policy: str, layout: int, result: str, suffix: str) -> str:
    """``<policy>_layout007_timeout.mp4`` (videos) / ``.npz`` (states): the same stem for both."""
    return "{}_layout{:03d}_{}{}".format(policy, int(layout), result, suffix)


def save_attempt_states(path: Path, rec: pc.AttemptRecord, control_hz: float, max_robot_s: float,
                        disturbed: Sequence[Dict[str, Any]] = ()) -> None:
    """One attempt's states, success-hold counts, model and settings (.npz, no pickled objects)."""
    meta = {"policy": rec.entry.name, "source": rec.entry.source, "task": rec.entry.task_key,
            "suite": rec.entry.suite, "task_id": rec.entry.task_id, "layout": int(rec.layout),
            "placement_seed": int(rec.placement_seed), "result": rec.result, "steps": rec.steps,
            "time": rec.started, "control_hz": float(control_hz), "max_robot_s": float(max_robot_s),
            "hold_steps": pc.HOLD_STEPS, "disturbed_objects": list(disturbed)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, states=np.asarray(rec.states, np.float64), holds=np.asarray(rec.holds, np.int32),
                            model_xml=np.array(rec.model_xml), meta=np.array(json.dumps(meta)))
    partial.replace(path)  # a stopped run never leaves half a file under the real name


def load_attempt_states(path: Path) -> Dict[str, Any]:
    """``save_attempt_states`` back: meta (dict), states (steps + 1, n), holds, model_xml."""
    with np.load(str(path), allow_pickle=False) as data:
        out = {"meta": json.loads(str(data["meta"])), "states": np.array(data["states"]),
               "holds": np.array(data["holds"]), "model_xml": str(data["model_xml"])}
    if len(out["states"]) != len(out["holds"]) or len(out["states"]) != out["meta"]["steps"] + 1:
        raise ValueError("{}: states, holds and steps do not agree".format(path))
    return out


def saved_state_files(out: Path) -> List[Path]:
    """Saved attempts under ``out`` (its ``states/``, its subfolders' ``states/``, ``picked_states/``), one per
    file name."""
    out = Path(out)
    found: Dict[str, Path] = {}
    for pattern in (STATE_DIR + "/*.npz", "*/" + STATE_DIR + "/*.npz", PICKED_DIR + "/*.npz"):
        for path in sorted(out.glob(pattern)):
            found.setdefault(path.name, path)
    return [found[name] for name in sorted(found)]


def copy_picked_states(out: Path) -> List[str]:
    """``pick_attempts`` over all rows under ``out``: copy those attempts' saved states into ``picked_states/``
    (a small folder to download). Returns the file names; raises if a picked attempt has no saved states."""
    import shutil

    out = Path(out)
    available = {p.name: p for p in saved_state_files(out) if p.parent.name != PICKED_DIR}
    names = []
    for policy, (layout, result) in sorted(pick_attempts(read_tree_rows(out)).items()):
        name = attempt_file_name(policy, layout, result, ".npz")
        if name not in available:
            raise FileNotFoundError("{} was picked but has no saved states (run with --states all)".format(name))
        (out / PICKED_DIR).mkdir(exist_ok=True)
        shutil.copy2(str(available[name]), str(out / PICKED_DIR / name))
        names.append(name)
    return names


def fill_video_column(path: Path, videos: Dict[Tuple[str, int, str], str]) -> int:
    """Write video names into the empty ``video`` cells of ``attempts.csv`` rows with that
    (policy, layout, result); returns how many rows changed. Other cells stay as they are."""
    rows = read_rows(path)
    changed = 0
    for row in rows:
        key = (row.get("policy", ""), int(row["layout"]) if str(row.get("layout", "")).isdigit() else -1,
               row.get("result", ""))
        if key in videos and not row.get("video"):
            row["video"] = videos[key]
            changed += 1
    if changed:
        partial = Path(path).with_name(Path(path).name + ".part")
        with partial.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(ATTEMPT_FIELDS))
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in ATTEMPT_FIELDS})
        partial.replace(path)
    return changed


# ---------------------------------------------------------------------- the runs (simulator + GPU)
class Evaluator:
    """One simulator, one policy on the GPU at a time; layouts in order, one attempt each."""

    def __init__(self, args: argparse.Namespace, chosen: List[pc.PolicyEntry], entries: List[pc.PolicyEntry],
                 out: Path) -> None:
        from preview_sim import PreviewSim

        self.args, self.chosen, self.entries, self.out = args, chosen, entries, Path(out)
        self.sim = PreviewSim()
        self.scene: Any = None
        self.cameras: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        self.painter: Any = None

    # ---------------------------------------------------------------- pieces
    def load_policy(self, entry: pc.PolicyEntry) -> Any:
        from preview_policy import LoadedPolicy

        policy = LoadedPolicy(entry.path, self.args.device)
        for key in ("agentview_rgb", "eye_in_hand_rgb"):
            shape = list(policy.cfg.shape_meta.obs[key].shape)
            if shape != [3, pc.IMAGE_PX, pc.IMAGE_PX]:
                raise ValueError("{} expects {} images {}, the evaluation renders {} px".format(
                    entry.name, key, shape, pc.IMAGE_PX))
        n = policy.n_obs_steps
        policy.predict({"agentview_rgb": np.zeros((n, 3, pc.IMAGE_PX, pc.IMAGE_PX), np.float32),
                        "eye_in_hand_rgb": np.zeros((n, 3, pc.IMAGE_PX, pc.IMAGE_PX), np.float32),
                        "joint_states": np.zeros((n, 7), np.float32),
                        "gripper_states": np.zeros((n, 24), np.float32),
                        "ee_pos": np.zeros((n, 3), np.float32)})  # warm-up: the first GPU call takes seconds
        print("policy {}: step {}, {} obs / {} actions per call, on {}".format(
            entry.name, policy.info["global_step"], n, policy.n_action_steps, policy.device_name()), flush=True)
        return policy

    def close_scene(self) -> None:
        if self.scene is not None:
            self.scene.close()
        self.scene = None

    def fresh_scene(self) -> None:
        """A new renderer for the policy's images after every reset: robosuite's reset frees its GL context,
        and renderers made before that render black (MuJoCo 3.2.3, Windows; see ``preview_sim.ViewSlot``)."""
        from build_dataset import IMAGE_SIZE
        from wrist_teleop.libero_dataset_build import SceneRenderer

        self.close_scene()
        self.scene = SceneRenderer(self.sim.model_xml, IMAGE_SIZE)

    def observe(self) -> Dict[str, np.ndarray]:
        """The policy's observation now, rendered as build_dataset made the training images."""
        from preview_sim import CAMERAS

        self.scene.set_state(self.sim.state())
        agent, wrist = (self.scene.render(name) for name in CAMERAS)
        if not agent.any() or not wrist.any():
            raise RuntimeError("the policy's camera images came out all black; stopping instead of evaluating "
                               "the policy blind")
        return pc.obs_frame(agent, wrist, self.scene.robot_obs(self.sim.attrs))

    def camera(self, entry: pc.PolicyEntry) -> Dict[str, Any]:
        from preview_sim import operator_camera

        key = (entry.source, entry.suite, entry.task_id)
        if key not in self.cameras:
            self.cameras[key] = operator_camera(*key)
        return self.cameras[key]

    # ---------------------------------------------------------------- one attempt
    def disturbance_watch(self) -> Tuple[Any, List[str]]:
        """The collection's check of the objects the task does not name (moved > 3 cm or tipped > 30 deg at any
        time since the reference), with the settled layout as the reference."""
        from wrist_teleop.libero_collect_teleop import object_poses
        from wrist_teleop.libero_collection import (DISTURB_MOVE_M, DISTURB_TILT_DEG, DisturbanceMonitor,
                                                    goal_object_names)

        env = self.sim.env
        others = sorted(set(env.objects_dict) - goal_object_names(self.sim.monitor.goal_states, env.objects_dict))
        watch = DisturbanceMonitor(others, DISTURB_MOVE_M, DISTURB_TILT_DEG)
        watch.set_reference(object_poses(env, others))
        return watch, others

    def attempt(self, entry: pc.PolicyEntry, policy: Any, layout: int) -> Tuple[pc.AttemptRecord, List[Dict[str, Any]]]:
        """One rollout; also the non-goal objects it moved or tipped (``DisturbanceMonitor.flagged``)."""
        from wrist_teleop.libero_collect_teleop import object_poses

        sim = self.sim
        sim.open_task(entry.suite, entry.task_id)
        info = sim.load_layout(layout)
        watch, others = self.disturbance_watch()
        self.fresh_scene()
        seed = int(info["placement_seed"])
        policy.torch.manual_seed(seed)  # same noise for every policy on this layout; reruns repeat exactly
        rec = pc.AttemptRecord(entry=entry, layout=layout, placement_seed=seed, try_no=1,
                               model_xml=sim.model_xml, started=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        rec.states.append(sim.state())
        rec.holds.append(sim.hold_count)
        history = pc.ObsHistory(policy.n_obs_steps)
        history.push(self.observe())
        max_steps = int(round(self.args.max_robot_s * sim.control_hz))
        queue: List[np.ndarray] = []
        while True:
            if not queue:
                started = time.perf_counter()
                chunk, _plan = policy.predict(history.stacked())
                rec.infer_ms.append(1000.0 * (time.perf_counter() - started))
                queue = [row for row in chunk]
            site_pos, site_rot = sim.site_pose()
            try:
                action, clipped = pc.env_action(queue.pop(0), site_pos, site_rot, sim.low, sim.high)
            except ValueError:  # non-finite action
                rec.result = "error"
                break
            confirmed = sim.step(action)
            watch.update(object_poses(sim.env, others))
            rec.clipped_steps += int(clipped)
            rec.states.append(sim.state())
            rec.holds.append(sim.hold_count)
            if confirmed:
                rec.result = "success"
                break
            if rec.steps >= max_steps:
                rec.result = "timeout"
                break
            history.push(self.observe())
        return rec, watch.flagged()

    # ---------------------------------------------------------------- video of one attempt
    def write_video(self, rec: pc.AttemptRecord, number: int, max_robot_s: Optional[float] = None) -> str:
        """The preview's picture (main view, the policy's two images, big Chinese text), one frame per state."""
        from preview_sim import Views
        from preview_window import GREEN, RED, WHITE, Painter, Panel, VideoFile
        from run_policy_preview import SOURCE_NOTES_ZH

        limit = float(self.args.max_robot_s if max_robot_s is None else max_robot_s)
        if self.painter is None:
            self.painter = Painter()
        self.close_scene()  # free it first: a renderer made after the free keeps its main view
        views = Views(rec.model_xml, self.camera(rec.entry))
        name = attempt_file_name(rec.entry.name, rec.layout, rec.result, ".mp4")
        video = VideoFile(self.out / VIDEO_DIR, name[:-4])
        dt = 1.0 / self.sim.control_hz
        final = {"success": ("成功！用时 {:.1f} s".format(rec.steps * dt), GREEN, GREEN),
                 "timeout": ("失败：{:g} s 内没完成".format(limit), RED, RED),
                 "error": ("出错：策略给出无效动作", RED, RED)}[rec.result]
        try:
            for index, state in enumerate(rec.states):
                last = index == len(rec.states) - 1
                main, agent, wrist, _ = views.render(state)
                status, color, border = final if last else ("运行中", WHITE, None)
                panel = Panel(
                    title="策略 {}/{}：{}（{}）".format(number, len(self.entries), rec.entry.label,
                                                   SOURCE_NOTES_ZH.get(rec.entry.source, rec.entry.source)),
                    subtitle="批量评测 · 布局 {}（种子 {}）".format(rec.layout, rec.placement_seed),
                    clock="机器人时间 {:.1f} / {:g} s".format(index * dt, limit),
                    status=status, status_color=color, border=border,
                    info=("成功保持：{}/{} 步".format(rec.holds[index], pc.HOLD_STEPS),),
                    policies=len(self.entries), hint="不开窗口的批量评测，画面是事后用记录的状态画的")
                video.add(self.painter.compose(main, agent, wrist, panel), TAIL_FRAMES if last else 1)
            video.finish(name)
        except BaseException:
            video.abort()
            raise
        finally:
            views.close()
        return name

    # ---------------------------------------------------------------- the whole run
    def run(self) -> int:
        from wrist_teleop.libero_collection import describe_disturbance

        csv_path, summary_path = self.out / ATTEMPTS_CSV, self.out / SUMMARY_CSV
        done = finished_keys(read_rows(csv_path))
        plan = [(e, [i for i in range(self.args.layouts) if (e.name, i) not in done]) for e in self.chosen]
        total = sum(len(todo) for _e, todo in plan)
        print("{} attempts to run ({} policies x {} layouts, {} already in {})".format(
            total, len(self.chosen), self.args.layouts, len(self.chosen) * self.args.layouts - total, csv_path),
            flush=True)
        count, started_all = 0, time.perf_counter()
        for entry, todo in plan:
            if not todo:
                continue
            number = self.entries.index(entry) + 1
            policy = self.load_policy(entry)
            try:
                for layout in todo:
                    t0 = time.perf_counter()
                    rec, disturbed = self.attempt(entry, policy, layout)
                    wall = time.perf_counter() - t0
                    if wanted_for(self.args.states, rec.result):
                        save_attempt_states(self.out / STATE_DIR / attempt_file_name(entry.name, layout, rec.result,
                                                                                     ".npz"),
                                            rec, self.sim.control_hz, self.args.max_robot_s, disturbed)
                    if wanted_for(self.args.video, rec.result):
                        rec.video = self.write_video(rec, number)
                    row = append_row(csv_path, {
                        "time": rec.started, "policy": entry.name, "source": entry.source, "task": entry.task_key,
                        "suite": entry.suite, "task_id": entry.task_id, "layout": layout,
                        "placement_seed": rec.placement_seed, "torch_seed": rec.placement_seed, "result": rec.result,
                        "robot_s": "{:.2f}".format(pc.robot_seconds(rec.steps, self.sim.control_hz)),
                        "steps": rec.steps, "policy_calls": len(rec.infer_ms),
                        "mean_infer_ms": "{:.0f}".format(float(np.mean(rec.infer_ms))) if rec.infer_ms else "",
                        "clipped_steps": rec.clipped_steps, "disturbed": int(bool(disturbed)),
                        "disturbed_objects": "; ".join(describe_disturbance(d) for d in disturbed),
                        "wall_s": "{:.1f}".format(wall),
                        "device": policy.device_name(), "video": rec.video})
                    count += 1
                    elapsed = time.perf_counter() - started_all
                    print("[{}/{}] {} layout {}: {} {} s robot time, {} calls ({} ms mean), {} clipped, {}"
                          "{:.1f} s wall{} | left about {}".format(
                              count, total, entry.name, layout, rec.result, row["robot_s"], row["policy_calls"],
                              row["mean_infer_ms"], row["clipped_steps"],
                              "moved: {}, ".format(row["disturbed_objects"]) if disturbed else "", wall,
                              " + video {:.1f} s".format(time.perf_counter() - t0 - wall) if rec.video else "",
                              eta_text(elapsed / count * (total - count))), flush=True)
            finally:
                del policy
                self.free_gpu()
                write_summary(summary_path, summarize(read_rows(csv_path), self.entries))
        summary = summarize(read_rows(csv_path), self.entries)
        write_summary(summary_path, summary)
        print("\n" + format_summary([s for s in summary if s["policy"] in {e.name for e in self.chosen}]))
        print("rows: {}\nsummary: {}".format(csv_path, summary_path), flush=True)
        return 0

    # ---------------------------------------------------------------- videos from saved states (e.g. Rivanna's)
    def render_saved(self) -> int:
        """Draw the video of every saved attempt (``states/``, the per-policy folders' ``states/`` and
        ``picked_states/``) that has none yet in ``videos/``, and write the names into the ``attempts.csv``
        files. The simulator is not run: the pictures come from the saved states."""
        files = saved_state_files(self.out)
        if not files:
            print("no saved states in {}".format(self.out), file=sys.stderr)
            return 1
        by_name = {e.name: e for e in self.entries}
        named: Dict[Tuple[str, int, str], str] = {}
        drawn = 0
        for index, path in enumerate(files, 1):
            saved = load_attempt_states(path)
            meta = saved["meta"]
            entry = by_name.get(meta["policy"])
            if entry is None:
                raise ValueError("{}: policy {} is not in {}".format(path.name, meta["policy"], self.args.policy_root))
            if abs(float(meta["control_hz"]) - self.sim.control_hz) > 1e-9:
                raise ValueError("{}: saved at {} Hz, this config runs {} Hz".format(
                    path.name, meta["control_hz"], self.sim.control_hz))
            key = (entry.name, int(meta["layout"]), meta["result"])
            name = attempt_file_name(*key, suffix=".mp4")
            if not (self.out / VIDEO_DIR / name).is_file():
                from model_paths import localize_model_xml

                rec = pc.AttemptRecord(entry=entry, layout=int(meta["layout"]),
                                       placement_seed=int(meta["placement_seed"]), try_no=1,
                                       model_xml=localize_model_xml(saved["model_xml"]),  # Rivanna's paths -> here
                                       started=meta["time"],
                                       states=list(saved["states"]), holds=[int(h) for h in saved["holds"]],
                                       result=meta["result"])
                t0 = time.perf_counter()
                written = self.write_video(rec, self.entries.index(entry) + 1, float(meta["max_robot_s"]))
                drawn += 1
                print("[{}/{}] {} ({:.1f} s)".format(index, len(files), written, time.perf_counter() - t0),
                      flush=True)
            named[key] = name
        changed = sum(fill_video_column(path, named) for path in attempt_csvs(self.out))
        print("{} videos drawn, {} already there; {} rows of attempts.csv now name their video".format(
            drawn, len(files) - drawn, changed), flush=True)
        return 0

    @staticmethod
    def free_gpu() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def close(self) -> None:
        try:
            self.close_scene()
        finally:
            self.sim.close()


# ---------------------------------------------------------------------- command line
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policies", default="all",
                        help="all (default), or numbers / names from --list, comma-separated (e.g. 4,human_butter)")
    parser.add_argument("--layouts", type=int, default=DEFAULT_LAYOUTS, help="layouts 0..N-1 (default 50)")
    parser.add_argument("--max-robot-s", type=float, default=pc.MAX_ROBOT_S, help="robot time limit (default 30)")
    parser.add_argument("--video", choices=VIDEO_MODES, default="failures",
                        help="which attempts get a video (default: failures)")
    parser.add_argument("--states", choices=STATE_MODES, default="none",
                        help="which attempts keep their simulator states in states/ for later videos (default: none)")
    parser.add_argument("--render-states", action="store_true",
                        help="only draw the videos of the states saved in --out (runs no policy)")
    parser.add_argument("--pick-states", action="store_true",
                        help="only copy one saved attempt per policy (a typical success, else a failure) into "
                             "--out/picked_states for the slides")
    parser.add_argument("--out", type=Path, default=None,
                        help="output folder (default outputs/agent_vs_human/policy_eval/seed2030_<N>layouts)")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--policy-root", type=Path, default=pc.POLICY_ROOT)
    parser.add_argument("--summary", action="store_true", help="only rebuild summary.csv from attempts.csv")
    parser.add_argument("--list", action="store_true", help="the policies and their numbers")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a console without Chinese must not stop the program
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    if not 1 <= args.layouts <= 1000 or not 1.0 <= args.max_robot_s <= 600.0:
        print("--layouts must be within 1-1000 and --max-robot-s within 1-600", file=sys.stderr)
        return 2
    entries = pc.find_policies(args.policy_root)
    if not entries:
        print("no exported policy in {}".format(args.policy_root), file=sys.stderr)
        return 2
    if args.list:
        for number, entry in enumerate(entries, 1):
            print("{}  {:<24} {}  {} task {}".format(number, entry.name, entry.label, entry.suite, entry.task_id))
        return 0
    out = Path(args.out) if args.out is not None else default_out(args.layouts)
    if args.summary:  # the folder's attempts.csv and those of its per-policy subfolders
        summary = summarize(read_tree_rows(out), entries)
        if not summary:
            print("no rows in {}".format(out), file=sys.stderr)
            return 1
        write_summary(out / SUMMARY_CSV, summary)
        print(format_summary(summary))
        print("summary: {}".format(out / SUMMARY_CSV))
        return 0
    if args.pick_states:
        try:
            names = copy_picked_states(out)
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 1
        print("\n".join(names) + "\n{} attempts copied to {}".format(len(names), out / PICKED_DIR))
        return 0
    if args.render_states:
        from wrist_teleop.libero_spatial_teleop import configure_local_libero_paths

        configure_local_libero_paths()
        evaluator = Evaluator(args, [], entries, out)
        try:
            return evaluator.render_saved()
        finally:
            evaluator.close()
    try:
        chosen = choose_policies(entries, args.policies)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    wanted = settings(args.max_robot_s)
    conflict = settings_conflict(out / RUN_INFO, wanted)
    if conflict:
        print(conflict, file=sys.stderr)
        return 2
    write_run_info(out / RUN_INFO, wanted, args.layouts, [e.name for e in chosen], args.video, args.states)

    from wrist_teleop.libero_spatial_teleop import configure_local_libero_paths

    configure_local_libero_paths()  # before anything imports libero (else it asks for paths)
    evaluator = Evaluator(args, chosen, entries, out)
    try:
        return evaluator.run()
    except KeyboardInterrupt:
        print("Ctrl+C: stopped; finished rows are in {} (the same command continues)".format(out / ATTEMPTS_CSV),
              flush=True)
        return 130
    finally:
        evaluator.close()


if __name__ == "__main__":
    sys.exit(main())
