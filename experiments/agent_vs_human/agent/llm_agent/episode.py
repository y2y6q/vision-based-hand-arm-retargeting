"""The agent collection loop (direction 1A): a LIBERO task, its random layouts, one model conversation per attempt.

Per attempt: a new layout (the human entry's seeded LIBERO placement), the
objects settle, the model gets the task, three views (the human window's main
view, the agent's top and side views) and the scene in numbers, replies with
commands (SpaceMouse numbers held for
a duration, number keys for the planner, finger motors), the commands run
(recorded at 20 Hz, real time on screen), the model gets the new views and
numbers, and so on until the task's own success check holds for 10 steps (a
success: the demo is saved), the model runs out of replies or robot time (a
failure), R (skip: a failure once the arm moved) or Q (quit).

The simulation is paused while the model thinks: those pauses are neither
recorded nor in the video; the CSV keeps them (``llm_wait_s``).

Output, all under ``<data_root>/<suite>/`` (the human wrapper uses the same
layout under its own root):
  attempts.csv            one row per started attempt, with the model's token use
  attempts.jsonl          the same attempts in detail (the offline builder's list)
  taskNN_<name>/demo_NNN.hdf5   every success, same format as the human demos
  videos/                 every started attempt as seen in the window
The run log (metadata, events, every conversation) goes to ``<log_root>``.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from wrist_teleop.config import WristConfig
from wrist_teleop.libero_attempt_video import FINISH_TIMEOUT_S, AttemptVideo
from wrist_teleop.libero_collect_teleop import (
    PLACEMENT,
    CollectionSession,
    collection_view_window,
    flat_state,
    object_poses,
    operator_camera,
    planner_note,
    settle_scene,
    software_versions,
    suite_task_table,
)
from wrist_teleop.libero_collection import (
    AMBER,
    ATTEMPTS_CSV,
    CSV_FIELDS,
    DEMO_FORMAT,
    DISTURB_MOVE_M,
    DISTURB_TILT_DEG,
    GREEN,
    GREY,
    SUCCESS_HOLD_STEPS,
    VIDEO_DIR,
    WHITE,
    AttemptTable,
    DemoStore,
    DisturbanceMonitor,
    TaskSuccessMonitor,
    attempt_video_name,
    describe_disturbance,
    goal_object_names,
    placement_seed,
)
from wrist_teleop.libero_motion_planning import PLANNER_MAX_SPEED_M_S, PREGRASP_CLEARANCE_M
from wrist_teleop.libero_planner_teleop import PLANNER_SUITES, FingertipRays, PlannerActionComposer, PlannerScene
from wrist_teleop.libero_spatial_teleop import (
    LIBERO_ARM_ROTATION_SPEED_SCALE,
    LIBERO_ARM_TRANSLATION_SPEED_SCALE,
    _shadow_tri_view_config,
    _WindowsTimerResolution,
    describe_object_masses,
    follow_robot_base,
    shadow_spec,
)
from wrist_teleop.libero_views import enable_dpi_awareness
from wrist_teleop.loop_timing import FixedRateClock
from wrist_teleop.runtime_controls import RESET_NOTICE, KeyboardCommandRouter, ResetFeedback

from .agent_views import AgentViews
from .claude_cli import LlmTurnFailed, LlmUnavailable, Reply
from .commands import MAX_COMMANDS, Command, parse_reply
from .executor import CommandRunner
from .hand import FingerMotors
from .planner_keys import KeyPlanner
from .prompt import PROMPT_VERSION, first_message, prompt_sha1, system_prompt, turn_message
from .recorder import AGENT_ARM_OWNERS, AgentDemoRecorder
from .scene import SceneReader, Snapshot
from .spacemouse import AgentSpaceMouse
from .views import DEFAULT_IMAGE_PX, capture_views

DIRECTION = "1A"
HAND_MOUNT = "forward"
MAX_TURNS = 30
MAX_SIM_S = 20.0  # robot time per attempt (the clock stops while the model thinks); over it = failed (v1: 15 s)
DONE_WAIT_STEPS = 10  # after "done": steps beyond the success hold to let the check confirm
LLM_FAILURES_TO_STOP = 2  # replies in a row that could not be obtained (after the CLI's retries): stop the run
AGENT_CSV_FIELDS = tuple(CSV_FIELDS) + ("replies", "input_tokens", "output_tokens", "cache_read_tokens",
                                         "cache_write_tokens", "cost_usd", "llm_wait_s", "wall_s")
TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("cannot serialize {!r}".format(type(value)))


class AgentAttemptTable(AttemptTable):
    """``attempts.csv`` with the human columns plus the model's replies, tokens and waiting time."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        if not self.path.is_file():
            self.fields = AGENT_CSV_FIELDS

    def append(self, row: Dict[str, Any]) -> bool:
        clean = {key: "" if row.get(key) is None else str(row.get(key)) for key in self.fields}
        self._rows.append(clean)
        self._pending.append(clean)
        return self.flush()

    def save_unwritten(self, stamp: str) -> Optional[Path]:
        """At exit, if the table is still locked: the whole table (agent columns too) to a second file."""

        if not self._pending:
            return None
        path = self.path.with_name("attempts_unsaved_{}.csv".format(stamp))
        try:
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.fields), extrasaction="ignore", restval="")
                writer.writeheader()
                writer.writerows(self._rows)
        except OSError:
            return None
        return path


class AgentRunLog:
    """``<log_root>/<stamp>_agent_<suite>/``: metadata.json, events.jsonl, conversations/attempt_NNN.json."""

    def __init__(self, log_root: Path, suite: str) -> None:
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base = Path(log_root) / "{}_agent_{}".format(self.run_id, suite)
        path, suffix = base, 1
        while True:
            try:
                path.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                suffix += 1
                path = base.with_name("{}_{}".format(base.name, suffix))
        self.path = path
        (self.path / "conversations").mkdir()
        self._stream = (self.path / "events.jsonl").open("w", encoding="utf-8")

    def metadata(self, contents: Dict[str, Any]) -> None:
        (self.path / "metadata.json").write_text(json.dumps(contents, indent=2, default=_json_default), encoding="utf-8")

    def event(self, contents: Dict[str, Any]) -> None:
        self._stream.write(json.dumps(contents, default=_json_default, separators=(",", ":")) + "\n")
        self._stream.flush()

    def conversation(self, attempt: int, contents: Dict[str, Any]) -> Path:
        path = self.path / "conversations" / "attempt_{:03d}.json".format(int(attempt))
        path.write_text(json.dumps(contents, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")
        return path

    def close(self) -> None:
        self._stream.close()


@dataclass
class AgentSettings:
    suite: str
    tasks: List[int]
    demos_per_task: int
    seed: int
    data_root: Path
    log_root: Path
    max_turns: int = MAX_TURNS
    max_sim_s: float = MAX_SIM_S
    max_attempts: Optional[int] = None  # this run, all tasks together
    headless: bool = False
    realtime: bool = True
    video: bool = True
    view_size: Optional[Tuple[int, int]] = None
    image_px: int = DEFAULT_IMAGE_PX
    planner_backend: str = "ompl"
    planner_speed_m_s: float = PLANNER_MAX_SPEED_M_S
    clearance_m: float = PREGRASP_CLEARANCE_M
    planner_python: Optional[str] = None
    arm_speed_scale: float = LIBERO_ARM_TRANSLATION_SPEED_SCALE
    rotation_speed_scale: float = LIBERO_ARM_ROTATION_SPEED_SCALE
    object_mass_scale: float = 1.0
    object_masses_kg: Optional[Dict[str, float]] = None
    hold_steps: int = SUCCESS_HOLD_STEPS


@dataclass
class AgentResult:
    exit_code: int
    reason: str
    suite_root: Path
    run_dir: Optional[Path] = None
    attempts: int = 0
    successes: int = 0
    demos: List[Path] = field(default_factory=list)
    videos: List[Path] = field(default_factory=list)
    usage: Counter = field(default_factory=Counter)
    cost_usd: float = 0.0
    llm_wait_s: float = 0.0


def agent_panel(*, task_id: int, language: str, labels: List[str], status: List[bool], phase: str, thinking: bool,
                plan: str, robot_s: Optional[float], limit_s: float, hold_count: int, hold_steps: int,
                disturbed: List[Dict[str, Any]], saved: int, target: int, rate_text: str,
                tokens_text: str) -> List[Tuple[str, Tuple[int, int, int]]]:
    lines: List[Tuple[str, Tuple[int, int, int]]] = [("AGENT {}  TASK {}: {}".format(DIRECTION, task_id, language),
                                                      WHITE)]
    for label, ok in zip(labels, status):
        lines.append(("[OK] " + label if ok else "[--] " + label, GREEN if ok else GREY))
    lines.append((phase if len(phase) <= 96 else phase[:93] + "...", AMBER if thinking else WHITE))
    if plan:
        lines.append(("plan: " + (plan if len(plan) <= 80 else plan[:77] + "..."), GREY))
    lines.append(("robot time {} / {:g} s".format("-" if robot_s is None else "{:.1f}".format(robot_s), limit_s),
                  WHITE))
    if hold_count > 0:
        lines.append(("SUCCESS {}/{} - holding".format(hold_count, hold_steps), GREEN))
    for entry in list(disturbed)[:2]:
        lines.append(("MOVED: " + describe_disturbance(entry), AMBER))
    lines.append(("successes {}/{}   success rate {}   {}".format(saved, target, rate_text, tokens_text), WHITE))
    lines.append(("R: skip this layout (a failure once the arm moved)   Q: quit", GREY))
    return lines


def _short_tokens(usage: Counter) -> str:
    total_in = usage["input_tokens"] + usage["cache_read_tokens"] + usage["cache_write_tokens"]
    return "tokens in {:.1f}k out {:.1f}k".format(total_in / 1e3, usage["output_tokens"] / 1e3)


def run_agent_collect(config: WristConfig, settings: AgentSettings, make_agent: Callable[[], Any],
                      agent_info: Dict[str, Any]) -> AgentResult:
    """Collect ``demos_per_task`` agent successes for each task (tasks already full are skipped)."""

    if settings.suite not in PLANNER_SUITES:
        raise ValueError("the agent entry covers {} only".format(" and ".join(PLANNER_SUITES)))
    if settings.demos_per_task < 1 or settings.max_turns < 1:
        raise ValueError("demos per task and max turns must be at least 1")
    suite = settings.suite
    spec = shadow_spec(HAND_MOUNT)
    task_rows = suite_task_table(suite)
    task_names = {row["task_id"]: row["task_name"] for row in task_rows}
    languages = {row["task_id"]: row["language"] for row in task_rows}
    tasks = [int(task) for task in settings.tasks]
    if not tasks or any(task not in task_names for task in tasks):
        raise ValueError("tasks must be within 0-{}".format(len(task_rows) - 1))
    suite_root = Path(settings.data_root) / suite
    table = AgentAttemptTable(suite_root / ATTEMPTS_CSV)
    store = DemoStore(suite_root, task_names)
    videos_dir = suite_root / VIDEO_DIR
    result = AgentResult(0, "completed", suite_root)

    def pending_task() -> Optional[int]:
        return next((task for task in tasks if table.success_count(task) < settings.demos_per_task), None)

    if pending_task() is None:
        print("every requested {} task already has {} agent successes in {}".format(
            suite, settings.demos_per_task, table.path))
        result.reason = "nothing to collect"
        return result

    if not settings.headless:
        enable_dpi_awareness()
    keys = KeyPlanner(settings.planner_backend, settings.planner_speed_m_s, settings.clearance_m,
                      settings.planner_python)
    spacemouse = AgentSpaceMouse(config, settings.arm_speed_scale, settings.rotation_speed_scale)
    agent_views = AgentViews()  # the model's top and side views (its GL context is made at the first capture)
    log = AgentRunLog(settings.log_root, suite)
    result.run_dir = log.path
    keyboard = KeyboardCommandRouter()
    reset_feedback = ResetFeedback(keyboard)
    clock = FixedRateClock(config.control_hz, high_resolution_timer=False)
    timer = _WindowsTimerResolution().__enter__()
    rt: Dict[str, Any] = {"session": None, "env": None, "task_id": None, "view": None, "video": None}
    finishing: List[AttemptVideo] = []
    layouts_used: Dict[int, int] = {}
    exit_code, reason = 0, "completed"

    def make_session(task: int) -> CollectionSession:
        return CollectionSession(spec, config, suite=suite, task_id=task, seed=settings.seed,
                                 object_mass_scale=settings.object_mass_scale,
                                 object_masses_kg=settings.object_masses_kg)

    def next_layout_index(task: int) -> int:
        return max(table.next_layout(task), store.next_placement_index(task), layouts_used.get(task, -1) + 1)

    def open_task(task: int) -> None:
        if rt["session"] is not None:
            rt["session"].close()
        rt["task_id"] = task
        rt["session"] = make_session(task)
        rt["session"].open()
        rt["env"] = rt["session"].env

    def build_placement(index: int) -> None:
        """Reset to this layout; composer, planner, scene reader, monitors and the window on the new model; settle."""
        session, env = rt["session"], rt["env"]
        session.reset_to(placement_seed(settings.seed, rt["task_id"], index))
        rt["model_xml"] = env.sim.model.get_xml()
        composer = PlannerActionComposer(env, spec)
        composer.initialize_goal()
        planner_scene = PlannerScene(env, composer)
        rt.update(composer=composer, planner_scene=planner_scene,
                  rays=FingertipRays(env, planner_scene.robot_geoms, enabled=True))
        keys.bind(planner_scene, rt["model_xml"])
        rt["settle"] = settle_scene(env, composer)
        composer.hold_here()
        _pos, home_rot = composer.ee_pose()
        rt["reader"] = SceneReader(env, composer, planner_scene, home_rot)
        monitor = TaskSuccessMonitor.for_env(env, settings.hold_steps)
        rt["monitor"] = monitor
        rt["other_objects"] = sorted(set(env.objects_dict) - goal_object_names(monitor.goal_states, env.objects_dict))
        rt["disturb"] = DisturbanceMonitor(rt["other_objects"], DISTURB_MOVE_M, DISTURB_TILT_DEG)
        rt["recorder"] = AgentDemoRecorder(len(monitor.goal_states), hand_dof=spec.hand_dof)
        rt["layout"] = (index, session.placement_seed)
        layouts_used[rt["task_id"]] = max(layouts_used.get(rt["task_id"], -1), index)
        tri_config = follow_robot_base(_shadow_tri_view_config(config), env)
        view = rt["view"]
        if view is None:  # always: the model's images come from this window (headless: not shown)
            view = collection_view_window(
                tri_config, env, composer, headless=settings.headless, view_size=settings.view_size,
                key_handler=lambda key: keyboard.feed(key, source="views"),
                on_close=lambda: keyboard.feed("q", source="views_window"), preview=None,
                scene_extras=lambda: rt["rays"].geoms() if rt.get("rays") is not None else [],
                badge_points=lambda: rt["planner_scene"].badge_points() if rt.get("planner_scene") else [],
            )
            rt["view"] = view
        else:
            view.track_site = composer.controller.eef_name
            view.config = tri_config
            view.configure_cameras(env)
        spacemouse.reset()  # the human entry's rebind: inputs neutral, control frame on the main camera
        rt["control_frame"] = spacemouse.bind_camera(env, tri_config.front_camera_name)
        rt["camera_pose"] = operator_camera(env, tri_config.front_camera_name)

    # ------------------------------------------------------------------ one tick
    def show(status: str, panel: List[Tuple[str, Tuple[int, int, int]]]) -> Dict[str, Any]:
        view = rt["view"]
        if view is None:
            return {}
        view.panel_lines = tuple(panel)
        return view.update(rt["env"], status_text=status)

    def panel_for(attempt: Dict[str, Any], phase: str, thinking: bool = False,
                  disturbed: Optional[List[Dict[str, Any]]] = None) -> List[Tuple[str, Tuple[int, int, int]]]:
        monitor = rt["monitor"]
        task = rt["task_id"]
        return agent_panel(task_id=task, language=languages[task], labels=monitor.labels, status=monitor.status,
                           phase=phase, thinking=thinking, plan=attempt.get("plan", ""), robot_s=sim_elapsed(attempt),
                           limit_s=settings.max_sim_s, hold_count=monitor.hold.count,
                           hold_steps=monitor.hold.hold_steps, disturbed=disturbed or [],
                           saved=table.success_count(task), target=settings.demos_per_task,
                           rate_text=table.stats(task).describe(), tokens_text=_short_tokens(attempt["usage"]))

    def status_line(attempt: Dict[str, Any]) -> str:
        return "AGENT {} {} {} | attempt {} | layout {} | {} | demo {} of {}".format(
            DIRECTION, suite, rt["task_id"], attempt["number"], rt["layout"][0], attempt["operator"],
            min(table.success_count(rt["task_id"]) + 1, settings.demos_per_task), settings.demos_per_task)

    def tick(attempt: Dict[str, Any], runner: CommandRunner, turn: int, command_index: int, phase: str) -> Optional[str]:
        """One control step of the running command; returns "success", "quit", "skip", "time" or None."""
        if keyboard.stop_event.is_set():
            runner.stop("quit")
            return "quit"
        if keyboard.take_reset():
            runner.stop("skipped")
            return "skip"
        env, monitor, recorder = rt["env"], rt["monitor"], rt["recorder"]
        step = runner.control()
        state_before = flat_state(env)
        env.step(step.action)
        events = runner.after_step()
        if attempt.get("sim_first") is None:  # the attempt's first step
            attempt["sim_first"] = float(env.sim.data.time) - float(env.control_timestep)
            rt["disturb"].set_reference(object_poses(env, rt["other_objects"]))
        for event in events:
            log.event(dict(event, task_id=rt["task_id"], attempt=attempt["number"]))
            attempt["planner_events"].append(planner_note(event, recorder.steps))
            kind = event.get("event", "")
            attempt["planner"][kind] = attempt["planner"].get(kind, 0) + 1
        confirmed = monitor.evaluate(env, True)
        now = time.perf_counter()
        moving = step.owner == "planner" or bool(np.any(step.wrist != 0.0))  # the human entry's rule
        recorder.append_agent(state=state_before, action=step.action, success=monitor.success,
                              goal_status=monitor.status, moving=moving, owner=step.owner, raw_axes=step.raw_axes,
                              arm_delta=step.wrist, hand_targets=step.hand_targets, turn=turn, command=command_index,
                              wall_s=now - attempt["wall_start"], sim_s=float(env.sim.data.time))
        if attempt.get("sim_start") is None and recorder.first_input_step is not None:
            # The clock starts with the arm's first motion, as the human entry's timer ("runs from the first move").
            attempt["sim_start"] = float(env.sim.data.time) - float(env.control_timestep)
        disturbed = rt["disturb"].update(object_poses(env, rt["other_objects"]))
        visual = show(status_line(attempt), panel_for(attempt, phase, disturbed=disturbed))
        if reset_feedback.active:
            entry = reset_feedback.settle(rt["view"])
            if entry:
                log.event(entry)
        video = rt["video"]
        if video is not None and rt["view"] is not None:
            video.push(rt["view"].last_frame, sim_elapsed(attempt))
        if visual.get("closed"):
            keyboard.feed("q", source="views")
        if settings.realtime:
            clock.wait()
        if confirmed:
            runner.stop("success")
            return "success"
        if over_time(attempt):  # the robot-time limit ends the attempt at once, mid-command too
            runner.stop("time limit")
            return "time"
        return None

    def sim_elapsed(attempt: Dict[str, Any]) -> Optional[float]:
        """Robot time since the arm's first motion (None before it); the pauses while the model thinks are not in it.

        The same start as the human entry's timer: a SpaceMouse delta or the planner driving the arm. Finger
        motion alone and the planner's computing before it moves the arm do not start it (for the human the hand
        follows the camera all the time and does not start it either).
        """
        start = attempt.get("sim_start")
        return None if start is None else max(0.0, float(rt["env"].sim.data.time) - start)

    def robot_total(attempt: Dict[str, Any]) -> Optional[float]:
        """Robot time since the attempt's first command (finger-only commands and planning waits included)."""
        first = attempt.get("sim_first")
        return None if first is None else round(max(0.0, float(rt["env"].sim.data.time) - first), 3)

    def over_time(attempt: Dict[str, Any]) -> bool:
        elapsed = sim_elapsed(attempt)
        return elapsed is not None and elapsed > settings.max_sim_s

    def ask(agent: Any, attempt: Dict[str, Any], message: str, snap: Snapshot, images: List[Any],
            turn: int) -> Tuple[Optional[Reply], str]:
        """The model's reply while the simulation waits (window and keys stay live): (reply, "") or (None, why)."""
        box: Dict[str, Any] = {}

        def work() -> None:
            try:
                box["reply"] = agent.ask(message, snap, images)
            except BaseException as exc:  # reported on the main thread
                box["error"] = exc

        worker = threading.Thread(target=work, name="agent-reply", daemon=True)
        started = time.monotonic()
        worker.start()
        while worker.is_alive():
            why = "quit" if keyboard.stop_event.is_set() else "skip" if keyboard.take_reset() else ""
            if why:
                getattr(agent, "abort", agent.close)()  # ends the CLI process at once; the pending reply fails
                worker.join(10.0)
                attempt["llm_wait_s"] += time.monotonic() - started
                return None, why
            visual = show(status_line(attempt), panel_for(attempt, "reply {}/{}: Claude is thinking  {:.1f} s".format(
                turn, settings.max_turns, time.monotonic() - started) if agent_info.get("backend") != "scripted"
                else "reply {}/{}".format(turn, settings.max_turns), thinking=True))
            if visual.get("closed"):
                keyboard.feed("q", source="views")
            worker.join(0.05)
        attempt["llm_wait_s"] += time.monotonic() - started
        clock.restart()
        if "error" in box:
            error = box["error"]
            if isinstance(error, (LlmUnavailable, LlmTurnFailed)):
                raise error
            raise LlmTurnFailed("{}: {}".format(type(error).__name__, error))
        return box["reply"], ""

    def snapshot(hand: FingerMotors) -> Snapshot:
        moved = [describe_disturbance(entry) for entry in rt["disturb"].flagged()]
        return rt["reader"].snapshot(hand, rt["monitor"].goal_states, rt["monitor"].status, moved,
                                     spacemouse.mapper.control_rotation)

    # ------------------------------------------------------------- attempts
    def begin_attempt() -> Dict[str, Any]:
        number = max(table.next_attempt_number(), store.next_attempt_number())
        attempt = {
            "number": number, "started_at": _utc_now(), "started_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "wall_start": time.perf_counter(), "usage": Counter(), "cost_usd": 0.0, "llm_wait_s": 0.0, "plan": "",
            "replies": 0, "operator": agent_info.get("operator", "agent"), "turns": [], "planner": {},
            "planner_events": [], "images": 0,
        }
        if settings.video and rt["view"] is not None:
            task = rt["task_id"]
            rt["video"] = AttemptVideo(
                videos_dir, fps=float(config.control_hz), title="TASK {}: {}".format(task, languages[task]),
                subtitle="{} | agent {} | attempt {} | layout {} | {}".format(suite, DIRECTION, number, rt["layout"][0],
                                                                         attempt["operator"]),
                stale_frame=rt["view"].last_frame, work_dir=log.path)
        log.event({"event": "attempt_start", "attempt": number, "task_id": rt["task_id"], "layout": rt["layout"][0],
                   "placement_seed": rt["layout"][1], "settle": rt["settle"], "time": _utc_now()})
        return attempt

    def planner_summary(attempt: Dict[str, Any]) -> Dict[str, Any]:
        counts = attempt["planner"]
        return {"requests": counts.get("planner_request", 0), "arrived": counts.get("planner_arrived", 0),
                "cancelled": counts.get("planner_cancel", 0), "failed": counts.get("planner_failed", 0),
                "steps": rt["recorder"].planner_steps}

    def demo_attrs(attempt: Dict[str, Any], final_duration: float, wall_duration: float, total_s: float,
                   sim_duration: float) -> Dict[str, Any]:
        env, composer, monitor, recorder = rt["env"], rt["composer"], rt["monitor"], rt["recorder"]
        session = rt["session"]
        robot = env.robots[0]
        model = env.sim.model._model
        task = rt["task_id"]
        return {
            "format": DEMO_FORMAT, "data_source": "agent", "suite": suite, "task_id": task,
            "task_name": session.task.name, "language": session.task.language, "bddl_file": session.task.bddl_file,
            "problem_folder": session.task.problem_folder, "problem_info": session.problem_info,
            "env_kwargs": session.env_kwargs, "hand_mount": HAND_MOUNT, "spec": spec.name,
            "gripper_type": spec.gripper_type, "action_dim": int(env.action_dim),
            "action_layout": {
                "arm": [0, 6], "hand": [6, int(env.action_dim)],
                "arm_meaning": "OSC_POSE delta to the adapter's desired pose: metres (world xyz), axis-angle radians",
                "hand_meaning": "Shadow actuator commands, normalized to the action limits",
            },
            "control_freq_hz": float(config.control_hz), "control_timestep_s": float(env.control_timestep),
            "model_timestep_s": float(env.model_timestep),
            "state_layout": {"time": 1, "qpos": int(model.nq), "qvel": int(model.nv), "act": int(model.na)},
            "success_rule": monitor.goal_states, "success_labels": monitor.labels,
            "success_hold_steps": monitor.hold.hold_steps, "success_check": "env._check_success()",
            "placement": PLACEMENT, "placement_seed": rt["layout"][1], "placement_index": rt["layout"][0],
            "base_seed": settings.seed, "first_input_step": recorder.first_input_step, "num_steps": recorder.steps,
            "settle": dict(rt["settle"]), "duration_s": final_duration, "wall_duration_s": wall_duration,
            "total_s": total_s, "disturbed_objects": rt["disturb"].flagged(),
            "disturb_limits": {"move_m": DISTURB_MOVE_M, "tilt_deg": DISTURB_TILT_DEG},
            "arm_owner_codes": list(AGENT_ARM_OWNERS),
            "planner": dict(planner_summary(attempt), **keys.describe()),
            "planner_events": attempt["planner_events"],
            "arm_qpos_index": [int(i) for i in robot._ref_joint_pos_indexes],
            "hand_qpos_index": [int(i) for i in robot._ref_gripper_joint_pos_indexes],
            "eef_site": composer.controller.eef_name, "eef_body": robot.robot_model.eef_name,
            "object_bodies": {name: obj.root_body for name, obj in env.objects_dict.items()},
            "image_cameras": ["agentview", "robot0_eye_in_hand"], "operator_camera": rt["camera_pose"],
            "operator": attempt["operator"], "attempt": attempt["number"], "run": log.run_id,
            "collected_at": _utc_now(),
            "agent": dict(agent_info, direction=DIRECTION, replies=attempt["replies"], usage=dict(attempt["usage"]),
                          cost_usd=round(attempt["cost_usd"], 6), llm_wait_s=round(attempt["llm_wait_s"], 3),
                          sim_duration_s=sim_duration, robot_total_s=robot_total(attempt),
                          prompt_version=PROMPT_VERSION, prompt_sha1=prompt_sha1(settings.max_sim_s),
                          max_turns=settings.max_turns, max_sim_s=settings.max_sim_s, image_px=settings.image_px,
                          images_sent=attempt["images"], agent_steps=recorder.agent_steps,
                          spacemouse=spacemouse.describe(), hand=FingerMotors().describe(),
                          timing="the simulation waits while the model thinks. duration_s: steps since the first "
                                 "arm motion (as the human demos); sim_duration_s: robot time since the first arm "
                                 "motion (the CSV time_s, the robot-time limit, the video clock; the human timer's "
                                 "start); "
                                 "robot_total_s: since the first command; wall_duration_s / total_s include the "
                                 "waits (llm_wait_s)"),
            "object_masses": rt["session"].object_masses, "versions": software_versions(),
        }

    def end_attempt(attempt: Dict[str, Any], outcome: str, ended_by: str) -> None:
        recorder, env = rt["recorder"], rt["env"]
        arm_moved = recorder.first_input_step is not None
        if not recorder.steps or (not arm_moved and (outcome == "quit" or ended_by == "R: skipped")):
            outcome = "not_started"  # as the human entry: R / Q before the arm moved is no attempt
        now = time.perf_counter()
        sim_time = sim_elapsed(attempt)
        time_s = None if sim_time is None else round(sim_time, 3)
        wall_s = round(now - attempt["wall_start"], 3)
        path = None
        if outcome == "success":
            first = recorder.first_input_step or 0
            final_duration = round((recorder.steps - first) / float(config.control_hz), 3)
            wall_duration = round(max(0.0, now - attempt["wall_start"] - (recorder.first_input_wall_s or 0.0)), 3)
            arrays = recorder.arrays(flat_state(env))
            conversation = json.dumps(attempt["turns"], ensure_ascii=False, default=_json_default).encode("utf-8")
            arrays["agent/conversation_json"] = np.frombuffer(conversation, dtype=np.uint8)
            path = store.save_demo(rt["task_id"], arrays,
                                   demo_attrs(attempt, final_duration, wall_duration, wall_s, time_s or 0.0),
                                   rt["model_xml"])
            result.demos.append(path)
            result.successes += 1
        if outcome == "success":
            rt["notice"] = "SUCCESS - {}/{} for this task ({:.1f} s, {} repl{})\nnext layout loading".format(
                table.success_count(rt["task_id"]) + 1, settings.demos_per_task, time_s or 0.0, attempt["replies"],
                "y" if attempt["replies"] == 1 else "ies")
        elif outcome in ("failed", "quit"):
            rt["notice"] = "{} - {}\nnext layout loading".format(outcome.upper(), ended_by)
        clip, rt["video"] = rt["video"], None
        video_name = ""
        if clip is not None:
            if outcome == "not_started":
                clip.discard()
            else:
                video_name = attempt_video_name(suite, rt["task_id"], attempt["number"], outcome, time_s,
                                                task_names[rt["task_id"]])
                clip.finish(outcome, time_s, ended_by, video_name)
            finishing.append(clip)
        usage = attempt["usage"]
        flagged = rt["disturb"].flagged()
        if outcome != "not_started":
            written = table.append({
                "attempt": attempt["number"], "started_at": attempt["started_local"], "task_id": rt["task_id"],
                "task": languages[rt["task_id"]], "hand_mount": HAND_MOUNT, "layout": rt["layout"][0],
                "result": outcome, "time_s": "" if time_s is None else "{:.2f}".format(time_s), "ended_by": ended_by,
                "moved_objects": "; ".join(describe_disturbance(entry) for entry in flagged), "video": video_name,
                "operator": attempt["operator"], "replies": attempt["replies"],
                **{key: usage[key] for key in TOKEN_KEYS}, "cost_usd": "{:.4f}".format(attempt["cost_usd"]),
                "llm_wait_s": "{:.1f}".format(attempt["llm_wait_s"]), "wall_s": "{:.1f}".format(wall_s),
            })
            if not written:
                print("attempts.csv is open in another program ({}); the row is kept and written later".format(
                    table.blocked), file=sys.stderr)
        record = {
            "attempt": attempt["number"], "task_id": rt["task_id"], "task_name": task_names[rt["task_id"]],
            "hand_mount": HAND_MOUNT, "placement": PLACEMENT, "placement_index": rt["layout"][0],
            "placement_seed": rt["layout"][1], "outcome": outcome, "reason": ended_by, "ended_by": ended_by,
            "demo_file": None if path is None else path.relative_to(store.root).as_posix(),
            "duration_s": time_s, "robot_total_s": robot_total(attempt), "total_s": wall_s, "steps": recorder.steps,
            "first_input_step": recorder.first_input_step, "planner": planner_summary(attempt),
            "disturbed_objects": flagged, "video": video_name or None, "run": log.run_id,
            "operator": attempt["operator"], "data_source": "agent", "direction": DIRECTION,
            "replies": attempt["replies"], "usage": dict(usage), "cost_usd": round(attempt["cost_usd"], 6),
            "llm_wait_s": round(attempt["llm_wait_s"], 3), "started_at": attempt["started_at"], "ended_at": _utc_now(),
        }
        store.log_attempt(record)
        log.event(dict(record, event="attempt_end"))
        log.conversation(attempt["number"], {"attempt": attempt["number"], "task_id": rt["task_id"],
                                             "language": languages[rt["task_id"]], "outcome": outcome,
                                             "ended_by": ended_by, "agent": agent_info, "turns": attempt["turns"]})
        result.attempts += 1 if outcome != "not_started" else 0
        result.usage.update(usage)
        result.cost_usd += attempt["cost_usd"]
        result.llm_wait_s += attempt["llm_wait_s"]
        print("attempt {} ({} task {}, layout {}): {} [{}] | robot {} s, {} repl{}, Claude wait {:.1f} s, {}{}".format(
            attempt["number"], suite, rt["task_id"], rt["layout"][0], outcome.upper(), ended_by,
            "-" if time_s is None else "{:.1f}".format(time_s), attempt["replies"],
            "y" if attempt["replies"] == 1 else "ies", attempt["llm_wait_s"], _short_tokens(usage),
            " | demo " + path.relative_to(store.root).as_posix() if path is not None else ""))

    def run_attempt() -> Optional[str]:
        """One attempt; returns a reason to stop the whole run (or None)."""
        attempt = begin_attempt()
        env, monitor, composer = rt["env"], rt["monitor"], rt["composer"]
        hand = FingerMotors()
        runner = CommandRunner(composer, spacemouse, keys, hand, float(env.control_timestep))
        spacemouse.reset()
        agent = make_agent()
        uses_images = bool(getattr(agent, "uses_images", True))
        stop_run: Optional[str] = None
        outcome, ended_by = "", ""
        try:
            monitor.evaluate(env, False)  # the goal must be unmet at the start (as in the human entry)
            snap = snapshot(hand)
            message = first_message(languages[rt["task_id"]], snap, settings.max_turns, settings.max_sim_s)
            turn = 0
            while not outcome:
                turn += 1
                if turn > settings.max_turns:
                    outcome, ended_by = "failed", "used all {} replies".format(settings.max_turns)
                    break
                images = capture_views(rt["view"], env, settings.image_px, snap, agent_views) if uses_images else []
                if uses_images and not images:
                    print("  (no view image could be captured for reply {})".format(turn), file=sys.stderr)
                attempt["images"] += len(images)
                try:
                    reply, why = ask(agent, attempt, message, snap, images, turn)
                except LlmUnavailable as exc:
                    outcome, ended_by = "quit", "Claude unavailable: {}".format(exc)
                    stop_run = ended_by
                    break
                except LlmTurnFailed as exc:
                    rt["llm_failures"] = rt.get("llm_failures", 0) + 1
                    outcome, ended_by = "quit", "Claude error: {}".format(exc)
                    if rt["llm_failures"] >= LLM_FAILURES_TO_STOP:
                        stop_run = "Claude failed {} times in a row: {}".format(rt["llm_failures"], exc)
                    break
                if reply is None:
                    outcome, ended_by = ("quit", "Q: quit") if why == "quit" else ("failed", "R: skipped")
                    if why == "quit":
                        stop_run = "Q"
                    break
                rt["llm_failures"] = 0
                attempt["replies"] += 1
                attempt["usage"].update(reply.usage)
                attempt["cost_usd"] += reply.cost_usd
                if reply.model and attempt["operator"].startswith("agent:"):
                    attempt["operator"] = "agent:" + reply.model
                parsed = parse_reply(reply.text)
                attempt["plan"] = parsed.plan
                entry = {"turn": turn, "message": message, "images": [[i.name, i.width, i.height] for i in images],
                         "reply": reply.text, "plan": parsed.plan, "commands": [c.as_dict() for c in parsed.commands],
                         "problems": list(parsed.problems), "usage": dict(reply.usage), "cost_usd": reply.cost_usd,
                         "reply_s": round(reply.duration_s, 3), "tries": reply.attempts, "cli": reply.raw,
                         "results": []}
                attempt["turns"].append(entry)
                print("  reply {}: {:.1f} s, {} | {} | {} command{}".format(
                    turn, reply.duration_s, _short_tokens(Counter(reply.usage)), parsed.plan or "(no plan)",
                    len(parsed.commands), "" if len(parsed.commands) == 1 else "s"))
                report: List[str] = []
                event: Optional[str] = None
                said_done = False
                for index, command in enumerate(parsed.commands, start=1):
                    if command.kind == "done":
                        said_done = True
                        break
                    runner.begin(command, index)
                    phase = "reply {}/{}: {} ({}/{})".format(turn, settings.max_turns, command.text(), index,
                                                            len(parsed.commands))
                    while runner.busy:
                        event = tick(attempt, runner, turn, index, phase)
                        if event:
                            break
                    if runner.result is not None:
                        report.append(runner.result.line())
                        entry["results"].append(runner.result.as_dict())
                        print("    {}".format(runner.result.line()))
                    if event:
                        break
                    if runner.result is not None and runner.result.stops_reply:
                        left = len(parsed.commands) - index
                        if left > 0:
                            report.append("the remaining {} command{} of this reply were skipped".format(
                                left, "" if left == 1 else "s"))
                        break
                if event is None and said_done:
                    # The model says the task is complete: give the success check its hold time (and a little more).
                    check = Command("spacemouse", duration_s=(settings.hold_steps + DONE_WAIT_STEPS)
                                    * float(env.control_timestep))
                    runner.begin(check, 0)
                    while runner.busy and event is None:
                        event = tick(attempt, runner, turn, 0, "reply {}/{}: done - checking the goal".format(
                            turn, settings.max_turns))
                if event == "success":
                    outcome, ended_by = "success", "goal held {:.1f} s".format(
                        monitor.hold.hold_steps / float(config.control_hz))
                elif event == "quit":
                    outcome, ended_by, stop_run = "quit", "Q: quit", "Q"
                elif event == "skip":
                    outcome, ended_by = "failed", "R: skipped"
                elif event == "time" or over_time(attempt):
                    outcome, ended_by = "failed", "time limit {:g} s".format(settings.max_sim_s)
                if outcome:
                    break
                # The model lets go of the SpaceMouse while it thinks: filters cleared, the arm stops where it is.
                spacemouse.reset()
                if getattr(composer, "_moving", False):
                    composer.hold_here()
                snap = snapshot(hand)
                note = "You said done, but the goal is not met. Continue." if said_done else ""
                message = turn_message(report, parsed.problems, snap, turn + 1, settings.max_turns, note,
                                       elapsed_s=sim_elapsed(attempt) or 0.0, limit_s=settings.max_sim_s)
        except BaseException as exc:  # the attempt is still logged, then the run stops
            ended_by = "Ctrl+C" if isinstance(exc, KeyboardInterrupt) else "error: {}: {}".format(
                type(exc).__name__, exc)
            try:
                end_attempt(attempt, "quit", ended_by)
            except Exception as log_exc:
                print("could not log the attempt: {}".format(log_exc), file=sys.stderr)
            raise
        finally:
            agent.close()
            if keys.cancel("attempt end"):
                composer.hold_here()
        end_attempt(attempt, outcome or "quit", ended_by or "stopped")
        return stop_run

    # ------------------------------------------------------------------ run
    try:
        attempts_this_run = 0
        while True:
            if keyboard.stop_event.is_set():
                reason = keyboard.quit_reason or "Q"
                break
            if settings.max_attempts is not None and attempts_this_run >= settings.max_attempts:
                reason = "attempt limit ({})".format(settings.max_attempts)
                break
            task = pending_task()
            if task is None:
                reason = "all tasks done"
                break
            if task != rt["task_id"]:
                if rt["view"] is not None:
                    rt["view"].show_notice("LOADING TASK {}: {}".format(task, languages[task]), wait_s=0.2)
                print("task {} ({} of {} agent successes): {}".format(task, table.success_count(task),
                                                                     settings.demos_per_task, languages[task]))
                open_task(task)
            if rt["view"] is not None:  # R pressed while the scene is rebuilt is dropped (the human entry's rule)
                last = rt.pop("notice", None)
                reset_feedback.begin(rt["view"], label="new layout", notice=RESET_NOTICE if last is None else
                                     last + " - R is ignored until the scene is back")
            build_placement(next_layout_index(task))
            if reset_feedback.active:  # the new scene has been stepped (settled): R works again
                log.event(reset_feedback.settle(rt["view"]))
            if attempts_this_run == 0:
                log.metadata({
                    "mode": "libero_agent_collection", "direction": DIRECTION, "suite": suite, "tasks": tasks,
                    "demos_per_task": settings.demos_per_task, "seed": settings.seed, "placement": PLACEMENT,
                    "hand_mount": HAND_MOUNT, "max_turns": settings.max_turns, "max_sim_s": settings.max_sim_s,
                    "max_commands_per_reply": MAX_COMMANDS, "image_px": settings.image_px,
                    "realtime": settings.realtime, "success_hold_steps": settings.hold_steps,
                    "agent": agent_info, "prompt_version": PROMPT_VERSION,
                    "prompt_sha1": prompt_sha1(settings.max_sim_s), "system_prompt": system_prompt(settings.max_sim_s),
                    "data": str(suite_root), "session": rt["session"].describe(),
                    "object_masses": rt["session"].object_masses, "versions": software_versions(),
                    "spacemouse": spacemouse.describe(), "planner": keys.describe(), "hand": FingerMotors().describe(),
                    "views": {"window": rt["view"].camera_setup if rt["view"] is not None else None,
                              "sent": ["main view (window)", "top view", "side view"],
                              "agent_views": AgentViews.describe()},
                })
                if settings.object_mass_scale != 1.0 or settings.object_masses_kg:
                    print(describe_object_masses(rt["session"]))
                print("Agent collection ({}): {} tasks {} | {} demos each | {} | planner {} | data {}".format(
                    DIRECTION, suite, ",".join(str(t) for t in tasks), settings.demos_per_task,
                    agent_info.get("operator"), keys.backend, suite_root))
                print("Keys (simulator window): R skip this layout (a failure once the arm moved) | Q quit")
            clock.restart()
            stop = run_attempt()
            attempts_this_run += 1
            if stop:
                reason = stop
                exit_code = 0 if stop == "Q" else 3
                break
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    except Exception as exc:
        exit_code, reason = 1, "error: {}: {}".format(type(exc).__name__, exc)
        log.event({"event": "exception", "reason": reason})
        print(reason, file=sys.stderr)
        import traceback

        traceback.print_exc()
    finally:
        try:
            if rt.get("video") is not None:
                rt["video"].discard()
            if rt.get("composer") is not None and rt.get("env") is not None:
                keys.cancel("exit")
                rt["composer"].hold_here()
                rt["env"].step(rt["composer"].compose(np.zeros(6), None))
        except Exception as exc:
            print("could not stop the arm cleanly: {}".format(exc), file=sys.stderr)
        keys.close()
        agent_views.close()
        if rt.get("view") is not None:
            rt["view"].close()
        if rt.get("session") is not None:
            rt["session"].close()
        for clip in finishing:
            path = clip.wait(FINISH_TIMEOUT_S)
            if path is not None:
                result.videos.append(path)
            elif clip.error:
                print("a video could not be written: {}".format(clip.error), file=sys.stderr)
        if not table.flush():
            print("attempts.csv is still locked ({}); unsaved rows: {}".format(table.blocked, table.save_unwritten(
                log.run_id)), file=sys.stderr)
        timer.__exit__()
        clock.close()
        log.event({"event": "exit", "reason": reason, "attempts": result.attempts, "successes": result.successes,
                   "usage": dict(result.usage), "cost_usd": result.cost_usd, "llm_wait_s": result.llm_wait_s,
                   "videos": [str(p) for p in result.videos], "demos": [str(p) for p in result.demos]})
        log.close()
    print("Agent collection stopped: {}. This run: {} attempt{}, {} success{}, Claude wait {:.0f} s, {} "
          "(API-equivalent ${:.3f}). Data: {} | log: {}".format(
              reason, result.attempts, "" if result.attempts == 1 else "s", result.successes,
              "" if result.successes == 1 else "es", result.llm_wait_s, _short_tokens(result.usage), result.cost_usd,
              suite_root, log.path))
    result.exit_code, result.reason = exit_code, reason
    return result
