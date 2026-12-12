"""Run one trained policy in the collection system's window, chosen on the command line.

    .venv-dp\\Scripts\\python.exe experiments\\agent_vs_human\\dp_eval\\run_policy.py --policy 1
    .venv-dp\\Scripts\\python.exe experiments\\agent_vs_human\\dp_eval\\run_policy.py --list

``--policy``: the number from ``--list`` (1-4 now) or the run name (agent_tomato_sauce, ...). One policy
per run; for another one, quit (Q) and run the command again with its number.

The window is the collection entry's (main view, close-up, side view; ``collection_view_window``),
with the policy's two 128 px camera images as the small picture in the lower left (where the human
collection shows the webcam). The simulator, layouts, rollout, success check, CSV and video names
are those of ``run_policy_preview.py``: base seed 2030; the policy sees the last 2 steps, predicts 16
actions, 8 run, it predicts again; success = the task's own check true for 10 steps in a row; 30 s
of robot time at most. With the same torch seed both programs step through identical states
(checked 2026-11-29: 167 states, difference 0).

Smooth picture: the simulation runs ahead and a player thread puts the recorded states on the window
at a steady 40 pictures per second (two per control step, as in the collection), so the pause while
the policy predicts (~0.15 s every 8 steps; the simulation waits for it) does not show. The window
starts 1 s behind the simulation; the simulation may get further ahead (up to 20 s). If the lead gets
short, the window shows 20 pictures per second until it has grown again. What the policy sees and
does does not change. A key that stops an attempt keeps only the steps the window has shown.

Keys in the window:
  space   start (on a fresh layout) / pause / resume
  R       the same layout again (a new try)
  N       next layout
  S       slow motion on/off (0.25x; only the window, the robot time is the same)
  V       replay the last attempt (recorded states, no new inference)
  Q, Esc  quit (also the window's close button)

Every attempt that ran at least one step: a video of the window in
outputs/agent_vs_human/policy_preview/videos/ and a row in preview_attempts.csv there.
``--check-s`` runs one short attempt without a window (tests only).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import queue
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import preview_core as pc  # noqa: E402  (puts src/, the experiment and dp_training on sys.path)
from wrist_teleop.libero_spatial_teleop import configure_local_libero_paths  # noqa: E402

configure_local_libero_paths()  # before anything imports libero (else it asks for paths)

import numpy as np  # noqa: E402

from preview_policy import LoadedPolicy  # noqa: E402
from preview_sim import CAMERAS, IMAGE_SIZE, PreviewSim  # noqa: E402
from wrist_teleop.libero_attempt_video import AttemptVideo  # noqa: E402
from wrist_teleop.libero_collect_teleop import collection_view_window  # noqa: E402
from wrist_teleop.libero_collection import AMBER, GREEN, GREY, RED, WHITE  # noqa: E402
from wrist_teleop.libero_dataset_build import SceneRenderer  # noqa: E402
from wrist_teleop.libero_spatial_teleop import (  # noqa: E402
    _shadow_tri_view_config,
    _WindowsTimerResolution,
    follow_robot_base,
)
from wrist_teleop.libero_views import enable_dpi_awareness  # noqa: E402

CYAN = (90, 200, 255)
SOURCE_NOTES = {"agent": "18 finger motors", "agent_1b": "7 finger knobs", "agent_2": "full control",
                "human": "human demos"}
FRAMES_PER_STEP = 2  # mid-step and end-of-step pictures: 40 per second at 20 Hz control
LEAD_STEPS = 20  # the window starts once this many steps are ready (1 s)
AHEAD_STEPS = 400  # the simulation may run up to 20 s ahead of the window (memory bound only)
# Drawing 40 pictures a second costs the simulation CPU time (measured 11-29: a step took 20 ms alone and
# ~33 ms next to the window and the policy, so 8 steps + one prediction just about fill the 0.4 s they show).
# When the lead gets short, the player skips the mid-step pictures (20 a second) until it has grown again.
LOW_WATER_STEPS = 10
HIGH_WATER_STEPS = 24
# Default window: the screen, but at most 1920 x 1080. Checked 11-29 (butter, 20 s): at 1920x1080 and 1600x900
# all 40 pictures a second with no stall; at the full 2544x1334 screen it fell to 20 a second half the time.
MAX_WINDOW = (1920, 1080)
PLAYER_NAP_S = 0.004  # the player thread's longest sleep
INSET_LABELS = ("policy: table cam", "policy: wrist cam")
HELP = "SPACE start/pause  R again  N next layout  S slow  V replay  Q quit"

# state, the policy's two images at that state (end-of-step pictures; None mid-step), success hold, robot s
Frame = Tuple[np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]], int, float]


def ascii_label(entry: pc.PolicyEntry) -> str:
    return "{} {}".format(pc.SOURCE_LABELS.get(entry.source, entry.source), entry.task_key.replace("_", " "))


def default_window_size() -> Tuple[int, int]:
    """The collection's size (the screen's work area), scaled down to fit ``MAX_WINDOW``."""
    from wrist_teleop.libero_views import default_view_size

    width, height = default_view_size()
    scale = min(1.0, MAX_WINDOW[0] / width, MAX_WINDOW[1] / height)
    return int(width * scale) // 2 * 2, int(height * scale) // 2 * 2


def pick_policy(entries: List[pc.PolicyEntry], choice: str) -> pc.PolicyEntry:
    """``choice``: 1-based number as in ``--list`` or a run name."""
    text = str(choice).strip()
    if text.isdigit():
        number = int(text)
        if not 1 <= number <= len(entries):
            raise ValueError("--policy {} does not exist; there are {} (see --list)".format(number, len(entries)))
        return entries[number - 1]
    for entry in entries:
        if entry.name == text:
            return entry
    raise ValueError("no policy named {!r} (see --list)".format(text))


# ---------------------------------------------------------------------- window side
class _DisplayData:
    def __init__(self, data: Any) -> None:
        self._data = data

    @property
    def time(self) -> float:
        return float(self._data.time)


class DisplaySim:
    """A second copy of the model, only for the window: it shows recorded states and never touches the
    simulation the policy runs in. Offers what ``LiberoViewWindow`` reads (``model._model``, ``data._data``,
    ``data.time``, ``forward``, ``step``)."""

    def __init__(self, model_xml: str) -> None:
        import mujoco

        self._mujoco = mujoco
        self.xml = model_xml
        self.model = SimpleNamespace(_model=mujoco.MjModel.from_xml_string(model_xml))
        self.data = _DisplayData(mujoco.MjData(self.model._model))

    def forward(self) -> None:
        self._mujoco.mj_forward(self.model._model, self.data._data)

    def step(self) -> None:  # never called: the window only wraps it
        pass

    def set_state(self, state: np.ndarray) -> None:
        model, data = self.model._model, self.data._data
        nq, nv = model.nq, model.nv
        data.time = float(state[0])
        data.qpos[:] = state[1:1 + nq]
        data.qvel[:] = state[1 + nq:1 + nq + nv]
        self._mujoco.mj_forward(model, data)


def inset_image(agent: np.ndarray, wrist: np.ndarray) -> np.ndarray:
    """The policy's two images (upright RGB) side by side, 2x, labelled; BGR for the window."""
    import cv2

    pair = np.concatenate([agent, np.full((agent.shape[0], 4, 3), 255, np.uint8), wrist], axis=1)
    big = cv2.resize(pair, (pair.shape[1] * 2, pair.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    half = agent.shape[1] * 2 + 4
    for i, text in enumerate(INSET_LABELS):
        x = 6 + i * half
        cv2.rectangle(big, (x - 4, 4), (x + 8 * len(text) + 6, 26), (0, 0, 0), -1)
        cv2.putText(big, text, (x, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.ascontiguousarray(big[..., ::-1])


class MidStepTap:
    """Reads the state halfway through each control step (``sim.step`` is called ``substeps`` times per
    ``env.step``), for the window's second picture per step - what the collection window does with its
    own hook. Only reads; the physics is untouched. Install again after every reset (a new sim)."""

    def __init__(self) -> None:
        self.active = False
        self.count = 0
        self.mid = 1
        self.state: Optional[np.ndarray] = None

    def install(self, env: Any) -> None:
        sim = env.sim
        self.mid = max(1, int(round(env.control_timestep / env.model_timestep)) // 2)
        if getattr(sim.step, "_policy_mid_tap", False):
            return
        original = sim.step
        tap = self

        def step(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            if tap.active:
                tap.count += 1
                if tap.count == tap.mid:
                    tap.state = np.asarray(sim.get_state().flatten(), dtype=np.float64)
            return result

        step._policy_mid_tap = True  # type: ignore[attr-defined]
        sim.step = step

    def arm(self) -> None:
        self.active, self.count, self.state = True, 0, None

    def take(self) -> Optional[np.ndarray]:
        self.active = False
        state, self.state = self.state, None
        return state


# ---------------------------------------------------------------------- the run
class PolicyRun:
    """Main thread: keys, the simulation and the policy (inference on a worker thread). Player thread:
    puts recorded pictures on the window on time. Shared state changes only under ``self.lock``."""

    def __init__(self, args: argparse.Namespace, entry: pc.PolicyEntry, count: int, number: int,
                 headless: bool = False) -> None:
        self.args, self.entry, self.count, self.number = args, entry, count, number
        self.headless = headless
        self.out = Path(args.out)
        self.table = pc.PreviewTable(self.out / pc.CSV_NAME)
        self.sim = PreviewSim()
        self.tap = MidStepTap()
        self.keys: "queue.Queue[str]" = queue.Queue()
        self.lock = threading.RLock()
        self.policy: Optional[LoadedPolicy] = None
        self.scene: Optional[SceneRenderer] = None
        self.scene_xml = ""
        self.display: Optional[DisplaySim] = None
        self.display_env: Any = None
        self.window: Any = None
        self.inset: Optional[np.ndarray] = None
        self.layout = max(int(args.layout), 0)
        self.placement_seed = 0
        self.language = ""
        self.max_robot_s = float(args.max_robot_s)
        self.speed = 1.0
        self.mode = "loading"  # loading | ready | run | done | replay
        self.paused = False
        # simulation side (ahead of the window)
        self.record: Optional[pc.AttemptRecord] = None
        self.history: Optional[pc.ObsHistory] = None
        self.actions: List[np.ndarray] = []
        self.clipped_flags: List[bool] = []
        self.worker: Optional[threading.Thread] = None
        self.box: Dict[str, Any] = {}
        self.outcome = ""  # set when the simulation has ended the attempt
        # window side
        self.frames: List[Frame] = []
        self.shown = 0
        self.next_due = 0.0
        self.started = False  # the player has started this attempt
        self.played_out = False  # the player has shown the attempt's last picture
        self.stalls = 0
        self.stalled = False
        self.half_rate = False  # skipping mid-step pictures while the lead is short
        self.skipped = 0
        self.shown_at: List[float] = []
        self.video: Optional[AttemptVideo] = None
        self.finishing: List[AttemptVideo] = []  # videos still being written (waited for at exit)
        self.stamp = ""
        self.last: Optional[pc.AttemptRecord] = None
        self.last_frames: List[Frame] = []
        self.replay_i = 0
        self.replay_back = "done"
        self.replay_over = False
        self.notice: Optional[str] = None
        self.status_word = ("LOADING", AMBER)
        self.stop_player = threading.Event()
        self.player: Optional[threading.Thread] = None

    @property
    def dt(self) -> float:
        return 1.0 / self.sim.control_hz

    def frame_period(self) -> float:
        return self.dt / FRAMES_PER_STEP / self.speed

    def steps_ahead(self) -> int:
        return (len(self.frames) - 1 - self.shown) // FRAMES_PER_STEP

    # ------------------------------------------------------------------ text in the window
    def status_text(self, robot_s: float, try_no: Optional[int]) -> str:
        return "POLICY {}/{}  {} ({})  |  layout {}, seed {}{}  |  robot {:.1f} / {:g} s{}".format(
            self.number, self.count, ascii_label(self.entry), SOURCE_NOTES.get(self.entry.source, ""),
            self.layout, self.placement_seed, "  |  try {}".format(try_no) if try_no else "", robot_s,
            self.max_robot_s, "  |  SLOW {:g}x".format(self.speed) if self.speed != 1.0 else "")

    def panel(self, hold: int, record: Optional[pc.AttemptRecord]) -> List[Tuple[str, Tuple[int, int, int]]]:
        word, color = self.status_word
        lines = [(word, color), ("success check held {}/{} steps".format(hold, pc.HOLD_STEPS), WHITE)]
        if record is not None and record.infer_ms:
            lines.append(("policy calls {}, last {:.0f} ms ({})".format(
                len(record.infer_ms), record.infer_ms[-1], "GPU" if "cuda" in str(self.policy.device) else "CPU"),
                GREY))
        if self.mode == "run" and self.started:
            lead = (len(self.frames) - self.shown) / (FRAMES_PER_STEP * self.sim.control_hz)
            lines.append(("window {:.1f} s behind the simulation".format(max(lead, 0.0)), GREY))
        lines.append((HELP, GREY))
        return lines

    def set_notice(self, text: Optional[str]) -> None:
        if text != self.notice:
            self.notice = text
            if self.window is not None:
                self.window.show_notice(text)

    def show(self, frame: Frame, record: Optional[pc.AttemptRecord]) -> None:
        """Put one recorded state on the window (its render thread draws it). Under ``self.lock``."""
        state, images, hold, robot_s = frame
        self.display.set_state(state)
        if images is not None:  # mid-step pictures keep the step's inset
            self.inset = inset_image(*images)
        self.window.panel_lines = tuple(self.panel(hold, record))
        self.window.update(self.display_env, status_text=self.status_text(
            robot_s, record.try_no if record is not None else None))

    def show_current(self) -> None:
        with self.lock:
            if self.mode == "run" and self.shown:
                self.show(self.frames[self.shown - 1], self.record)
            elif self.mode in ("done", "replay") and self.last_frames:
                self.show(self.last_frames[-1], self.last)
            else:
                self.show((self.sim.state(), None, self.sim.hold_count, 0.0), None)

    # ------------------------------------------------------------------ loading
    def load_policy(self) -> None:
        entry = self.entry
        print("loading policy {} ({}) ...".format(self.number, entry.name), flush=True)
        policy = LoadedPolicy(entry.path, self.args.device)
        for key in ("agentview_rgb", "eye_in_hand_rgb"):
            shape = list(policy.cfg.shape_meta.obs[key].shape)
            if shape != [3, IMAGE_SIZE, IMAGE_SIZE]:
                raise ValueError("{} expects {} images {}, we render {} px".format(entry.name, key, shape, IMAGE_SIZE))
        n = policy.n_obs_steps
        policy.predict({"agentview_rgb": np.zeros((n, 3, IMAGE_SIZE, IMAGE_SIZE), np.float32),
                        "eye_in_hand_rgb": np.zeros((n, 3, IMAGE_SIZE, IMAGE_SIZE), np.float32),
                        "joint_states": np.zeros((n, 7), np.float32),
                        "gripper_states": np.zeros((n, 24), np.float32),
                        "ee_pos": np.zeros((n, 3), np.float32)})  # warm-up: the first GPU call takes seconds
        self.policy = policy
        print("policy {}: step {}, {} obs / {} actions per call, on {}".format(
            entry.name, policy.info["global_step"], policy.n_obs_steps, policy.n_action_steps,
            policy.device_name()), flush=True)

    def policy_view(self, state: np.ndarray) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
        """The policy's observation at ``state`` (as build_dataset made the training images), and the two
        upright images for the window's inset (None without a window)."""
        scene = self.scene
        scene.set_state(state)
        agent, wrist = (scene.render(name) for name in CAMERAS)
        if not agent.any() or not wrist.any():
            raise RuntimeError("the policy's camera images came out all black; stopping instead of running "
                               "the policy blind")
        frame = pc.obs_frame(agent, wrist, scene.robot_obs(self.sim.attrs))
        return frame, (None if self.headless else (agent, wrist))

    def open_window(self) -> None:
        env = self.sim.env
        if self.display is not None and self.display.xml == self.sim.model_xml:
            return
        self.display = DisplaySim(self.sim.model_xml)
        self.display_env = SimpleNamespace(sim=self.display, control_timestep=env.control_timestep)
        if self.window is None:
            tri = follow_robot_base(_shadow_tri_view_config(self.sim.config), env)
            tri = replace(tri, window_name="Policy {} - {}".format(self.number, ascii_label(self.entry)))
            self.window = collection_view_window(
                tri, self.display_env, self.sim.composer, headless=self.headless, view_size=self.args.view_size,
                key_handler=self.on_window_key, on_close=lambda: self.keys.put("q"),
                preview=lambda: self.inset, scene_extras=lambda: [], badge_points=lambda: [])
        else:
            self.window.configure_cameras(self.display_env)

    def load_layout(self) -> None:
        with self.lock:
            self.mode, self.paused = "loading", False
            self.set_notice("LOADING LAYOUT {} ...".format(self.layout))
        print("loading layout {} ...".format(self.layout), flush=True)
        self.sim.open_task(self.entry.suite, self.entry.task_id)
        info = self.sim.load_layout(self.layout)
        self.placement_seed = int(info["placement_seed"])
        self.language = str(info["language"])
        self.tap.install(self.sim.env)
        # A new renderer for the policy's images after every reset. robosuite's reset frees its own GL context,
        # and then every renderer made before it renders all black (MuJoCo 3.2.3, Windows). 11-29: the user's
        # attempts after R / N ran on black images because the renderer was only made once per model.
        # Same rule as ViewSlot in preview_sim.
        if self.scene is not None:
            self.scene.close()
        self.scene, self.scene_xml = SceneRenderer(self.sim.model_xml, IMAGE_SIZE), self.sim.model_xml
        with self.lock:
            self.open_window()
            _obs, images = self.policy_view(self.sim.state())
            self.inset = inset_image(*images) if images is not None else None
            self.mode, self.record, self.outcome = "ready", None, ""
            self.status_word = ("READY", WHITE)
            self.show_current()
            self.set_notice("READY\nSPACE start  |  N next layout  |  Q quit")
        print("layout {} (seed {}) of {} task {}: {}".format(self.layout, self.placement_seed, self.entry.suite,
                                                         self.entry.task_id, self.language), flush=True)

    # ------------------------------------------------------------------ the simulation side (main thread)
    def start_attempt(self) -> None:
        now = datetime.now()
        rec = pc.AttemptRecord(entry=self.entry, layout=self.layout, placement_seed=self.placement_seed,
                               try_no=self.table.next_try(self.entry.name, self.layout), model_xml=self.sim.model_xml,
                               started=now.strftime("%Y-%m-%d %H:%M:%S"))
        state = self.sim.state()
        rec.states.append(state)
        rec.holds.append(self.sim.hold_count)
        history = pc.ObsHistory(self.policy.n_obs_steps)
        obs, images = self.policy_view(state)
        history.push(obs)
        with self.lock:
            self.stamp = now.strftime("%Y%m%d_%H%M%S")
            self.record, self.history, self.actions, self.outcome = rec, history, [], ""
            self.clipped_flags = []
            self.frames = [(state, images, self.sim.hold_count, 0.0)]
            self.shown, self.started, self.played_out, self.stalls, self.stalled = 0, False, False, 0, False
            self.half_rate, self.skipped, self.shown_at = False, 0, []
            self.mode, self.paused = "run", False
            self.status_word = ("STARTING", AMBER)
            self.set_notice(None)
            self.video = None
            if not self.args.no_video and self.window is not None:
                self.video = AttemptVideo(
                    self.out / pc.VIDEO_DIR, fps=float(self.sim.control_hz),
                    title="POLICY {}: {}".format(ascii_label(self.entry), self.language),
                    subtitle="{} | layout {} (seed {}) | try {} | policy step {}".format(
                        self.entry.name, self.layout, self.placement_seed, rec.try_no,
                        self.policy.info["global_step"]),
                    stale_frame=self.window.last_frame, work_dir=self.out)
        print("start: {} layout {} try {}".format(self.entry.name, self.layout, rec.try_no), flush=True)

    def start_inference(self) -> None:
        obs, policy, box = self.history.stacked(), self.policy, {}

        def work() -> None:
            started = time.perf_counter()
            try:
                box["chunk"], box["plan"] = policy.predict(obs)
            except BaseException as exc:  # reported on the main thread
                box["error"] = exc
            box["ms"] = 1000.0 * (time.perf_counter() - started)

        self.box = box
        self.worker = threading.Thread(target=work, name="policy-inference", daemon=True)
        self.worker.start()

    def join_worker(self) -> None:
        if self.worker is not None:
            self.worker.join()
            self.worker = None

    def compute_step(self) -> None:
        """One control step with the next action; the same as the preview's ``step_once``."""
        rec, sim = self.record, self.sim
        site_pos, site_rot = sim.site_pose()
        action, clipped = pc.env_action(self.actions.pop(0), site_pos, site_rot, sim.low, sim.high)
        self.tap.arm()
        confirmed = sim.step(action)
        mid = self.tap.take()
        rec.clipped_steps += int(clipped)
        self.clipped_flags.append(bool(clipped))
        state = sim.state()
        rec.states.append(state)
        rec.holds.append(sim.hold_count)
        obs, images = self.policy_view(state)
        self.history.push(obs)
        robot_s = rec.steps * self.dt
        previous = self.frames[-1]
        new = [(mid if mid is not None else previous[0], None, previous[2], robot_s - 0.5 * self.dt),
               (state, images, sim.hold_count, robot_s)]
        outcome = "success" if confirmed else "timeout" if robot_s >= self.max_robot_s - 1e-9 else ""
        with self.lock:
            self.frames.extend(new)
            self.outcome = outcome

    def compute(self) -> bool:
        """Advance the simulation by at most one step; True if there is more to do right away."""
        if self.mode != "run" or self.outcome:
            return False
        if self.worker is not None:
            if self.worker.is_alive():
                return False
            self.join_worker()
            if "error" in self.box:
                raise self.box["error"]
            self.actions = list(self.box["chunk"])
            self.record.infer_ms.append(float(self.box["ms"]))
        if not self.actions:
            self.start_inference()
            return False
        if self.steps_ahead() >= AHEAD_STEPS:
            return False
        self.compute_step()
        return not self.outcome and bool(self.actions) and self.steps_ahead() < AHEAD_STEPS

    # ------------------------------------------------------------------ the player thread
    def start_player(self) -> None:
        if self.player is None:
            self.player = threading.Thread(target=self._play_loop, name="policy-player", daemon=True)
            self.player.start()

    def _play_loop(self) -> None:
        while not self.stop_player.is_set():
            nap = PLAYER_NAP_S
            try:
                with self.lock:
                    if self.mode == "run":
                        self._play_attempt()
                    elif self.mode == "replay":
                        self._play_replay()
                    if self.mode in ("run", "replay") and not self.paused:
                        nap = min(nap, max(self.next_due - time.perf_counter(), 0.0005))
            except Exception as exc:  # the window must never take the program down silently
                print("player: {}: {}".format(type(exc).__name__, exc), flush=True)
            time.sleep(nap)

    def _play_attempt(self) -> None:
        now = time.perf_counter()
        if not self.started:
            if len(self.frames) - self.shown > LEAD_STEPS * FRAMES_PER_STEP or self.outcome:
                self.started, self.next_due = True, now
                self.status_word = ("RUNNING", WHITE)
            else:
                return
        if self.paused or self.played_out or now < self.next_due:
            return
        if self.shown >= len(self.frames):
            if self.outcome:
                self.played_out = True  # the main thread writes the result
            elif not self.stalled:
                self.stalls, self.stalled = self.stalls + 1, True  # the simulation fell behind: hold the picture
            return
        self.stalled = False
        ahead = self.steps_ahead()
        if self.half_rate and (ahead >= HIGH_WATER_STEPS or self.outcome):
            self.half_rate = False
        elif not self.half_rate and ahead < LOW_WATER_STEPS and not self.outcome:
            self.half_rate = True
        if self.half_rate and self.shown % FRAMES_PER_STEP == 1:  # a mid-step picture: skip it, keep the clock
            self.shown += 1
            self.skipped += 1
            self.next_due = max(self.next_due + self.frame_period(), now - self.frame_period())
            return
        frame = self.frames[self.shown]
        self.shown += 1
        self.show(frame, self.record)
        self.shown_at.append(now)
        if self.video is not None and self.shown % FRAMES_PER_STEP == 1:  # end-of-step pictures, 20 per second
            self.video.push(self.window.last_frame, frame[3])
        self.next_due = max(self.next_due + self.frame_period(), now - self.frame_period())

    def _play_replay(self) -> None:
        now = time.perf_counter()
        if self.paused or self.replay_over or now < self.next_due:
            return
        if self.replay_i >= len(self.last_frames):
            self.replay_over = True
            return
        frame = self.last_frames[self.replay_i]
        self.replay_i += 1
        self.show(frame, self.last)
        self.next_due = max(self.next_due + self.frame_period(), now - self.frame_period())

    # ------------------------------------------------------------------ results (main thread)
    def finish(self) -> None:
        """The attempt is over (all shown, or stopped by a key): result, video, CSV row."""
        with self.lock:
            rec = self.record
            rec.result = self.outcome or "aborted"
            seconds = rec.steps * self.dt
            if rec.result == "success":
                text = "SUCCESS  {:.1f} s".format(seconds)
                self.status_word, video_result, note = (text, GREEN), "success", "check held {} steps".format(
                    pc.HOLD_STEPS)
            elif rec.result == "timeout":
                text = "FAILED  not done in {:g} s".format(self.max_robot_s)
                self.status_word, video_result, note = (text, RED), "failed", "time limit {:g} s".format(
                    self.max_robot_s)
            else:
                text = None
                self.status_word, video_result, note = ("STOPPED", AMBER), "quit", "stopped by a key"
            self.last, self.last_frames = rec, self.frames[:self.shown] or self.frames[:1]
            self.mode = "done"
            self.show_current()
            if self.video is not None:
                if rec.result == "aborted" and self.shown == 0:
                    self.video.discard()
                else:
                    rec.video = pc.attempt_video_name(self.stamp, rec)
                    self.video.finish(video_result, seconds, note, rec.video)
                    self.finishing.append(self.video)
                self.video = None
            if text is not None:
                self.set_notice(text + "\nR again  |  N next layout  |  V replay  |  Q quit")
        row = self.table.append(pc.csv_row(rec, time_text=rec.started, device=self.policy.device_name(),
                                           control_hz=self.sim.control_hz))
        print("result: {} layout {} try {} -> {} in {} s robot time, {} policy calls ({} ms mean), "
              "{} clipped steps; window: {} stalls, {} mid-step pictures skipped".format(
                  rec.entry.name, rec.layout, rec.try_no, rec.result, row["robot_s"], row["policy_calls"],
                  row["mean_infer_ms"], row["clipped_steps"], self.stalls, self.skipped), flush=True)

    def abort(self) -> None:
        """A key ended a running attempt: stop the simulation, record what ran (if anything)."""
        if self.mode != "run":
            return
        self.join_worker()
        with self.lock:
            self.trim_to_shown()
        if self.record is not None and self.record.steps >= 1:
            with self.lock:
                self.outcome = "aborted"
            self.finish()
        else:
            with self.lock:
                if self.video is not None:
                    self.video.discard()
                    self.video = None
                self.mode = "done"

    def trim_to_shown(self) -> None:
        """Stopped by a key: keep only the steps the window has shown (the simulation may be seconds ahead),
        so the CSV row, the replay and the video agree with what was seen."""
        rec = self.record
        if rec is None:
            return
        steps = (self.shown - 1) // FRAMES_PER_STEP if self.shown else 0
        if steps >= rec.steps:
            return
        rec.states, rec.holds = rec.states[:steps + 1], rec.holds[:steps + 1]
        rec.clipped_steps = int(sum(self.clipped_flags[:steps]))
        calls = -(-steps // self.policy.n_action_steps)  # the predictions those steps came from
        rec.infer_ms = rec.infer_ms[:calls]
        self.frames = self.frames[:self.shown]

    def start_replay(self) -> None:
        with self.lock:
            if self.last is None or not self.last_frames or self.last.model_xml != self.sim.model_xml:
                print("nothing to replay", flush=True)
                return
            self.replay_back = self.mode  # ready (a fresh layout is loaded) or done
            self.mode, self.paused, self.replay_i, self.replay_over = "replay", False, 0, False
            self.status_word = ("REPLAY (recorded, no new inference)", CYAN)
            self.set_notice(None)
            self.next_due = time.perf_counter()

    def end_replay(self) -> None:
        with self.lock:
            self.mode = self.replay_back
            if self.mode == "ready":  # back to the fresh layout that is waiting for SPACE
                self.status_word = ("READY", WHITE)
                self.show_current()
                self.set_notice("READY\nSPACE start  |  V replay again  |  N next layout  |  Q quit")
            else:
                self.status_word = ("REPLAY OVER", CYAN)
                self.show_current()
                self.set_notice("REPLAY OVER\nV again  |  R again  |  N next layout  |  Q quit")

    # ------------------------------------------------------------------ keys (main thread)
    def on_window_key(self, key: int) -> None:
        ch = "q" if key == 27 else chr(key).lower() if 0 <= key < 256 else ""
        if ch:
            self.keys.put(ch)

    def on_key(self, ch: str) -> Optional[str]:
        if ch == "q":
            return "quit"
        if ch == " ":
            if self.mode == "ready":
                self.start_attempt()
            elif self.mode in ("run", "replay"):
                with self.lock:
                    self.paused = not self.paused
                    self.set_notice("PAUSED\nSPACE resume" if self.paused else None)
                    if not self.paused:
                        self.next_due = time.perf_counter()
        elif ch in ("r", "n"):
            if self.mode == "run":
                self.abort()
            if ch == "n":
                self.layout += 1
            self.load_layout()
        elif ch == "s":
            with self.lock:
                self.speed = 0.25 if self.speed == 1.0 else 1.0
            print("speed {:g}x".format(self.speed), flush=True)
        elif ch == "v":
            if self.mode in ("done", "ready") and self.last is not None:
                self.start_replay()
        return None

    # ------------------------------------------------------------------ main loop
    def tick(self) -> bool:
        """One round of the main thread; True if it should go again at once (more simulation to do)."""
        if self.mode == "run":
            busy = self.compute()
            if self.played_out:
                self.finish()
                return False
            return busy
        if self.mode == "replay" and self.replay_over:
            self.end_replay()
        return False

    def loop_once(self) -> None:
        if not self.tick():
            time.sleep(0.003 if self.mode == "run" else 0.01)

    def run(self) -> int:
        print(__doc__.split("Keys in the window:")[1].split("Every attempt")[0], flush=True)
        while True:
            if self.window is not None and self.window.closed:
                break
            quit_now = False
            while not self.keys.empty():
                if self.on_key(self.keys.get_nowait()) == "quit":
                    quit_now = True
                    break
            if quit_now:
                break
            self.loop_once()
        return 0

    def check(self, seconds: float) -> Dict[str, Any]:
        """Tests: one attempt of at most ``seconds`` robot time, no window on screen, real time."""
        self.max_robot_s = float(seconds)
        self.start_attempt()
        started = time.perf_counter()
        while self.mode == "run":
            self.loop_once()
        wall = time.perf_counter() - started
        gaps = np.diff(np.asarray(self.shown_at)) * 1e3 if len(self.shown_at) > 1 else np.zeros(1)
        return {"result": self.last.result, "steps": self.last.steps, "frames": len(self.last_frames),
                "calls": len(self.last.infer_ms), "mean_infer_ms": round(float(np.mean(self.last.infer_ms)), 1),
                "stalls": self.stalls, "skipped_mid_pictures": self.skipped, "wall_s": round(wall, 2),
                "robot_s": self.last.steps * self.dt,
                "picture_gap_ms": {"mean": round(float(gaps.mean()), 1), "p99": round(float(np.percentile(gaps, 99)), 1),
                                   "max": round(float(gaps.max()), 1), "over_40ms": int((gaps > 40).sum())},
                "video": self.last.video}

    def close(self) -> None:
        if self.mode == "run":
            self.abort()
        self.join_worker()
        self.stop_player.set()
        if self.player is not None:
            self.player.join(timeout=2.0)
        for clip in self.finishing:  # let the last videos finish writing
            clip.wait()
        if self.window is not None:
            self.window.close()
        if self.scene is not None:
            self.scene.close()
        self.sim.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="1", help="number from --list, or the run name (default %(default)s)")
    parser.add_argument("--layout", type=int, default=0, help="first layout (default %(default)s)")
    parser.add_argument("--max-robot-s", type=float, default=pc.MAX_ROBOT_S, help="robot time limit (default 30)")
    parser.add_argument("--device", default="auto", help="auto (GPU if there is one), cuda or cpu")
    parser.add_argument("--policy-root", type=Path, default=pc.POLICY_ROOT)
    parser.add_argument("--out", type=Path, default=pc.OUT_DIR)
    parser.add_argument("--view-size", default=None, metavar="WxH",
                        help="window size (default: the screen, at most 1920x1080; a bigger window costs the "
                             "simulation time and the picture rate drops to 20 a second at times)")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--list", action="store_true", help="the policies and their numbers")
    parser.add_argument("--check-s", type=float, default=None, help=argparse.SUPPRESS)
    return parser


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except Exception:
            pass
    args = build_parser().parse_args()
    if not 1.0 <= args.max_robot_s <= 600.0:
        print("--max-robot-s must be within 1-600", file=sys.stderr)
        return 2
    if args.view_size is not None:
        from wrist_teleop.libero_views import parse_view_size

        args.view_size = parse_view_size(args.view_size)
    entries = pc.find_policies(args.policy_root)
    if not entries:
        print("no exported policy in {}".format(args.policy_root), file=sys.stderr)
        return 2
    if args.list:
        for number, entry in enumerate(entries, 1):
            print("{}  {:<24} {}  {} task {}".format(number, entry.name, ascii_label(entry), entry.suite,
                                                    entry.task_id))
        return 0
    try:
        entry = pick_policy(entries, args.policy)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    number = entries.index(entry) + 1
    headless = args.check_s is not None
    if not headless:
        enable_dpi_awareness()
    if args.view_size is None:
        args.view_size = default_window_size()
    # Python's default 5 ms thread switch interval: 1 ms made the simulation slower than real time (11-29)
    app = PolicyRun(args, entry, len(entries), number, headless=headless)
    with _WindowsTimerResolution():
        try:
            app.load_policy()
            app.load_layout()
            app.start_player()
            if headless:
                print("CHECK", app.check(args.check_s), flush=True)
                return 0
            return app.run()
        except KeyboardInterrupt:
            print("Ctrl+C: quitting", flush=True)
            return 0
        finally:
            app.close()


if __name__ == "__main__":
    sys.exit(main())
