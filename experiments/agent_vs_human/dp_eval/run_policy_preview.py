"""Local preview of the trained Diffusion Policies in the simulator (a look, not the formal evaluation).

    .venv-dp\\Scripts\\python.exe experiments\\agent_vs_human\\dp_eval\\run_policy_preview.py

Policies: every exported policy in data/agent_vs_human/policies/ (number keys in task order, 1A then
1B). Layouts: LIBERO's seeded random placement, base seed 2030 (not the collection's 2026, not the
practice 2027). Each attempt: the policy sees its two 128 px camera images and the robot state of
the last 2 steps, predicts 16 actions, 8 run, it predicts again (the simulation waits meanwhile:
"思考中"); success = the task's own check true for 10 steps in a row; 30 s of robot time at most.
The program never ends by itself after an attempt.

Keys (in the window):
  space   start (on a fresh layout) / pause / resume
  R       the same layout again (a new try)
  N       next layout
  S       slow motion on/off (0.25x; only the display, the robot time is the same)
  V       replay the last attempt from its recorded simulator states (no new inference)
  1-9     switch policy (same layout number)
  Q, Esc  quit (also the window's close button)

Every attempt that ran at least one step: a video (the window as seen, 20 fps = robot time) in
outputs/agent_vs_human/policy_preview/videos/ and a row in preview_attempts.csv there.

``--check`` runs one short attempt per policy without a window (tests only).
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import preview_core as pc  # noqa: E402  (puts src/, the experiment and dp_training on sys.path)
from wrist_teleop.libero_spatial_teleop import configure_local_libero_paths  # noqa: E402

configure_local_libero_paths()  # before anything imports libero (else it asks for paths)

import numpy as np  # noqa: E402

from preview_policy import LoadedPolicy  # noqa: E402
from preview_sim import PreviewSim, ViewSlot, operator_camera  # noqa: E402
from preview_window import AMBER, CYAN, GREEN, HEIGHT, RED, WHITE, WIDTH, Painter, Panel, VideoFile  # noqa: E402

WINDOW = "policy preview"
TAIL_FRAMES = 10  # the final state stays 0.5 s in the video
HINT_S = 4.0
SOURCE_NOTES_ZH = {"agent": "18 个手指电机", "agent_1b": "7 个手指旋钮", "agent_2": "全控", "human": "人类示范"}
RESULT_ZH = {"success": "成功", "timeout": "超时", "aborted": "中止"}


class Preview:
    def __init__(self, args: argparse.Namespace, headless: bool = False) -> None:
        self.args = args
        self.headless = headless
        self.entries = pc.find_policies(args.policy_root)
        if not self.entries:
            raise SystemExit("no exported policy in {}".format(args.policy_root))
        self.out = Path(args.out)
        self.table = pc.PreviewTable(self.out / pc.CSV_NAME)
        self.sim = PreviewSim()
        self.views = ViewSlot()
        self.painter = Painter()
        self.policies: Dict[int, LoadedPolicy] = {}
        self.cameras: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        self.index = min(max(int(args.policy) - 1, 0), len(self.entries) - 1)
        self.layout = max(int(args.layout), 0)
        self.max_robot_s = float(args.max_robot_s)
        self.speed = 1.0
        self.mode = "ready"  # ready | run | done | replay
        self.paused = False
        self.fresh = False  # the simulator is at a just-loaded layout, nothing run yet
        self.placement_seed = 0
        self.record: Optional[pc.AttemptRecord] = None
        self.last: Optional[pc.AttemptRecord] = None
        self.video: Optional[VideoFile] = None
        self.stamp = ""
        self.history: Optional[pc.ObsHistory] = None
        self.queue: List[np.ndarray] = []
        self.worker: Optional[threading.Thread] = None
        self.box: Dict[str, Any] = {}
        self.think_start = 0.0
        self.next_due = 0.0
        self.images: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.status: Tuple[str, Tuple[int, int, int], Optional[Tuple[int, int, int]]] = ("", WHITE, None)
        self.hint, self.hint_until = "", 0.0
        self.replay: Dict[str, Any] = {}
        self.final_status: Tuple[str, Tuple[int, int, int], Optional[Tuple[int, int, int]]] = ("", WHITE, None)

    # ------------------------------------------------------------------ helpers
    @property
    def entry(self) -> pc.PolicyEntry:
        return self.entries[self.index]

    @property
    def policy(self) -> LoadedPolicy:
        return self.policies[self.index]

    @property
    def thinking(self) -> bool:
        return self.worker is not None

    def camera(self, entry: pc.PolicyEntry) -> Dict[str, Any]:
        key = (entry.source, entry.suite, entry.task_id)
        if key not in self.cameras:
            self.cameras[key] = operator_camera(*key)
        return self.cameras[key]

    def dt(self) -> float:
        return 1.0 / self.sim.control_hz

    def robot_s(self) -> float:
        return self.record.steps * self.dt() if self.record is not None and self.mode == "run" else (
            self.last.steps * self.dt() if self.last is not None and self.mode == "done" else 0.0)

    def say(self, text: str) -> None:
        self.hint, self.hint_until = text, time.perf_counter() + HINT_S
        print(text, flush=True)
        self.redraw()

    # ------------------------------------------------------------------ drawing
    def panel(self, status: str, color: Tuple[int, int, int], border: Optional[Tuple[int, int, int]], *,
              entry: Optional[pc.PolicyEntry] = None, subtitle: Optional[str] = None,
              robot_s: Optional[float] = None, hold: Optional[int] = None) -> Panel:
        entry = entry or self.entry
        if subtitle is None:
            try_no = self.record.try_no if self.record is not None and self.mode == "run" else (
                self.last.try_no if self.last is not None and self.mode == "done" else None)
            subtitle = "布局 {}（种子 {}）{}".format(self.layout, self.placement_seed,
                                                 " · 第 {} 次".format(try_no) if try_no else "")
        hold = self.sim.hold_count if hold is None else hold
        info = ["速度：{}".format("正常 1×" if self.speed == 1.0 else "慢放 {:g}×".format(self.speed)),
                "成功保持：{}/{} 步".format(hold, pc.HOLD_STEPS)]
        rec = self.record if self.mode == "run" else self.last
        if rec is not None and rec.infer_ms:
            info.append("思考 {} 次，上次 {:.0f} ms".format(len(rec.infer_ms), rec.infer_ms[-1]))
        hint = self.hint if time.perf_counter() < self.hint_until else ""
        return Panel(
            title="策略 {}/{}：{}（{}）".format(self.entries.index(entry) + 1, len(self.entries), entry.label,
                                           SOURCE_NOTES_ZH.get(entry.source, entry.source)),
            subtitle=subtitle,
            clock="机器人时间 {:.1f} / {:g} s".format(self.robot_s() if robot_s is None else robot_s, self.max_robot_s),
            status=status, status_color=color, info=tuple(info), border=border, policies=len(self.entries), hint=hint)

    def show(self, frame: np.ndarray) -> None:
        if not self.headless:
            import cv2

            cv2.imshow(WINDOW, np.ascontiguousarray(frame[..., ::-1]))

    def redraw(self, **kwargs: Any) -> np.ndarray:
        """Draw the current images with the current status (and show it)."""
        if self.images is None:
            blank = np.zeros((576, 768, 3), np.uint8), np.zeros((128, 128, 3), np.uint8), np.zeros((128, 128, 3), np.uint8)
            self.images = blank
        text, color, border = self.status
        frame = self.painter.compose(*self.images, self.panel(text, color, border, **kwargs))
        self.show(frame)
        return frame

    def busy(self, text: str) -> None:
        """A message before a blocking step (loading a policy or a layout)."""
        self.status = (text, AMBER, None)
        print(text, flush=True)
        self.redraw()
        if not self.headless:
            import cv2

            cv2.waitKey(1)

    def render_current(self, fresh: bool = False) -> Dict[str, np.ndarray]:
        """Render the simulator's state; ``fresh`` after a reset (a new renderer, see ``ViewSlot``)."""
        views = self.views.get(self.sim.model_xml, self.camera(self.entry), fresh=fresh)
        main, agent, wrist, robot = views.render(self.sim.state(), self.sim.attrs)
        self.images = (main, agent, wrist)
        return robot

    # ------------------------------------------------------------------ loading
    def load_policy(self, index: int) -> None:
        if index in self.policies:
            return
        entry = self.entries[index]
        self.busy("正在加载策略 {} …".format(entry.label))
        policy = LoadedPolicy(entry.path, self.args.device)
        for key in ("agentview_rgb", "eye_in_hand_rgb"):
            shape = list(policy.cfg.shape_meta.obs[key].shape)
            if shape != [3, pc.IMAGE_PX, pc.IMAGE_PX]:
                raise ValueError("{} expects {} images {}, the preview renders {} px".format(
                    entry.name, key, shape, pc.IMAGE_PX))
        zeros = {"agentview_rgb": np.zeros((policy.n_obs_steps, 3, 128, 128), np.float32),
                 "eye_in_hand_rgb": np.zeros((policy.n_obs_steps, 3, 128, 128), np.float32),
                 "joint_states": np.zeros((policy.n_obs_steps, 7), np.float32),
                 "gripper_states": np.zeros((policy.n_obs_steps, 24), np.float32),
                 "ee_pos": np.zeros((policy.n_obs_steps, 3), np.float32)}
        policy.predict(zeros)  # warm-up: the first call on the GPU takes seconds
        self.policies[index] = policy
        print("policy {}: step {}, {} obs / {} actions per call, on {}".format(
            entry.name, policy.info["global_step"], policy.n_obs_steps, policy.n_action_steps, policy.device_name()),
            flush=True)

    def load_layout(self) -> None:
        entry = self.entry
        self.busy("正在摆放布局 {} …".format(self.layout))
        self.sim.open_task(entry.suite, entry.task_id)
        info = self.sim.load_layout(self.layout)
        self.placement_seed = int(info["placement_seed"])
        self.render_current(fresh=True)
        self.mode, self.paused, self.fresh = "ready", False, True
        self.record = None
        self.status = ("准备好了：按空格开始", WHITE, None)
        self.redraw()
        print("layout {} (seed {}) of {} task {}: {}".format(self.layout, self.placement_seed, entry.suite,
                                                         entry.task_id, info["language"]), flush=True)

    def switch_policy(self, index: int) -> None:
        self.stop_everything()
        self.index = index
        self.load_policy(index)
        self.load_layout()

    # ------------------------------------------------------------------ attempts
    def start_attempt(self) -> None:
        entry = self.entry
        now = datetime.now()
        self.stamp = now.strftime("%Y%m%d_%H%M%S")
        rec = pc.AttemptRecord(entry=entry, layout=self.layout, placement_seed=self.placement_seed,
                               try_no=self.table.next_try(entry.name, self.layout), model_xml=self.sim.model_xml,
                               started=now.strftime("%Y-%m-%d %H:%M:%S"))
        rec.states.append(self.sim.state())
        rec.holds.append(self.sim.hold_count)
        self.record = rec
        self.history = pc.ObsHistory(self.policy.n_obs_steps)
        robot = self.render_current()
        self.history.push(pc.obs_frame(self.images[1], self.images[2], robot))
        self.queue = []
        self.mode, self.paused, self.fresh = "run", False, False
        self.status = ("运行中", WHITE, None)
        stem = "{}_{}_layout{:03d}_try{}".format(self.stamp, entry.name, self.layout, rec.try_no)
        self.video = None if self.args.no_video else VideoFile(self.out / pc.VIDEO_DIR, stem)
        frame = self.redraw()
        if self.video is not None:
            self.video.add(frame)
        print("start: {} layout {} try {}".format(entry.name, self.layout, rec.try_no), flush=True)

    def start_inference(self) -> None:
        obs = self.history.stacked()
        policy = self.policy
        box: Dict[str, Any] = {}

        def work() -> None:
            started = time.perf_counter()
            try:
                box["chunk"], box["plan"] = policy.predict(obs)
            except BaseException as exc:  # reported on the main thread
                box["error"] = exc
            box["ms"] = 1000.0 * (time.perf_counter() - started)

        self.box = box
        self.worker = threading.Thread(target=work, name="policy-inference", daemon=True)
        self.think_start = time.perf_counter()
        self.worker.start()
        self.status = ("思考中…", AMBER, None)
        self.redraw()

    def join_worker(self) -> None:
        if self.worker is not None:
            self.worker.join()
            self.worker = None

    def collect_inference(self) -> None:
        self.join_worker()
        if "error" in self.box:
            raise self.box["error"]
        self.queue = [row for row in self.box["chunk"]]
        self.record.infer_ms.append(float(self.box["ms"]))
        self.status = ("运行中", WHITE, None)
        self.next_due = time.perf_counter()

    def step_once(self) -> None:
        rec, sim = self.record, self.sim
        site_pos, site_rot = sim.site_pose()
        action, clipped = pc.env_action(self.queue.pop(0), site_pos, site_rot, sim.low, sim.high)
        confirmed = sim.step(action)
        rec.clipped_steps += int(clipped)
        rec.states.append(sim.state())
        rec.holds.append(sim.hold_count)
        robot = self.render_current()
        self.history.push(pc.obs_frame(self.images[1], self.images[2], robot))
        frame = self.redraw()
        if self.video is not None:
            self.video.add(frame)
        self.next_due = max(self.next_due + self.dt() / self.speed, time.perf_counter())
        if confirmed:
            self.finish("success")
        elif rec.steps * self.dt() >= self.max_robot_s - 1e-9:
            self.finish("timeout")

    def finish(self, result: str) -> None:
        rec = self.record
        rec.result = result
        seconds = rec.steps * self.dt()
        if result == "success":
            self.final_status = ("成功！用时 {:.1f} s".format(seconds), GREEN, GREEN)
        elif result == "timeout":
            self.final_status = ("失败：{:g} s 内没完成".format(self.max_robot_s), RED, RED)
        else:
            self.final_status = ("已中止（按了键）", AMBER, None)
        self.status = self.final_status
        self.mode = "done"
        self.last = rec
        frame = self.redraw()
        if self.video is not None:
            if result != "aborted":
                self.video.add(frame, TAIL_FRAMES)
            rec.video = pc.attempt_video_name(self.stamp, rec)
            self.video.finish(rec.video)
            self.video = None
        row = self.table.append(pc.csv_row(rec, time_text=rec.started, device=self.policy.device_name(),
                                           control_hz=self.sim.control_hz))
        print("result: {} layout {} try {} -> {} in {} s robot time, {} policy calls ({} ms mean), "
              "{} clipped steps".format(rec.entry.name, rec.layout, rec.try_no, result, row["robot_s"],
                                        row["policy_calls"], row["mean_infer_ms"], row["clipped_steps"]), flush=True)
        if not self.headless:
            self.say("R 同一布局再来一次   N 下一个布局   V 重看这一次   1-{} 换策略".format(len(self.entries)))

    def stop_everything(self) -> None:
        """Before loading something else: end a replay, close a running attempt as aborted."""
        if self.mode == "replay":
            self.end_replay(redraw=False)
        if self.mode == "run":
            self.join_worker()
            if self.record is not None and self.record.steps >= 1:
                self.finish("aborted")
            else:
                if self.video is not None:
                    self.video.abort()
                    self.video = None
                self.mode = "done"
        self.queue = []

    # ------------------------------------------------------------------ replay
    def start_replay(self) -> None:
        rec = self.last
        self.replay = {"rec": rec, "i": 0, "back": self.mode}
        self.mode, self.paused = "replay", False
        self.next_due = time.perf_counter()

    def replay_step(self) -> None:
        rec, i = self.replay["rec"], self.replay["i"]
        # the same renderer as the live view when the model is the same (any layout of the same task)
        main, agent, wrist, _ = self.views.get(rec.model_xml, self.camera(rec.entry)).render(rec.states[i])
        self.images = (main, agent, wrist)
        self.status = ("回放中（不重新推理）" if not self.paused else "回放暂停（空格继续）", CYAN, None)
        self.redraw(entry=rec.entry, robot_s=i * self.dt(), hold=rec.holds[i],
                    subtitle="重看：布局 {} 第 {} 次（{}）".format(rec.layout, rec.try_no,
                                                          RESULT_ZH.get(rec.result, rec.result)))
        self.replay["i"] = i + 1
        self.next_due = max(self.next_due + self.dt() / self.speed, time.perf_counter())
        if self.replay["i"] >= len(rec.states):
            self.end_replay()

    def end_replay(self, redraw: bool = True) -> None:
        back = self.replay.get("back", "done")
        self.replay = {}
        self.mode = back
        if redraw:
            self.render_current()  # the simulator itself was never touched
            self.status = self.final_status if back == "done" else ("准备好了：按空格开始", WHITE, None)
            self.redraw()

    # ------------------------------------------------------------------ keys and the loop
    def on_key(self, key: int) -> Optional[str]:
        ch = chr(key).lower() if 0 <= key < 256 else ""
        if key == 27 or ch == "q":
            return "quit"
        if ch == " ":
            if self.mode == "ready" and self.fresh:
                self.start_attempt()
            elif self.mode in ("run", "replay"):
                self.paused = not self.paused
                self.next_due = time.perf_counter()
                if self.mode == "run" and not self.thinking:
                    self.status = ("已暂停（空格继续）", AMBER, None) if self.paused else ("运行中", WHITE, None)
                    self.redraw()
                elif self.mode == "replay":
                    self.status = ("回放暂停（空格继续）" if self.paused else "回放中（不重新推理）", CYAN, None)
                    self.redraw(entry=self.replay["rec"].entry)
            else:
                self.say("这一次已经结束：R 同一布局再来，N 下一个布局，V 重看")
        elif ch == "r":
            self.stop_everything()
            self.load_layout()
        elif ch == "n":
            self.stop_everything()
            self.layout += 1
            self.load_layout()
        elif ch == "s":
            self.speed = self.args.slow if self.speed == 1.0 else 1.0
            if self.mode != "run" or self.paused or self.thinking:
                self.redraw()
        elif ch == "v":
            if self.mode == "run":
                self.say("先等这一次结束（或按 R / N），再按 V 重看")
            elif self.last is None:
                self.say("还没有可以重看的一次")
            else:
                if self.mode == "replay":
                    self.end_replay(redraw=False)
                self.start_replay()
        elif ch.isdigit() and ch != "0":
            index = int(ch) - 1
            if index >= len(self.entries):
                self.say("只有 {} 个策略".format(len(self.entries)))
            elif index != self.index:
                self.switch_policy(index)
        return None

    def wait_ms(self) -> int:
        if self.headless:
            return 0
        now = time.perf_counter()
        if self.mode in ("run", "replay") and not self.paused and not self.thinking:
            if self.mode == "run" and not self.queue:
                return 1
            return int(min(50.0, max(1.0, 1000.0 * (self.next_due - now))))
        return 15 if self.thinking else 30

    def tick(self) -> None:
        now = time.perf_counter()
        if self.hint and now >= self.hint_until:
            self.hint = ""
            if self.mode not in ("run", "replay") or self.paused or self.thinking:
                self.redraw()
        if self.mode == "run":
            if self.thinking:
                if self.headless or not self.worker.is_alive():
                    self.collect_inference()
                else:
                    self.status = ("思考中… {:.1f} s".format(now - self.think_start), AMBER, None)
                    self.redraw()
            elif self.paused:
                return
            elif not self.queue:
                self.start_inference()
            elif self.headless or now >= self.next_due:
                self.step_once()
        elif self.mode == "replay" and not self.paused and (self.headless or now >= self.next_due):
            self.replay_step()

    def window_closed(self) -> bool:
        import cv2

        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def run(self) -> int:
        import cv2

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, WIDTH, HEIGHT)
        print(__doc__.split("Keys (in the window):")[1].split("Every attempt")[0], flush=True)
        try:
            self.switch_policy(self.index)
            while True:
                key = cv2.waitKey(self.wait_ms())
                if self.window_closed():
                    break
                if key != -1 and self.on_key(key & 0xFF) == "quit":
                    break
                self.tick()
        except KeyboardInterrupt:
            print("Ctrl+C: quitting", flush=True)
        finally:
            self.close()
            cv2.destroyAllWindows()
        return 0

    def check(self, indices: List[int], seconds: float) -> int:
        """Headless test: one short attempt per policy (no window, no real-time wait)."""
        self.max_robot_s = seconds
        for index in indices:
            self.switch_policy(index)
            self.start_attempt()
            while self.mode == "run":
                self.tick()
            rec = self.last
            print("CHECK {}: {} steps, {} calls, clipped {}, max hold {}, states {}, video {}".format(
                rec.entry.name, rec.steps, len(rec.infer_ms), rec.clipped_steps, max(rec.holds), len(rec.states),
                rec.video), flush=True)
            self.start_replay()  # the replay path, rendered without a window
            while self.mode == "replay":
                self.tick()
        self.close()
        return 0

    def close(self) -> None:
        try:
            self.stop_everything()
        finally:
            self.views.close()
            self.sim.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=int, default=1, help="policy number to start with (1 = first in the list)")
    parser.add_argument("--layout", type=int, default=0, help="layout number to start with (default 0)")
    parser.add_argument("--slow", type=float, default=pc.SLOW_FACTOR, help="slow-motion factor of S (default 0.25)")
    parser.add_argument("--max-robot-s", type=float, default=pc.MAX_ROBOT_S, help="robot time per attempt (30 s)")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--policy-root", type=Path, default=pc.POLICY_ROOT)
    parser.add_argument("--out", type=Path, default=pc.OUT_DIR, help="videos/ and preview_attempts.csv go here")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--list", action="store_true", help="list the policies and exit")
    parser.add_argument("--check", default=None, metavar="N,M",
                        help="test only: one short headless attempt for these policy numbers, then exit")
    parser.add_argument("--check-s", type=float, default=2.0, help="robot seconds per --check attempt")
    return parser


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # a console without Chinese must not stop the program
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args()
    if not 0.05 <= args.slow <= 1.0 or not 1.0 <= args.max_robot_s <= 600.0:
        print("--slow must be within 0.05-1 and --max-robot-s within 1-600", file=sys.stderr)
        return 2
    if args.list:
        for number, entry in enumerate(pc.find_policies(args.policy_root), 1):
            print("{}  {:<24} {}  {} task {}".format(number, entry.name, entry.label, entry.suite, entry.task_id))
        return 0
    if args.check:
        indices = [int(v) - 1 for v in args.check.split(",") if v.strip()]
        return Preview(args, headless=True).check(indices, args.check_s)
    return Preview(args).run()


if __name__ == "__main__":
    sys.exit(main())
