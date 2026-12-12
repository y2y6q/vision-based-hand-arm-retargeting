"""The simulator side of the preview: the collection's LIBERO environment, layouts and success check,
and the dataset builder's offline renderer for the policy's images and the main view.

Same as the 1A / 1B collection: Panda + Shadow hand (forward mount), OSC controller, 20 Hz,
official object masses, objects settled before the first action (``settle_scene``), success from
the task's own BDDL check held 10 steps (``TaskSuccessMonitor``). Nothing in the simulator is
changed. The policy's images come from ``SceneRenderer`` on the same model and state, exactly as
``build_dataset.py`` made the training images; the main view uses the operator camera recorded in
the collection demos.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from build_dataset import IMAGE_SIZE  # 128, the training images (libero_collection's IMAGE_SIZE is 256)
from preview_core import HOLD_STEPS, PREVIEW_SEED, ROOT

from wrist_teleop.config import WristConfig
from wrist_teleop.libero_collect_teleop import CollectionSession, flat_state, settle_scene
from wrist_teleop.libero_collection import TaskSuccessMonitor, placement_seed, read_demo_attrs
from wrist_teleop.libero_dataset_build import SceneRenderer
from wrist_teleop.libero_planner_teleop import PlannerActionComposer
from wrist_teleop.libero_spatial_teleop import shadow_spec

HAND_MOUNT = "forward"
CONFIG_PATH = ROOT / "configs" / "spacemouse_wrist.json"
CAMERAS = ("agentview", "robot0_eye_in_hand")  # the policy's two cameras (build_dataset.CAMERAS)
DATA_ROOT = ROOT / "data" / "agent_vs_human"


def check_overlay_runtime() -> None:
    """The collection's Windows check, done where robosuite really is: in .venv-dp it comes from .venv-libero
    (``libero_overlay.pth``), while ``ensure_windows_libero_runtime`` looks under ``sys.prefix``. Read-only:
    the MuJoCo DLL copy and ``macros_private.py`` that the collection entries made there must already exist."""
    import mujoco
    import robosuite

    source = Path(mujoco.__file__).parent / "mujoco.dll"
    target = Path(robosuite.__file__).parent / "utils" / "mujoco.dll"
    macros = Path(robosuite.__file__).parent / "macros_private.py"
    same = source.is_file() and target.is_file() and (
        hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256(target.read_bytes()).digest())
    if not same or not macros.is_file() or "MUJOCO_GPU_RENDERING = False" not in macros.read_text(encoding="utf-8"):
        raise RuntimeError("the LIBERO Windows setup is missing in {}; run a collection entry once in .venv-libero"
                           .format(target.parents[2]))


def _use_overlay_check() -> None:
    """In .venv-dp only: the collection session calls our read-only check instead (this process only)."""
    import robosuite
    import wrist_teleop.libero_collect_teleop as collect

    if Path(sys.prefix).resolve() not in Path(robosuite.__file__).resolve().parents:
        collect.ensure_windows_libero_runtime = check_overlay_runtime


def operator_camera(source: str, suite: str, task_id: int) -> Dict[str, Any]:
    """The main-view camera the collection recorded (``operator_camera`` of the first demo of this task)."""
    for folder in sorted((DATA_ROOT / source / suite).glob("task{:02d}_*".format(task_id))):
        demos = sorted(folder.glob("demo_*.hdf5"))
        if demos:
            return dict(read_demo_attrs(demos[0])["operator_camera"])
    raise FileNotFoundError("no {} demo of {} task {} to read the main camera from".format(source, suite, task_id))


class Views:
    """Offline renders of one model: the policy's two 128 px images (upright) and the 768 x 576 main view."""

    def __init__(self, model_xml: str, camera: Dict[str, Any]) -> None:
        self.scene = SceneRenderer(model_xml, IMAGE_SIZE)
        self.scene.set_camera(camera["name"], camera["pos"], camera["quat_wxyz"], camera["fovy_deg"])
        self.main_camera = str(camera["name"])

    def render(self, state: np.ndarray, attrs: Optional[Dict[str, Any]] = None) -> Tuple[
            np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
        """(main view, agentview, eye-in-hand) upright RGB, and the low-dim obs when ``attrs`` is given."""
        self.scene.set_state(state)
        agent, wrist = (self.scene.render(name) for name in CAMERAS)
        robot = self.scene.robot_obs(attrs) if attrs is not None else None
        return self.scene.render(self.main_camera, main=True), agent, wrist, robot

    def close(self) -> None:
        self.scene.close()


class ViewSlot:
    """One renderer at a time.

    Checked 2026-11-28 (MuJoCo 3.2.3, Windows): when any MuJoCo GL context is freed - one of ours, or
    robosuite's own when ``env.reset()`` rebuilds the model - the 768 x 576 main view of every renderer
    made before it comes out black (the 128 px images stay fine). So the slot frees the old renderer
    first and then makes a new one: after every reset (``fresh=True``) and whenever the model changes.
    """

    def __init__(self) -> None:
        self.views: Optional[Views] = None
        self.key = ""

    def get(self, model_xml: str, camera: Dict[str, Any], fresh: bool = False) -> Views:
        key = hashlib.sha1((model_xml + repr(sorted(camera.items()))).encode("utf-8")).hexdigest()
        if self.views is None or fresh or key != self.key:
            self.close()
            self.views, self.key = Views(model_xml, camera), key
        return self.views

    def close(self) -> None:
        if self.views is not None:
            self.views.close()
        self.views, self.key = None, ""


class PreviewSim:
    """One LIBERO task at a time, reset to the preview's seeded layouts."""

    def __init__(self, config_path: Path = CONFIG_PATH) -> None:
        self.config = WristConfig.load(config_path)
        self.spec = shadow_spec(HAND_MOUNT)
        self.session: Optional[CollectionSession] = None
        self.key: Optional[Tuple[str, int]] = None
        self.composer: Any = None
        self.monitor: Optional[TaskSuccessMonitor] = None
        self.attrs: Dict[str, Any] = {}
        self.model_xml = ""
        self.steps = 0
        self.low = self.high = np.zeros(0)

    @property
    def env(self) -> Any:
        return self.session.env

    @property
    def control_hz(self) -> float:
        return float(self.config.control_hz)

    def open_task(self, suite: str, task_id: int) -> None:
        if self.key == (suite, task_id):
            return
        self.close()
        _use_overlay_check()
        self.session = CollectionSession(self.spec, self.config, suite=suite, task_id=task_id, seed=PREVIEW_SEED)
        self.session.open()
        self.key = (suite, task_id)

    def load_layout(self, index: int) -> Dict[str, Any]:
        """Reset to layout ``index`` (seed ``placement_seed(2030, task, index)``) and let the objects settle."""
        if self.session is None or self.key is None:
            raise RuntimeError("open a task first")
        seed = placement_seed(PREVIEW_SEED, self.key[1], index)
        self.session.reset_to(seed)
        env = self.env
        self.model_xml = env.sim.model.get_xml()  # robosuite 1.4 rebuilds the model on reset
        composer = PlannerActionComposer(env, self.spec)
        composer.initialize_goal()
        settle = settle_scene(env, composer)
        composer.hold_here()
        self.composer = composer
        self.monitor = TaskSuccessMonitor.for_env(env, HOLD_STEPS)
        robot = env.robots[0]
        self.attrs = {"eef_site": composer.controller.eef_name, "eef_body": robot.robot_model.eef_name,
                      "arm_qpos_index": [int(i) for i in robot._ref_joint_pos_indexes],
                      "hand_qpos_index": [int(i) for i in robot._ref_gripper_joint_pos_indexes]}
        low, high = env.action_spec
        self.low, self.high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
        self.steps = 0
        return {"placement_seed": seed, "settle": settle, "language": str(self.session.task.language)}

    def site_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.composer.ee_pose()

    def step(self, action: np.ndarray) -> bool:
        """One control step; True once the task's success check has held ``HOLD_STEPS`` steps."""
        self.env.step(np.asarray(action, dtype=np.float64))
        self.steps += 1
        return bool(self.monitor.evaluate(self.env, True))

    @property
    def hold_count(self) -> int:
        return int(self.monitor.hold.count) if self.monitor is not None else 0

    def state(self) -> np.ndarray:
        return flat_state(self.env)

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
        self.session, self.key = None, None
