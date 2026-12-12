"""Number keys 1-9 for the agent: the human collection entry's approach planner, unchanged.

``press(n)`` repeats the collection entry's ``request_target`` (it is a
closure inside ``run_libero_collect``, so it cannot be imported): the same
``approach_goal`` above target n's box with the same clearance, the hand's
orientation kept, the same obstacle list, the same planner payload (OMPL
checked routes, or the straight lift / traverse / descend), the same
``ApproachPlanner`` state machine and speed. ``tick`` is the planner's own
``tick``; the loop gives its goal to ``PlannerActionComposer.set_goal`` as the
human loop does. Key 0 cancels, as for the human.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from wrist_teleop.libero_motion_planning import (
    PLANNER_BACKENDS,
    PLANNER_MAX_SPEED_M_S,
    PREGRASP_CLEARANCE_M,
    ApproachPlanner,
    OmplPlannerSidecar,
    approach_goal,
    cartesian_candidates,
    discover_planner_python,
    straight_waypoints,
)
from wrist_teleop.libero_planner_teleop import (
    OMPL_SIMPLIFY_S,
    OMPL_TIME_LIMIT_S,
    SCENE_DIR,
    _OmplBridge,
    _remove_quietly,
    _remove_stale_scenes,
    _straight_plan,
)


class KeyPlanner:
    def __init__(self, backend: str = "ompl", speed_m_s: float = PLANNER_MAX_SPEED_M_S,
                 clearance_m: float = PREGRASP_CLEARANCE_M, planner_python: Optional[str] = None) -> None:
        if backend not in PLANNER_BACKENDS:
            raise ValueError("planner must be one of {}".format(", ".join(PLANNER_BACKENDS)))
        self.backend, self.clearance_m = backend, float(clearance_m)
        self.sidecar: Optional[OmplPlannerSidecar] = None
        self.python: Optional[Path] = None
        if backend == "ompl":
            self.python = discover_planner_python(planner_python)
            if self.python is None:
                raise RuntimeError("OMPL planner Python not found; set OMPL_PLANNER_PYTHON or --planner-python "
                                   "(or use --planner straight)")
            _remove_stale_scenes(time.time())
            self.sidecar = OmplPlannerSidecar(self.python)
            self.planner = ApproachPlanner(_OmplBridge(self.sidecar).plan, "ompl", max_speed_m_s=speed_m_s)
        else:
            self.planner = ApproachPlanner(_straight_plan, "straight", max_speed_m_s=speed_m_s)
        self.scene: Any = None
        self.scene_version = 0
        self.scene_init: Dict[str, Any] = {}
        self.scene_path: Optional[Path] = None
        self.scene_digest: Optional[str] = None
        self.requests = 0

    # ----------------------------------------------------------------- scene
    def bind(self, planner_scene: Any, model_xml: str) -> None:
        """After every new layout: the targets of this model (and the OMPL worker's scene file)."""

        self.cancel("new layout")
        self.drain_events()
        self.scene = planner_scene
        if self.backend == "ompl":
            self._save_scene(planner_scene, model_xml)

    def _save_scene(self, task_scene: Any, model_xml: str) -> None:
        import mujoco

        digest = hashlib.sha1(model_xml.encode("utf-8")).hexdigest()
        if digest == self.scene_digest and self.scene_path is not None and self.scene_path.is_file():
            return  # same compiled model: the worker keeps the scene it has loaded
        self.scene_version += 1
        SCENE_DIR.mkdir(parents=True, exist_ok=True)
        path = SCENE_DIR / "scene_agent_{}_{}.mjb".format(os.getpid(), self.scene_version)
        mujoco.mj_saveModel(task_scene.env.sim.model._model, str(path), None)
        _remove_quietly(self.scene_path)
        self.scene_path, self.scene_digest = path, digest
        self.scene_init = {"model_path": str(path), "arm_qpos_adr": task_scene.arm_qpos_adr,
                           "arm_dof_adr": task_scene.arm_dof_adr, "arm_joint_ids": task_scene.arm_joint_ids,
                           "eef_site": task_scene.eef_site, "robot_geoms": sorted(task_scene.robot_geoms)}

    # ------------------------------------------------------------------ keys
    @property
    def active(self) -> bool:
        return self.planner.active

    def press(self, number: int) -> Tuple[bool, str]:
        """The human entry's ``request_target``: (started, what happened)."""

        scene = self.scene
        assert scene is not None, "bind() first"
        target = scene.by_number(int(number))
        if target is None:
            return False, "no target {} in this task (1-{})".format(number, len(scene.targets))
        held = scene.held()
        if any(t.number == target.number for t in held):
            return False, "target {} {} is in the hand".format(target.number, target.name)
        hand = scene.hand_state(held)
        box = scene.box(target)
        goal_pos = approach_goal(hand, box, self.clearance_m)
        goal_rot = hand.ee_rot.copy()
        obstacles = [scene.box(t) for t in scene.targets if t not in held]
        if self.backend == "straight":
            payload: Dict[str, Any] = {"waypoints": straight_waypoints(hand, goal_pos, obstacles)}
        else:
            data = scene.env.sim.data._data
            payload = {
                "scene": {"version": self.scene_version, "init": dict(self.scene_init)},
                "qpos": np.asarray(data.qpos, dtype=np.float64).tolist(),
                "goal_pos": goal_pos.tolist(), "goal_rot": goal_rot.ravel().tolist(),
                "held": [{"body": t.root_body, "geoms": list(t.geoms)} for t in held],
                "candidates": [[np.asarray(p, dtype=np.float64).tolist() for p in route]
                               for route in cartesian_candidates(hand, goal_pos, obstacles)],
                "time_limit_s": OMPL_TIME_LIMIT_S, "simplify_s": OMPL_SIMPLIFY_S, "seed": self.requests,
            }
        self.requests += 1
        self.planner.start(target, goal_pos, goal_rot, hand, [t.name for t in held], payload)
        return True, "planning -> {} {}".format(target.number, target.name)

    def cancel(self, reason: str) -> bool:
        return self.planner.cancel(reason)

    def tick(self, dt_sim_s: float, ee_pos: np.ndarray, ee_rot: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        return self.planner.tick(dt_sim_s, ee_pos, ee_rot)

    def drain_events(self) -> List[Dict[str, Any]]:
        return self.planner.drain_events()

    def describe(self) -> Dict[str, Any]:
        return {"backend": self.backend, "clearance_m": self.clearance_m, "max_speed_m_s": self.planner.max_speed_m_s,
                "max_angular_speed_rad_s": self.planner.max_angular_speed_rad_s,
                "ompl_time_limit_s": OMPL_TIME_LIMIT_S if self.backend == "ompl" else None,
                "python": str(self.python) if self.python else None,
                "same_as": "wrist_teleop.libero_collect_teleop.run_libero_collect request_target"}

    def close(self) -> None:
        self.cancel("exit")
        if self.sidecar is not None:
            try:
                self.sidecar.close()
            except Exception:
                pass
            self.sidecar = None
        _remove_quietly(self.scene_path)
        self.scene_path = None
