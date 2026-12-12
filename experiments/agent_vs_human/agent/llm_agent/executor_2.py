"""One direction 2 command -> control ticks: the agent's speeds go straight to the arm, nothing in between.

Per tick, while a command runs:
  1. arm: world delta = (move in m/s, turn in rad/s) x 0.05 s, the same form as the human mapper's last step
     (``SixDofMapper``: a world vector times the per-tick scale, its length clamped); the lengths are clamped
     again here to 170 cm/s and 143.2 deg/s (the parser has already scaled faster commands down and said so);
  2. the 20 hand motors take one step toward their goals;
  3. ``PlannerActionComposer.compose(delta, targets)``, the human loop's composer (owner: agent).
No dead zone, smoothing, axis snapping, frame change or ramp: the speed starts with the command and is 0 when it
ends (the composer's release edge stops the arm where it is, as for the human). No planner: the number keys are
gone, so ``NoKeys`` stands in where the loop expects one.

``VelocityArm`` stands in for ``AgentSpaceMouse`` in the loop (``reset`` / ``bind_camera`` / ``describe`` /
``mapper.control_rotation``); its frame is the world frame, whatever camera the window shows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .commands_2 import MAX_MOVE_CM_S, MAX_TURN_DEG_S, Command
from .executor import CommandResult, Tick

MAX_MOVE_M_S = MAX_MOVE_CM_S / 100.0
MAX_TURN_RAD_S = float(np.radians(MAX_TURN_DEG_S))


def _clamp(vector: np.ndarray, limit: float) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    return vector if length <= limit or length == 0.0 else vector * (limit / length)


class _WorldFrame:
    control_rotation = np.eye(3)  # world from control axes: the agent's numbers are world numbers


class VelocityArm:
    """Speeds (cm/s, deg/s, world) -> the per-tick OSC world delta."""

    def __init__(self, config: Any = None, *_unused: Any) -> None:  # the loop passes the SpaceMouse speed scales
        self.mapper = _WorldFrame()

    def reset(self) -> None:
        pass

    def bind_camera(self, env: Any, camera_name: str) -> Dict[str, Any]:
        return {"frame": "world", "note": "direction 2: speeds are given in the world frame; the camera is not used"}

    def delta(self, move_cm_s: Sequence[float], turn_deg_s: Sequence[float], dt_s: float) -> np.ndarray:
        move = _clamp(np.asarray(move_cm_s, dtype=np.float64).reshape(3) / 100.0, MAX_MOVE_M_S)
        turn = _clamp(np.radians(np.asarray(turn_deg_s, dtype=np.float64).reshape(3)), MAX_TURN_RAD_S)
        return np.concatenate([move, turn]) * float(dt_s)

    def describe(self) -> Dict[str, Any]:
        return {"arm": "direction 2: world-frame speeds straight to the composer (no SpaceMouse mapper)",
                "max_move_cm_s": MAX_MOVE_CM_S, "max_turn_deg_s": MAX_TURN_DEG_S,
                "per_tick": "delta = speed x control timestep (metres, axis-angle radians, world frame)",
                "turn_centre": "the OSC control site (the palm point, fixed to the flange mount)",
                "left_out": ["dead zone", "smoothing", "dominant-axis coupling", "axis snap", "camera frame", "ramp"]}


class NoKeys:
    """Where the loop expects the number-key planner: there is none in direction 2."""

    backend = "none"
    active = False

    def __init__(self, *_unused: Any, **_unused_kw: Any) -> None:
        pass

    def bind(self, planner_scene: Any, model_xml: str) -> None:
        pass

    def cancel(self, reason: str) -> bool:
        return False

    def tick(self, dt_sim_s: float, ee_pos: np.ndarray, ee_rot: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        return None

    def drain_events(self) -> List[Dict[str, Any]]:
        return []

    def describe(self) -> Dict[str, Any]:
        return {"backend": "none", "note": "direction 2 has no number keys and no planner"}

    def close(self) -> None:
        pass


class VelocityRunner:
    """``begin(command)``, then per tick ``control()`` -> ``env.step`` -> ``after_step()`` while ``busy``."""

    def __init__(self, composer: Any, arm: VelocityArm, keys: Any, hand: Any, dt_s: float) -> None:
        self.composer, self.arm, self.hand = composer, arm, hand
        self.dt = float(dt_s)
        self.command: Optional[Command] = None
        self.index = 0
        self.result: Optional[CommandResult] = None
        self.ticks = 0
        self.events: List[Dict[str, Any]] = []
        self._notes: List[str] = []

    @property
    def busy(self) -> bool:
        return self.command is not None and self.result is None

    def begin(self, command: Command, index: int) -> None:
        self.command, self.index, self.result, self.ticks = command, int(index), None, 0
        self._notes = []
        if command.kind == "done":
            self._finish("ok", "")
            return
        hand = getattr(command, "hand", None)
        if hand:
            self._notes += self.hand.apply(hand, command.duration_s)

    def control(self) -> Tick:
        command = self.command
        if self.busy and command is not None:
            delta = self.arm.delta(getattr(command, "move", (0.0, 0.0, 0.0)), getattr(command, "turn", (0.0, 0.0, 0.0)),
                                   self.dt)
        else:
            delta = np.zeros(6)
        self.hand.step(self.dt)
        targets = self.hand.joint_targets()
        action = self.composer.compose(delta, targets)
        return Tick(action, "agent", np.zeros(6), delta, targets)

    def after_step(self) -> List[Dict[str, Any]]:
        if not self.busy:
            return []
        self.ticks += 1
        command = self.command
        assert command is not None
        if self.ticks >= command.ticks:
            self._finish("ok", "")
        return []

    def stop(self, reason: str) -> None:
        if self.busy:
            self._finish("stopped", reason, stops=True)

    def _finish(self, status: str, detail: str, stops: bool = False) -> None:
        assert self.command is not None
        self.result = CommandResult(self.index, self.command.text(), status, detail, self.ticks, stops,
                                    list(self._notes))
