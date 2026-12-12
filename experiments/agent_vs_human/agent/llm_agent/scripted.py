"""A rule-based stand-in for the model (direction 1A): same messages in, same JSON commands out, no tokens.

Only for offline tests of the whole pipeline (window, planner keys, mapper,
finger motors, saving, CSV). It reads the snapshot instead of the images and
text, and may use what the model never gets (which object is held, the
SpaceMouse's control frame). Its hand values live here only; the model is
given no hand shapes. Rule, one step per reply:

1. pinch-ready fingers (thumb under the palm, index / middle bent at the
   root), then the number key of the object: the planner brings the hand
   above it;
2. SpaceMouse moves (the inverse of the mapper's frame and dead zone) until
   the pinch point (between the thumb tip and the index / middle tips) is at
   the object's centre, ``max(bottom + 1.2, top - 3)`` cm high;
3. close slowly, lift with the SpaceMouse;
4. the number key of the target: the planner carries the object above it;
5. lower a little for "on", open, move up, done.
A pick that did not hold the object (or a release that did not meet the
goal) goes back to step 1, at most ``MAX_PICK_TRIES`` times. Its demos are
written with the operator ``scripted``, by default to a separate folder.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .claude_cli import Reply
from .commands import DURATION_RANGE_S
from .scene import CONTAIN_SUFFIX, ObjectBox, Snapshot

OPEN: Dict[str, float] = {name: 0.0 for name in (
    "thumb_rotate", "thumb_swing", "thumb_hub", "thumb_mid_bend", "thumb_tip_bend", "index_base_bend",
    "index_tip_bend", "middle_base_bend", "middle_tip_bend")}
PINCH_READY = dict(OPEN, thumb_swing=0.98, thumb_mid_bend=-0.57, index_base_bend=0.51, middle_base_bend=0.51)
PINCH = dict(OPEN, thumb_rotate=0.48, thumb_swing=0.98, thumb_mid_bend=0.14, thumb_tip_bend=0.06,
             index_base_bend=0.8, index_tip_bend=0.25, middle_base_bend=0.8, middle_tip_bend=0.25)
FULL_SPEED_M_S = 0.18  # one SpaceMouse number at 1 (the mapper at the entry's speed scale)
DEADZONE = 0.08
RAMP_S = 0.15  # the mapper's smoothing delays the start by about this much
TOLERANCE_XY_CM = 0.6
TOLERANCE_Z_CM = 0.6
MAX_ALIGN_REPLIES = 6
MAX_PICK_TRIES = 3
LIFT = 0.6  # SpaceMouse n3 (up = negative) and duration for the lift
LIFT_S = 0.8
ON_LOWER_CM = 1.0


def destination(region: str, snap: Snapshot) -> Optional[ObjectBox]:
    """The object a goal region belongs to (``basket_1_contain_region`` -> ``basket_1``), or that object itself."""

    name = region[:-len(CONTAIN_SUFFIX)] if region.endswith(CONTAIN_SUFFIX) else region
    found = snap.obj(name)
    if found is not None:
        return found
    matches = [o for o in snap.objects if region.startswith(o.name)]
    return max(matches, key=lambda o: len(o.name)) if matches else None


def spacemouse_for(move_m: np.ndarray, speed_m_s: float, control_rotation: np.ndarray,
                   inversion: Sequence[float]) -> Tuple[List[float], float]:
    """Six SpaceMouse numbers and a duration that move the hand by ``move_m`` (world) at about ``speed_m_s``."""

    distance = float(np.linalg.norm(move_m))
    if distance < 1e-6:
        return [0.0] * 6, DURATION_RANGE_S[0]
    control = np.asarray(control_rotation, dtype=np.float64).T @ (np.asarray(move_m, dtype=np.float64) / distance)
    level = min(1.0, speed_m_s / FULL_SPEED_M_S)
    numbers = []
    for axis in range(3):
        part = control[axis] * level
        reading = np.sign(part) * (DEADZONE + (1.0 - DEADZONE) * abs(part)) if abs(part) > 1e-6 else 0.0
        numbers.append(round(float(reading * inversion[axis]), 3))
    duration = min(max(distance / speed_m_s + RAMP_S, DURATION_RANGE_S[0]), DURATION_RANGE_S[1])
    return numbers + [0.0, 0.0, 0.0], round(duration, 2)


class ScriptedAgent:
    name = "scripted"
    uses_images = False

    def __init__(self, axis_inversion: Sequence[float] = (1, -1, -1, 1, -1, -1)) -> None:
        self.inversion = [float(v) for v in axis_inversion]
        self.phase = "approach"
        self.tries = 0
        self.align_replies = 0

    def describe(self) -> Dict[str, Any]:
        return {"backend": "scripted", "model": "scripted",
                "rule": "key to the object, SpaceMouse to the pinch point, pinch, lift, key to the target, open"}

    def close(self) -> None:
        pass

    def ask(self, text: str, snapshot: Optional[Snapshot] = None, images: Any = None) -> Reply:
        assert snapshot is not None, "the scripted agent reads the snapshot"
        plan, commands = self._plan(snapshot)
        return Reply(text=json.dumps({"plan": plan, "commands": commands}), model="scripted")

    # ---------------------------------------------------------------- plan
    @staticmethod
    def pinch_point(snap: Snapshot) -> np.ndarray:
        return 0.5 * (snap.tips["th"] + 0.5 * (snap.tips["ff"] + snap.tips["mf"]))

    def _move(self, snap: Snapshot, goal_world: np.ndarray, point_world: np.ndarray, speed: float) -> Dict[str, Any]:
        numbers, duration = spacemouse_for(goal_world - point_world, speed, snap.control_rotation, self.inversion)
        return {"spacemouse": numbers, "duration": duration}

    def _plan(self, snap: Snapshot) -> Tuple[str, List[Dict[str, Any]]]:
        state = snap.goal_states[0]
        relation = str(state[0]).lower()
        obj = snap.obj(str(state[1]))
        dest = destination(str(state[2]), snap) if len(state) > 2 else None
        if obj is None or dest is None or obj.key is None or dest.key is None:
            return "goal objects not found", [{"done": True}]
        holding = obj.name in snap.held
        if self.phase == "released":
            if all(snap.goal_status):
                return "placed; waiting for the check", [{"done": True}]
            self.phase = "approach"
        if self.phase in ("lifted", "carried") and not holding:
            self.phase = "approach"  # lost it: pick again
        if self.phase == "approach":
            self.tries += 1
            if self.tries > MAX_PICK_TRIES:
                return "giving up after {} tries".format(MAX_PICK_TRIES), [{"done": True}]
            self.phase, self.align_replies = "align", 0
            return "pinch-ready, planner to {}".format(obj.name), [
                {"spacemouse": [0] * 6, "hand": PINCH_READY, "duration": 0.4}, {"key": obj.key}]
        if self.phase == "align":
            centre = obj.center
            bottom, top = 100.0 * (obj.lower[2] - snap.surface_z), 100.0 * (obj.upper[2] - snap.surface_z)
            goal = snap.world([100.0 * centre[0], 100.0 * centre[1], max(bottom + 1.2, top - 3.0)])
            point = self.pinch_point(snap)
            error_cm = 100.0 * (goal - point)
            close = np.linalg.norm(error_cm[:2]) < TOLERANCE_XY_CM and abs(error_cm[2]) < TOLERANCE_Z_CM
            self.align_replies += 1
            if not close and self.align_replies <= MAX_ALIGN_REPLIES:
                speed = 0.04 if np.linalg.norm(error_cm) < 3.0 else 0.10
                return "move the pinch point to {} ({:.1f} cm off)".format(obj.name, np.linalg.norm(error_cm)), [
                    self._move(snap, goal, point, speed)]
            self.phase = "lifted"
            return "pinch {} and lift".format(obj.name), [
                {"spacemouse": [0] * 6, "hand": PINCH, "duration": 0.8},
                {"spacemouse": [0, 0, -LIFT, 0, 0, 0], "duration": LIFT_S}]
        if self.phase == "lifted":
            self.phase = "carried"
            return "carry {} above {}".format(obj.name, dest.name), [{"key": dest.key}]
        # carried: lower for "on", open, up
        commands: List[Dict[str, Any]] = []
        if relation == "on":
            commands.append(self._move(snap, snap.palm - np.array([0.0, 0.0, ON_LOWER_CM / 100.0]), snap.palm, 0.04))
        commands += [{"spacemouse": [0] * 6, "hand": PINCH_READY, "duration": 0.4},
                     {"spacemouse": [0, 0, -0.5, 0, 0, 0], "duration": 0.5}, {"done": True}]
        self.phase = "released"
        return "release {} over {}".format(obj.name, dest.name), commands
