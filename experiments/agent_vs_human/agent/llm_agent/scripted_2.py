"""A rule-based stand-in for the model in direction 2: same messages in, move / turn / hand commands out, no tokens.

Only for offline tests of the direction 2 pipeline (parser, runner, the 20-motor hand, recorder, saving, CSV). Like
the 1A stand-in it reads the snapshot (and may use what the model never gets: which object is held), and its hand
values (1A's pinch values; the wrist stays straight) live here only. With no planner it moves in straight
world-frame segments, one step per reply:

1. pinch-ready fingers; up to a safe height, across above the object, down to just above it;
2. move until the pinch point is at the object's centre, ``max(bottom + 1.2, top - 3)`` cm high (as 1A);
3. close slowly, lift to the safe height;
4. across until the held object is over the target, down until its bottom is 2 cm above the target's top
   (1 cm for "on");
5. open, move up, done.
A pick that did not hold the object (or a release that did not meet the goal) goes back to step 1, at most
``MAX_PICK_TRIES`` times.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .claude_cli import Reply
from .commands import DURATION_RANGE_S, TICK_S
from .scene import Snapshot
from .scripted import MAX_ALIGN_REPLIES, MAX_PICK_TRIES, PINCH, PINCH_READY, TOLERANCE_XY_CM, TOLERANCE_Z_CM, \
    destination

TRAVEL_M_S = 0.20
DESCEND_M_S = 0.12
ALIGN_M_S = (0.04, 0.10)  # within 3 cm / farther
SAFE_ABOVE_M = 0.05  # the lowest fingertip (or the held object's bottom) this far above the highest top on the way
LAG_S = 0.07  # the arm trails the command by about this much at a steady speed (measured 2026-11-28)
CARRY_ABOVE_M = {"in": 0.02, "on": 0.01}


def move_commands(move_m: Sequence[float], speed_m_s: float) -> List[Dict[str, Any]]:
    """Commands that move the palm point by ``move_m`` (world) at about ``speed_m_s`` (several if longer than 2 s)."""

    move = np.asarray(move_m, dtype=np.float64)
    distance = float(np.linalg.norm(move))
    if distance < 1e-4:
        return []
    low, high = DURATION_RANGE_S
    total = distance / speed_m_s + LAG_S
    if total < low:  # too short for the shortest command: slower
        total = low
    speed = distance / max(total - LAG_S, 1e-3)
    velocity_cm = [round(float(v), 2) for v in 100.0 * speed * move / distance]
    min_ticks, max_ticks = int(round(low / TICK_S)), int(round(high / TICK_S))
    left = max(min_ticks, int(round(total / TICK_S)))
    out: List[Dict[str, Any]] = []
    while left > 0:
        ticks = min(max_ticks, left)
        if 0 < left - ticks < min_ticks:  # keep the last piece at least the shortest duration
            ticks = left - min_ticks
        out.append({"move": velocity_cm, "duration": round(ticks * TICK_S, 2)})
        left -= ticks
    return out


class ScriptedFullAgent:
    name = "scripted"
    uses_images = False

    def __init__(self, *_unused: Any) -> None:  # the entry passes the SpaceMouse axis inversion (not used here)
        self.phase = "approach"
        self.tries = 0
        self.align_replies = 0

    def describe(self) -> Dict[str, Any]:
        return {"backend": "scripted", "model": "scripted", "hand": "20 motors (2)",
                "rule": "straight moves above the object, to the pinch point, pinch, lift, across, down, open"}

    def close(self) -> None:
        pass

    def ask(self, text: str, snapshot: Optional[Snapshot] = None, images: Any = None) -> Reply:
        assert snapshot is not None, "the scripted agent reads the snapshot"
        plan, commands = self._plan(snapshot)
        return Reply(text=json.dumps({"plan": plan, "commands": commands}), model="scripted")

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def pinch_point(snap: Snapshot) -> np.ndarray:
        return 0.5 * (snap.tips["th"] + 0.5 * (snap.tips["ff"] + snap.tips["mf"]))

    @staticmethod
    def lowest_tip(snap: Snapshot) -> float:
        return min(float(tip[2]) for tip in snap.tips.values())

    @staticmethod
    def safe_z(snap: Snapshot, skip: Sequence[str] = ()) -> float:
        tops = [float(o.upper[2]) for o in snap.objects
                if o.name not in skip and o.upper[2] - snap.surface_z < 0.5 and o.upper[2] > snap.surface_z - 0.05]
        return (max(tops) if tops else snap.surface_z) + SAFE_ABOVE_M

    def _travel(self, snap: Snapshot, horizontal_m: np.ndarray, lowest_z: float, safe_z: float,
                final_drop_m: float) -> List[Dict[str, Any]]:
        """Up so that ``lowest_z`` clears ``safe_z``, across by ``horizontal_m``, then down by ``final_drop_m``."""
        commands: List[Dict[str, Any]] = []
        up = max(0.0, safe_z - lowest_z)
        commands += move_commands([0.0, 0.0, up], DESCEND_M_S)
        commands += move_commands([float(horizontal_m[0]), float(horizontal_m[1]), 0.0], TRAVEL_M_S)
        if final_drop_m > 0:
            commands += move_commands([0.0, 0.0, -final_drop_m], DESCEND_M_S)
        return commands

    # ---------------------------------------------------------------- plan
    def _plan(self, snap: Snapshot) -> Tuple[str, List[Dict[str, Any]]]:
        state = snap.goal_states[0]
        relation = str(state[0]).lower()
        obj = snap.obj(str(state[1]))
        dest = destination(str(state[2]), snap) if len(state) > 2 else None
        if obj is None or dest is None:
            return "goal objects not found", [{"done": True}]
        holding = obj.name in snap.held
        if self.phase == "released":
            if all(snap.goal_status):
                return "placed; waiting for the check", [{"done": True}]
            self.phase = "approach"
        if self.phase in ("lifted", "carried") and not holding:
            self.phase = "approach"
        if self.phase == "approach":
            self.tries += 1
            if self.tries > MAX_PICK_TRIES:
                return "giving up after {} tries".format(MAX_PICK_TRIES), [{"done": True}]
            self.phase, self.align_replies = "align", 0
            point = self.pinch_point(snap)
            above = np.array([obj.center[0], obj.center[1]]) - point[:2]
            lowest = self.lowest_tip(snap)
            safe = self.safe_z(snap)
            # down until the lowest fingertip is 2 cm above the object's top, as 1A's planner (the align step
            # finishes it)
            drop = max(0.0, max(lowest, safe) - (obj.upper[2] + 0.02))
            return "pinch-ready, over {}".format(obj.name), (
                [{"hand": PINCH_READY, "duration": 0.4}] + self._travel(snap, above, lowest, safe, drop))
        if self.phase == "align":
            centre = obj.center
            bottom, top = 100.0 * (obj.lower[2] - snap.surface_z), 100.0 * (obj.upper[2] - snap.surface_z)
            goal = snap.world([100.0 * centre[0], 100.0 * centre[1], max(bottom + 1.2, top - 3.0)])
            point = self.pinch_point(snap)
            error_cm = 100.0 * (goal - point)
            close = np.linalg.norm(error_cm[:2]) < TOLERANCE_XY_CM and abs(error_cm[2]) < TOLERANCE_Z_CM
            self.align_replies += 1
            if not close and self.align_replies <= MAX_ALIGN_REPLIES:
                speed = ALIGN_M_S[0] if np.linalg.norm(error_cm) < 3.0 else ALIGN_M_S[1]
                return "move the pinch point to {} ({:.1f} cm off)".format(obj.name, np.linalg.norm(error_cm)), \
                    move_commands(goal - point, speed) or [{"hand": PINCH_READY, "duration": 0.2}]
            self.phase = "lifted"
            lift = max(0.0, self.safe_z(snap, skip=(obj.name,)) - obj.lower[2])
            return "pinch {} and lift".format(obj.name), (
                [{"hand": PINCH, "duration": 0.8}] + move_commands([0.0, 0.0, lift], DESCEND_M_S))
        if self.phase == "lifted":
            self.phase = "carried"
            across = np.array([dest.center[0] - obj.center[0], dest.center[1] - obj.center[1]])
            safe = self.safe_z(snap, skip=(obj.name,))
            goal_bottom = dest.upper[2] + CARRY_ABOVE_M.get(relation, 0.02)
            drop = max(0.0, max(obj.lower[2], safe) - goal_bottom)
            return "carry {} over {}".format(obj.name, dest.name), self._travel(snap, across, obj.lower[2], safe, drop)
        self.phase = "released"
        return "release {} over {}".format(obj.name, dest.name), (
            [{"hand": PINCH_READY, "duration": 0.4}] + move_commands([0.0, 0.0, 0.06], DESCEND_M_S) + [{"done": True}])
