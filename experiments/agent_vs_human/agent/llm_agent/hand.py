"""Direction 1A hand: the agent sets the 18 Shadow finger motors itself; the 2 wrist actuators stay at 0.

Each motor has an English name and an agent-side value: bends 0..1 (0 straight,
1 fully bent; the model's small back-bend is not offered), sideways / turning
motors -1..1. ``FingerMotors`` turns the agent's values into the 20 Shadow
actuator targets in radians (``SHADOW_ACTUATOR_NAMES`` order, the same targets
the human entry's camera hand gives ``PlannerActionComposer.compose``). The
wrist pair stays 0 as in the human entry (``shadow_targets_from_dex``).

A command names only the motors that change; the others keep their value. A
changed motor moves at constant speed from where it is to the new value over
the command's duration, never faster than ``MAX_UNITS_PER_S`` (straight to
fully bent in ``FULL_BEND_S`` = 0.4 s; fixed 2026-11-27: in the 11-07/08 real
webcam runs the operator's fastest full finger closes through the camera
pipeline took about 0.35-0.5 s).
A motor that cannot arrive within the duration keeps going at the top speed
during the next commands (and replies) until it gets there.

Ranges from ``assets/shadow_hand/right_hand.xml`` (actuator ``ctrlrange``).
Signs checked 2026-11-27 in the simulator, forward mount (one motor at a time,
fingertips measured in the hand frame): the four spread motors are flipped
where needed so that +1 always turns the finger toward the thumb side.

The hand interface is one class with ``parse`` / ``apply`` / ``step`` /
``joint_targets`` / ``state``: direction 1B replaces it with fixed finger
knobs mapped to the same 20 targets, without touching the arm or the loop.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

FULL_BEND_S = 0.4  # straight -> fully bent at the top speed (fixed 2026-11-27, see above)
MAX_UNITS_PER_S = 1.0 / FULL_BEND_S
ACTUATORS = 20  # Shadow actuators: WRJ2 WRJ1 | THJ5..THJ1 | FFJ4 FFJ3 FFJ0 | MFJ.. | RFJ.. | LFJ5 LFJ4 LFJ3 LFJ0
WRIST_INDICES = (0, 1)


@dataclass(frozen=True)
class Motor:
    name: str
    actuator: int  # index in the 20 Shadow actuator targets
    joint: str  # Shadow name, for the log
    radians: float  # radians at agent value 1 (bends) or +1 (signed); symmetric for signed motors
    signed: bool  # -1..1 (sideways / turning) or 0..1 (bending)
    sign: float  # agent +1 -> this sign on the actuator
    what: str  # one line of the manual (filled from the simulator check)

    @property
    def low(self) -> float:
        return -1.0 if self.signed else 0.0

    @property
    def high(self) -> float:
        return 1.0

    def to_radians(self, value: float) -> float:
        return self.sign * float(value) * self.radians

    def degrees(self) -> str:
        top = math.degrees(self.radians)
        return "-{0:.0f}..+{0:.0f} deg".format(top) if self.signed else "0..{:.0f} deg".format(top)


MOTORS: Tuple[Motor, ...] = (
    Motor("thumb_rotate", 2, "THJ5", 1.0472, True, 1.0,
          "with the thumb swung down: + turns it across under the palm toward the index and middle fingers, "
          "- turns it out toward the wrist (little effect while the thumb is not swung)"),
    Motor("thumb_swing", 3, "THJ4", 1.22173, False, 1.0,
          "swings the whole thumb from beside the palm, in the palm's plane (0), down under the palm (1)"),
    Motor("thumb_hub", 4, "THJ3", 0.20944, True, 1.0, "small: + moves the thumb tip a little further from the palm and inward"),
    Motor("thumb_mid_bend", 5, "THJ2", 0.698132, True, 1.0, "+ bends the thumb's middle joint toward the fingers, - away from them"),
    Motor("thumb_tip_bend", 6, "THJ1", 1.5708, False, 1.0, "curls the thumb tip toward the fingers and the palm"),
    Motor("index_spread", 7, "FFJ4", 0.349066, True, -1.0, "+ toward the thumb side, - toward the little finger"),
    Motor("index_base_bend", 8, "FFJ3", 1.5708, False, 1.0, "bends the index finger at its root toward the palm"),
    Motor("index_tip_bend", 9, "FFJ0", 3.1415, False, 1.0, "curls the index finger's two outer joints together toward the palm (1 = each 90 deg)"),
    Motor("middle_spread", 10, "MFJ4", 0.349066, True, -1.0, "+ toward the thumb side, - toward the little finger"),
    Motor("middle_base_bend", 11, "MFJ3", 1.5708, False, 1.0, "bends the middle finger at its root toward the palm"),
    Motor("middle_tip_bend", 12, "MFJ0", 3.1415, False, 1.0, "curls the middle finger's two outer joints together toward the palm (1 = each 90 deg)"),
    Motor("ring_spread", 13, "RFJ4", 0.349066, True, 1.0, "+ toward the thumb side, - toward the little finger"),
    Motor("ring_base_bend", 14, "RFJ3", 1.5708, False, 1.0, "bends the ring finger at its root toward the palm"),
    Motor("ring_tip_bend", 15, "RFJ0", 3.1415, False, 1.0, "curls the ring finger's two outer joints together toward the palm (1 = each 90 deg)"),
    Motor("little_cup", 16, "LFJ5", 0.785398, False, 1.0,
          "rolls the little finger's palm bone toward the palm and the thumb (cups the palm)"),
    Motor("little_spread", 17, "LFJ4", 0.349066, True, 1.0, "+ toward the thumb side, - toward the little finger"),
    Motor("little_base_bend", 18, "LFJ3", 1.5708, False, 1.0, "bends the little finger at its root toward the palm"),
    Motor("little_tip_bend", 19, "LFJ0", 3.1415, False, 1.0, "curls the little finger's two outer joints together toward the palm (1 = each 90 deg)"),
)
MOTOR_NAMES = tuple(motor.name for motor in MOTORS)
MOTOR_BY_NAME = {motor.name: motor for motor in MOTORS}
assert len(MOTORS) == 18 and sorted(m.actuator for m in MOTORS) == list(range(2, ACTUATORS))


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class FingerMotors:
    """The 1A hand interface: 18 named motors, linear moves with a speed limit, 20 Shadow targets out."""

    kind = "1A: 18 finger motors"

    def __init__(self, max_units_per_s: float = MAX_UNITS_PER_S) -> None:
        self.max_rate = float(max_units_per_s)
        self.values = np.zeros(len(MOTORS))  # the targets the hand is given now (agent units)
        self.goals = np.zeros(len(MOTORS))
        self.rates = np.zeros(len(MOTORS))  # units per second toward the goal

    # --------------------------------------------------------------- parsing
    @staticmethod
    def parse(payload: Any, index: int, problems: List[str]) -> Optional[Dict[str, float]]:
        """``{"index_base_bend": 0.8, ...}`` -> checked values (clipped to the range, unknown names dropped)."""

        if not isinstance(payload, Mapping):
            problems.append('command {}: "hand" must be an object of motor: value, ignored'.format(index))
            return None
        out: Dict[str, float] = {}
        for name, raw in payload.items():
            motor = MOTOR_BY_NAME.get(str(name).strip())
            if motor is None:
                problems.append("command {}: unknown hand motor {!r}, ignored".format(index, name))
                continue
            value = _number(raw)
            if value is None:
                problems.append("command {}: {} needs a number, ignored".format(index, motor.name))
                continue
            clipped = min(max(value, motor.low), motor.high)
            if clipped != value:
                problems.append("command {}: {} {:g} is outside {:g}..{:g}, used {:g}".format(
                    index, motor.name, value, motor.low, motor.high, clipped))
            out[motor.name] = clipped
        return out

    # ---------------------------------------------------------------- motion
    def apply(self, changes: Mapping[str, float], duration_s: Optional[float]) -> List[str]:
        """New goals for the named motors, reached at constant speed over ``duration_s`` (None: top speed)."""

        notes: List[str] = []
        for name, value in changes.items():
            i = MOTOR_NAMES.index(name)
            motor = MOTORS[i]
            goal = min(max(float(value), motor.low), motor.high)
            distance = abs(goal - self.values[i])
            rate = self.max_rate if not duration_s or duration_s <= 0.0 else distance / float(duration_s)
            if rate > self.max_rate + 1e-9:
                rate = self.max_rate
                notes.append("{} needs {:.2f} s at the top speed".format(name, distance / self.max_rate))
            self.goals[i] = goal
            self.rates[i] = rate if distance > 0.0 else 0.0
        return notes

    def step(self, dt_s: float) -> None:
        gap = self.goals - self.values
        move = np.clip(gap, -self.rates * float(dt_s), self.rates * float(dt_s))
        # a step that would end within float noise of the goal lands on it
        self.values = np.where(np.abs(gap - move) < 1e-9, self.goals, self.values + move)

    @property
    def moving(self) -> bool:
        return bool(np.any(np.abs(self.goals - self.values) > 1e-9))

    def joint_targets(self) -> np.ndarray:
        """The 20 Shadow actuator targets (radians; tendon J0 = J1 + J2); wrist 0."""

        targets = np.zeros(ACTUATORS)
        for i, motor in enumerate(MOTORS):
            targets[motor.actuator] = motor.to_radians(self.values[i])
        return targets

    # ------------------------------------------------------------- feedback
    def state(self) -> Dict[str, float]:
        return {motor.name: round(float(self.values[i]), 2) for i, motor in enumerate(MOTORS)}

    def pending(self) -> Dict[str, float]:
        """Motors still on their way (name -> goal)."""
        return {motor.name: round(float(self.goals[i]), 2) for i, motor in enumerate(MOTORS)
                if abs(self.goals[i] - self.values[i]) > 1e-9}

    def describe(self) -> Dict[str, Any]:
        return {"interface": self.kind, "max_units_per_s": self.max_rate, "full_bend_s": 1.0 / self.max_rate,
                "wrist": "fixed at 0 (as the human entry)",
                "motors": [{"name": m.name, "joint": m.joint, "range": [m.low, m.high], "radians_at_1": m.radians,
                            "sign": m.sign} for m in MOTORS]}
