"""Direction 2 hand: all 20 Shadow motors, the 18 finger motors of 1A plus the 2 wrist motors.

The 18 finger motors are 1A's (``hand.MOTORS``: same names, ranges, signs). The
two wrist motors are new; their ranges are the actuator ``ctrlrange`` of
``assets/shadow_hand/right_hand.xml`` (WRJ2 -30..+10 deg, WRJ1 -40..+28 deg),
which are not symmetric, so the agent value maps each side on its own:
0 = straight, +1 = the + end, -1 = the - end, in proportion in between.

Top speed (11-28 update, the Shadow Dexterous Hand E spec: full-range joint
movement at 1.0 Hz typical, so one way in 0.5 s): every one of the 20 motors goes
from one end of its own range to the other in ``FULL_RANGE_S`` = 0.5 s - a bend
(0..1) at 2 units/s, a sideways, turning or wrist motor (-1..1) at 4 units/s. 1A
and 1B keep their own rate (straight to fully bent in 0.4 s, ``hand.FULL_BEND_S``);
the first direction 2 version (fingers as 1A, wrist end to end in 0.4 s) was
replaced the same day.

Directions checked 2026-11-28 in the simulator (forward mount, libero_object,
palm down, fingers +x, thumb +y; the arm's control site is on the flange mount
(rigid TCP), so it does not move when the wrist moves):
  WRJ2 + (wrist_side +1): the hand turns about the back-of-hand / palm axis toward the thumb side (fingers to +y);
  WRJ1 + (wrist_flex +1): the hand bends toward the palm side (fingertips down, 6.5 cm at +28 deg).

Same interface as ``hand.FingerMotors`` (``parse`` / ``apply`` / ``step`` /
``joint_targets`` / ``state`` / ``pending`` / ``describe``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .hand import ACTUATORS, MOTORS, WRIST_INDICES

FULL_RANGE_S = 0.5  # one end of any motor's range to the other at the top speed (Shadow: 1.0 Hz full range)


@dataclass(frozen=True)
class WristMotor:
    name: str
    actuator: int
    joint: str
    low_rad: float  # the actuator's ctrlrange
    high_rad: float
    what: str
    signed: bool = True

    @property
    def low(self) -> float:
        return -1.0

    @property
    def high(self) -> float:
        return 1.0

    def to_radians(self, value: float) -> float:
        value = float(value)
        return value * self.high_rad if value >= 0.0 else -value * self.low_rad

    def degrees(self) -> str:
        return "-1 = {:.0f} deg, +1 = +{:.0f} deg".format(math.degrees(self.low_rad), math.degrees(self.high_rad))


WRIST_MOTORS: Tuple[WristMotor, ...] = (
    WristMotor("wrist_side", 0, "WRJ2", -0.523599, 0.174533,
               "turns the whole hand sideways, about the axis through the back of the hand and the palm: + toward "
               "the thumb side, - toward the little-finger side"),
    WristMotor("wrist_flex", 1, "WRJ1", -0.698132, 0.488692,
               "bends the whole hand at the wrist: + toward the palm side, - toward the back of the hand"),
)
ALL_MOTORS: Tuple[Any, ...] = tuple(MOTORS) + WRIST_MOTORS  # the 1A finger motors first, in 1A's order
ALL_NAMES = tuple(motor.name for motor in ALL_MOTORS)
ALL_BY_NAME = {motor.name: motor for motor in ALL_MOTORS}
RATES = np.array([(motor.high - motor.low) / FULL_RANGE_S for motor in ALL_MOTORS])  # agent units per second
assert len(ALL_MOTORS) == ACTUATORS and sorted(m.actuator for m in ALL_MOTORS) == list(range(ACTUATORS))
assert tuple(m.actuator for m in WRIST_MOTORS) == WRIST_INDICES


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def manual_line(motor: Any) -> str:
    """One line of the HAND manual (the 1A form for the finger motors)."""

    if isinstance(motor, WristMotor):
        return "- {} (-1..1, {}; 0 straight): {}".format(motor.name, motor.degrees(), motor.what)
    scale = "-1..1" if motor.signed else "0..1"
    return "- {} ({}, {}): {}".format(motor.name, scale, motor.degrees(), motor.what)


class FullHand:
    """The direction 2 hand interface: 20 named motors, linear moves with a speed limit, 20 Shadow targets out."""

    kind = "2: 20 hand motors (18 finger + 2 wrist)"

    def __init__(self) -> None:
        self.max_rates = RATES.copy()
        self.values = np.zeros(len(ALL_MOTORS))
        self.goals = np.zeros(len(ALL_MOTORS))
        self.rates = np.zeros(len(ALL_MOTORS))

    @staticmethod
    def parse(payload: Any, index: int, problems: List[str]) -> Optional[Dict[str, float]]:
        """``{"index_base_bend": 0.8, "wrist_flex": -0.2}`` -> checked values (clipped, unknown names dropped)."""

        if not isinstance(payload, Mapping):
            problems.append('command {}: "hand" must be an object of motor: value, ignored'.format(index))
            return None
        out: Dict[str, float] = {}
        for name, raw in payload.items():
            motor = ALL_BY_NAME.get(str(name).strip())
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

    def apply(self, changes: Mapping[str, float], duration_s: Optional[float]) -> List[str]:
        """New goals for the named motors, reached at constant speed over ``duration_s`` (None: top speed)."""

        notes: List[str] = []
        for name, value in changes.items():
            i = ALL_NAMES.index(name)
            motor = ALL_MOTORS[i]
            goal = min(max(float(value), motor.low), motor.high)
            distance = abs(goal - self.values[i])
            top = float(self.max_rates[i])
            rate = top if not duration_s or duration_s <= 0.0 else distance / float(duration_s)
            if rate > top + 1e-9:
                rate = top
                notes.append("{} needs {:.2f} s at the top speed".format(name, distance / top))
            self.goals[i] = goal
            self.rates[i] = rate if distance > 0.0 else 0.0
        return notes

    def step(self, dt_s: float) -> None:
        gap = self.goals - self.values
        move = np.clip(gap, -self.rates * float(dt_s), self.rates * float(dt_s))
        self.values = np.where(np.abs(gap - move) < 1e-9, self.goals, self.values + move)

    @property
    def moving(self) -> bool:
        return bool(np.any(np.abs(self.goals - self.values) > 1e-9))

    def joint_targets(self) -> np.ndarray:
        """The 20 Shadow actuator targets (radians; tendon J0 = J1 + J2), wrist included."""

        targets = np.zeros(ACTUATORS)
        for i, motor in enumerate(ALL_MOTORS):
            targets[motor.actuator] = motor.to_radians(self.values[i])
        return targets

    def state(self) -> Dict[str, float]:
        return {motor.name: round(float(self.values[i]), 2) for i, motor in enumerate(ALL_MOTORS)}

    def pending(self) -> Dict[str, float]:
        return {motor.name: round(float(self.goals[i]), 2) for i, motor in enumerate(ALL_MOTORS)
                if abs(self.goals[i] - self.values[i]) > 1e-9}

    def describe(self) -> Dict[str, Any]:
        return {"interface": self.kind, "full_range_s": FULL_RANGE_S,
                "max_units_per_s": {m.name: float(r) for m, r in zip(ALL_MOTORS, self.max_rates)},
                "wrist": "free: wrist_side (WRJ2), wrist_flex (WRJ1)",
                "motors": [{"name": m.name, "joint": m.joint, "range": [m.low, m.high],
                            "radians_at_1": getattr(m, "radians", None), "sign": getattr(m, "sign", None),
                            "radians_at_-1_and_+1": [m.low_rad, m.high_rad] if isinstance(m, WristMotor) else None}
                           for m in ALL_MOTORS]}
