"""Direction 1B hand: the agent turns 7 finger knobs; fixed, hand-written proportions turn them into the 18 finger
motors of direction 1A.

Decided with the user on 2026-11-27: one knob per finger (the thumb has two, oppose and bend) plus one spread
knob; the proportions are written by hand, not fitted; the agent sees only the knob values (and, as in 1A, the
fingertips and the lines under the hand). Everything else is the 1A hand: the same 20 Shadow targets out
(``hand.MOTORS`` turns motor values into radians), the wrist fixed at 0, the same top speed (a knob goes 0 -> 1 in
``FULL_BEND_S`` = 0.4 s). Every proportion is at most 1, so no motor moves faster than in 1A.

The knobs (knob units -> 1A motor units, see ``KNOBS``):
- thumb_oppose 0..1: thumb_swing = x, thumb_rotate = 0.5 x (swing down under the palm and turn to face the fingers)
- thumb_bend 0..1: thumb_mid_bend = thumb_tip_bend = x
- index / middle / ring _bend 0..1: base_bend = tip_bend = x (0.5: the root and both outer joints half way)
- little_bend 0..1: the same, plus little_cup = 0.5 x (the palm cups a little)
- spread -1..1: index_spread = x, ring_spread = -0.5 x, little_spread = -x (+ fans the fingers apart; the middle
  finger stays)
thumb_hub and middle_spread stay 0.

Checked in the simulator on 2026-11-27 (forward mount, the hand lifted clear of the table, fingertips in the hand
frame; scratch probe, not kept):
- thumb_oppose 1 with thumb_bend 0.2-0.4 and index_bend = middle_bend 0.5-0.6 brings the thumb tip to the index and
  middle tips (1.1-1.2 cm from their midpoint: touching). With thumb_bend 0 the gap closes as both finger knobs go
  0.2 / 0.3 / 0.4 / 0.5: 9.9 / 7.3 / 4.6 / 2.6 cm. thumb_rotate at 0.5 x oppose puts the thumb between the index and
  middle fingers; at 1.0 x it reaches only the index, at 0.3 x it needs more thumb_bend.
- spread +1 fans the fingertips from 2.2 cm apart to 5.7 / 3.9 / 3.9 cm (index-middle / middle-ring / ring-little).
  On the - side they touch at about -0.3 (1.6 cm apart); lower values change nothing, so the manual says so.

The class has the same methods as ``hand.FingerMotors`` (``parse`` / ``apply`` / ``step`` / ``moving`` /
``joint_targets`` / ``state`` / ``pending`` / ``describe``), so the command parser, the command runner and the
scene use it unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .hand import ACTUATORS, MAX_UNITS_PER_S, MOTOR_BY_NAME, MOTOR_NAMES, MOTORS, _number


@dataclass(frozen=True)
class Knob:
    name: str
    signed: bool  # -1..1 (spread) or 0..1 (bends)
    drives: Tuple[Tuple[str, float], ...]  # (1A motor, motor units per knob unit)
    what: str  # one line of the manual; a {motor} field becomes that motor's angle at knob value 1

    @property
    def low(self) -> float:
        return -1.0 if self.signed else 0.0

    @property
    def high(self) -> float:
        return 1.0

    def manual_line(self) -> str:
        angles = {motor: "{:.0f} deg".format(angle_at_one(motor, coef)) for motor, coef in self.drives}
        return "- {} ({}): {}".format(self.name, "-1..1" if self.signed else "0..1", self.what.format(**angles))


def angle_at_one(motor_name: str, coef: float) -> float:
    """Degrees a motor turns at knob value 1; for a finger's tendon (J0 = J1 + J2) the angle at each outer joint."""

    motor = MOTOR_BY_NAME[motor_name]
    total = abs(coef) * math.degrees(motor.radians)
    return total / 2.0 if motor.joint.endswith("J0") else total


def _bend(finger: str, extra: str = "") -> Knob:
    drives = ((finger + "_base_bend", 1.0), (finger + "_tip_bend", 1.0))
    what = ("bends the {0} finger toward the palm at the root and at both outer joints together, in the same "
            "proportion (1: {{{0}_base_bend}} at the root, {{{0}_tip_bend}} at each outer joint)").format(finger)
    if extra == "cup":
        drives += (("little_cup", 0.5),)
        what += ", and rolls the little finger's palm bone a little toward the palm, cupping it (1: {little_cup})"
    return Knob(finger + "_bend", False, drives, what)


KNOBS: Tuple[Knob, ...] = (
    Knob("thumb_oppose", False, (("thumb_swing", 1.0), ("thumb_rotate", 0.5)),
         "swings the thumb from beside the palm, in the palm's plane (0), down under the palm, turning it to face "
         "the index and middle fingers (1: swung {thumb_swing}, turned {thumb_rotate})"),
    Knob("thumb_bend", False, (("thumb_mid_bend", 1.0), ("thumb_tip_bend", 1.0)),
         "bends the thumb's middle and tip joints together toward the fingers (1: {thumb_mid_bend} and "
         "{thumb_tip_bend})"),
    _bend("index"),
    _bend("middle"),
    _bend("ring"),
    _bend("little", extra="cup"),
    Knob("spread", True, (("index_spread", 1.0), ("ring_spread", -0.5), ("little_spread", -1.0)),
         "+ fans the four fingers apart: the index toward the thumb side, the ring and little fingers toward the "
         "other side; the middle finger stays. - turns them the other way, toward each other: they touch at about "
         "-0.3, lower values only press them together (1: index {index_spread}, ring {ring_spread}, little "
         "{little_spread})"),
)
KNOB_NAMES = tuple(knob.name for knob in KNOBS)
KNOB_BY_NAME = {knob.name: knob for knob in KNOBS}
FIXED_MOTORS = tuple(name for name in MOTOR_NAMES if not any(name == m for knob in KNOBS for m, _ in knob.drives))


def _check_knobs(knobs: Sequence[Knob]) -> None:
    driven = [motor for knob in knobs for motor, _ in knob.drives]
    assert len(set(k.name for k in knobs)) == len(knobs), "knob names repeat"
    assert len(set(driven)) == len(driven), "a motor is driven by two knobs"
    for knob in knobs:
        for motor_name, coef in knob.drives:
            motor = MOTOR_BY_NAME[motor_name]
            assert abs(coef) <= 1.0, (knob.name, motor_name)  # no motor faster than in 1A
            for value in (knob.low, knob.high):
                assert motor.low - 1e-9 <= coef * value <= motor.high + 1e-9, (knob.name, motor_name, value)


_check_knobs(KNOBS)


def motor_values_for(knob_values: Sequence[float], knobs: Sequence[Knob] = KNOBS) -> Dict[str, float]:
    """The 18 1A motor values (agent units) for these knob values; a motor no knob drives stays 0."""

    out = {name: 0.0 for name in MOTOR_NAMES}
    for knob, raw in zip(knobs, knob_values):
        value = min(max(float(raw), knob.low), knob.high)
        for motor_name, coef in knob.drives:
            out[motor_name] += coef * value
    return out


def targets_for(motor_values: Mapping[str, float]) -> np.ndarray:
    """The 20 Shadow actuator targets (radians) for 1A motor values, as ``FingerMotors.joint_targets``; wrist 0."""

    targets = np.zeros(ACTUATORS)
    for motor in MOTORS:
        value = min(max(float(motor_values.get(motor.name, 0.0)), motor.low), motor.high)
        targets[motor.actuator] = motor.to_radians(value)
    return targets


class KnobHand:
    """The 1B hand interface: 7 named knobs, linear moves with the 1A top speed, 20 Shadow targets out."""

    kind = "1B: 7 finger knobs"

    def __init__(self, max_units_per_s: float = MAX_UNITS_PER_S) -> None:
        self.max_rate = float(max_units_per_s)
        self.values = np.zeros(len(KNOBS))  # the knob values the hand is given now
        self.goals = np.zeros(len(KNOBS))
        self.rates = np.zeros(len(KNOBS))  # knob units per second toward the goal

    # --------------------------------------------------------------- parsing
    @staticmethod
    def parse(payload: Any, index: int, problems: List[str]) -> Optional[Dict[str, float]]:
        """``{"index_bend": 0.5, ...}`` -> checked values (clipped to the range, unknown names dropped)."""

        if not isinstance(payload, Mapping):
            problems.append('command {}: "hand" must be an object of knob: value, ignored'.format(index))
            return None
        out: Dict[str, float] = {}
        for name, raw in payload.items():
            knob = KNOB_BY_NAME.get(str(name).strip())
            if knob is None:
                problems.append("command {}: unknown hand knob {!r}, ignored".format(index, name))
                continue
            value = _number(raw)
            if value is None:
                problems.append("command {}: {} needs a number, ignored".format(index, knob.name))
                continue
            clipped = min(max(value, knob.low), knob.high)
            if clipped != value:
                problems.append("command {}: {} {:g} is outside {:g}..{:g}, used {:g}".format(
                    index, knob.name, value, knob.low, knob.high, clipped))
            out[knob.name] = clipped
        return out

    # ---------------------------------------------------------------- motion (as FingerMotors, per knob)
    def apply(self, changes: Mapping[str, float], duration_s: Optional[float]) -> List[str]:
        """New goals for the named knobs, reached at constant speed over ``duration_s`` (None: top speed)."""

        notes: List[str] = []
        for name, value in changes.items():
            i = KNOB_NAMES.index(name)
            knob = KNOBS[i]
            goal = min(max(float(value), knob.low), knob.high)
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

    def motor_values(self) -> Dict[str, float]:
        return motor_values_for(self.values)

    def joint_targets(self) -> np.ndarray:
        """The 20 Shadow actuator targets (radians; tendon J0 = J1 + J2); wrist 0."""

        return targets_for(self.motor_values())

    # ------------------------------------------------------------- feedback
    def state(self) -> Dict[str, float]:
        return {knob.name: round(float(self.values[i]), 2) for i, knob in enumerate(KNOBS)}

    def pending(self) -> Dict[str, float]:
        """Knobs still on their way (name -> goal)."""
        return {knob.name: round(float(self.goals[i]), 2) for i, knob in enumerate(KNOBS)
                if abs(self.goals[i] - self.values[i]) > 1e-9}

    def describe(self) -> Dict[str, Any]:
        return {"interface": self.kind, "max_units_per_s": self.max_rate, "full_bend_s": 1.0 / self.max_rate,
                "wrist": "fixed at 0 (as the human entry)",
                "knobs": [{"name": k.name, "range": [k.low, k.high], "drives": dict(k.drives)} for k in KNOBS],
                "motors_fixed_at_0": list(FIXED_MOTORS)}
