"""What the model reads in direction 2 (agent in full control): the 1A v2 texts with only the controls changed.

Built from the 1A v2 template (``prompt._TEMPLATE``): the views, the frame, the object-under-the-hand lines, the
time limit, START, GRASPING (word for word), COMMANDS and REPLY are 1A's. Changed (spec 2026-11-28):
  - the controls sentence: the arm by speeds, the hand's 20 motors, no mouse / keys / planner;
  - TIME: the clock starts with the first nonzero move or turn;
  - the main view's badges: their numbers are only the objects' names (``[badge N]`` in the object list);
  - FRAME: the palm point is fixed to the arm (the wrist turns the hand around it); 20 hand motors;
  - START: the wrist straight;
  - the SPACEMOUSE and NUMBER KEYS paragraphs -> one ARM paragraph (speeds in the world frame, the measured top
    speeds and lag; v2, 11-28: the Franka limits, so the text gives what the arm really reaches);
  - HAND: the 20 motors (the 1A finger lines and two wrist lines), no wrist-fixed sentence, no key.
Each replaced piece must occur exactly once in the 1A text, so a change there fails at import.

The per-turn messages are 1A's with two labels changed: the hand line says "hand motors" (20 values) and the
object list says ``[badge N]`` instead of ``[key N]``.
"""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

from . import prompt as prompt_1a
from .commands import DURATION_RANGE_S
from .commands_2 import MAX_TURN_DEG_S
from .hand_full import ALL_MOTORS, FULL_RANGE_S, manual_line
from .scene import Snapshot

PROMPT_VERSION = "agent-2-v2-2026-11-28"  # v1 (30 cm/s, 57 deg/s, wrist 0.4 s) replaced the same day
# Measured 2026-11-28 in the simulator (libero_object, the shared action limits and OSC config, out-and-back legs
# at 30-170 cm/s and 57-143 deg/s): moves top out at about 44 cm/s whatever is asked (the goal leads the arm by at
# most the 5 cm leash); turns follow up to the 2.5 rad/s limit. One second covers: 28 cm at 30 cm/s, 43 cm at the
# top move speed, 133 deg at 143 deg/s.
TOP_MOVE_CM_S = 44
LAG_SLOW_CM_S, LAG_SLOW_CM = 30, 28
LAG_MOVE_CM, LAG_TURN_DEG = 43, 133

_ARM = """ARM: {"move": [vx, vy, vz], "turn": [wx, wy, wz], "duration": seconds}. Both speeds are in the frame above and are held for the duration (__DUR__ s). move: how fast the palm point moves along x, y and z, in cm/s. turn: how fast the hand turns about the x, y and z axes through the palm point, in deg/s, right-handed: + about z turns it counter-clockwise as seen from above; + about x raises its +y side; + about y lowers its +x side. Give move, turn or both; a missing one is 0. The speed starts with the command and drops to 0 when it ends (the next command, or the end of your commands): there is no dead zone, no smoothing and no ramp. Top speeds, measured on this arm: the palm point moves at most about __TOPM__ cm/s (you may ask for more, but it does not go faster); turns follow up to __TURN__ deg/s, and a faster turn vector is scaled down to __TURN__ deg/s, its direction kept, and the report says so. The arm lags a little: one second at __SLOWV__ cm/s covers about __SLOWM__ cm, one second at the top move speed about __LAGM__ cm, one second at __TURN__ deg/s about __LAGT__ deg.""".replace(
    "__DUR__", "{:g}-{:g}".format(*DURATION_RANGE_S)).replace(
    "__TOPM__", str(TOP_MOVE_CM_S)).replace(
    "__TURN__", "{:g}".format(MAX_TURN_DEG_S)).replace(
    "__SLOWV__", str(LAG_SLOW_CM_S)).replace(
    "__SLOWM__", str(LAG_SLOW_CM)).replace(
    "__LAGM__", str(LAG_MOVE_CM)).replace(
    "__LAGT__", str(LAG_TURN_DEG))

_HAND = """HAND: "hand": {"<motor>": value, ...} inside a command (a command with only "hand" and a duration moves only the hand). Write only the motors you want to change; the others keep their values. Each changed motor moves at a steady speed to its new value, arriving at the end of the command's duration. Top speed: every motor, the wrist included, goes from one end of its range to the other in __FULL__ s (a bend from 0 to 1, a sideways, turning or wrist motor from -1 to 1); a motor that cannot arrive in time keeps going after the command ends. Bends go from 0 (straight) to 1 (fully bent toward the palm); sideways and turning motors from -1 to 1; the two wrist motors from -1 to 1 with 0 straight, each side in proportion to its own end. The __N__ motors:
__MOTORS__""".replace(
    "__FULL__", "{:g}".format(FULL_RANGE_S)).replace(
    "__N__", str(len(ALL_MOTORS))).replace(
    "__MOTORS__", "\n".join(manual_line(motor) for motor in ALL_MOTORS))

_SWAPS = (
    ("You use the same controls a human operator uses: a 3D mouse (SpaceMouse) for the arm, number keys for an "
     "automatic approach planner, and the hand's finger motors.",
     "You command the arm directly, by how fast the hand moves and turns, and set the hand's {} motors (18 finger "
     "motors and 2 wrist motors). Nothing sits in between: no 3D mouse, no number keys, no planner.".format(
         len(ALL_MOTORS))),
    ("(a SpaceMouse move, or the planner moving the arm after a number key)",
     "(the first command with a nonzero move or turn)"),
    ("Yellow round badges with numbers mark the objects that have a number key.",
     "Yellow round badges with numbers mark objects; a number is only that object's name ([badge N] in the object "
     "list), not a key."),
    ("the palm point (the point the arm moves; turns happen about it), which way the fingers point and the palm faces "
     "(unit vectors), the five fingertips and the 18 finger motors.",
     "the palm point (the point the arm moves; turns happen about it; it is fixed to the end of the arm, where the "
     "palm is when the wrist is straight, so bending the wrist moves the palm and fingers around it), which way the "
     "fingers point and the palm faces (unit vectors, the wrist's bend included), the five fingertips and the {} hand "
     "motors.".format(len(ALL_MOTORS))),
    ("open and flat (all motors 0)", "open and flat, the wrist straight (all motors 0)"),
)
_HAND_LINE = ("\nfinger motors: ", "\nhand motors: ")  # the observation's hand line (``scene.hand_lines``)
_KEY_LABEL = re.compile(r" \[key (\d+)\]")  # the object list's number (``scene.object_line``)


def _swap(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError("direction 2 text: expected {!r} once in the 1A text, found it {} times".format(old, count))
    return text.replace(old, new)


def _build(template_1a: str) -> str:
    for marker in ("\n\nSPACEMOUSE: ", "\n\nNUMBER KEYS: ", "\n\nHAND: ", "\n\nGRASPING ("):
        _swap(template_1a, marker, marker)  # exactly once
    head, rest = template_1a.split("\n\nSPACEMOUSE: ")
    _controls_1a, rest = rest.split("\n\nHAND: ")
    _hand_1a, tail = rest.split("\n\nGRASPING (")
    text = head + "\n\n" + _ARM + "\n\n" + _HAND + "\n\nGRASPING (" + tail
    for old, new in _SWAPS:
        text = _swap(text, old, new)
    for gone in ("SpaceMouse", "spacemouse", "approach planner", "after a number key", "that have a number key",
                 "The wrist is fixed", '{"key"'):
        if gone in text:
            raise RuntimeError("direction 2 text still mentions {!r}".format(gone))
    return text


_TEMPLATE = _build(prompt_1a._TEMPLATE)


def system_prompt(limit_s: float) -> str:
    """The system prompt for a robot-time limit of ``limit_s`` seconds."""

    return _TEMPLATE.replace("__LIMIT__", "{:g}".format(float(limit_s)))


def prompt_sha1(limit_s: float) -> str:
    return hashlib.sha1(system_prompt(limit_s).encode("utf-8")).hexdigest()[:12]


time_line = prompt_1a.time_line


def _relabel(text: str) -> str:
    return _KEY_LABEL.sub(r" [badge \1]", _swap(text, *_HAND_LINE))


def first_message(instruction: str, snap: Snapshot, max_turns: int, limit_s: float) -> str:
    return _relabel(prompt_1a.first_message(instruction, snap, max_turns, limit_s))


def turn_message(report: Sequence[str], problems: Sequence[str], snap: Snapshot, turn: int, max_turns: int,
                 note: str = "", *, elapsed_s: float = 0.0, limit_s: float) -> str:
    return _relabel(prompt_1a.turn_message(report, problems, snap, turn, max_turns, note, elapsed_s=elapsed_s,
                                           limit_s=limit_s))
