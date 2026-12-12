"""What the model reads in direction 1B: the 1A v2 texts with only the hand changed (7 finger knobs instead of the
18 finger motors).

Built from the 1A v2 template (``prompt._TEMPLATE``), so everything except the hand is the same text: the views,
the frame, the SpaceMouse, the number keys, the time limit and GRASPING. GRASPING stays as in 1A (decided with the
user on 2026-11-27, only "motor" -> "knob"): its pinch line asks for the index and middle fingers bent "mostly at the
root, with their outer joints nearly straight", which a finger knob cannot do exactly (it bends the root and the
outer joints in the same proportion); it is kept so that both directions get the same advice.

Replaced: the controls sentence, the hand in FRAME, START, the HAND paragraph (the knob manual from
``hand_knobs.KNOBS``) and the GRASPING header. Each replaced piece must occur exactly once in the 1A text, so a
change there fails at import instead of drifting silently.

The per-turn messages are 1A's with the hand line relabelled "finger knobs" (with a ``KnobHand`` the snapshot's
``motors`` holds the knob values).
"""

from __future__ import annotations

import hashlib
from typing import Sequence

from . import prompt as prompt_1a
from .hand import FULL_BEND_S
from .hand_knobs import KNOBS
from .scene import Snapshot

PROMPT_VERSION = "agent-1B-v1-2026-11-27"

_HAND = """HAND: "hand": {"<knob>": value, ...} inside a spacemouse or key command (with all six numbers 0 and a duration, it moves only the fingers). Write only the knobs you want to change; the others keep their values. Each changed knob moves at a steady speed to its new value, arriving at the end of the command's duration (with a key: at the top speed). Top speed: a knob goes from 0 to 1 (straight to fully bent) in __FULL__ s; a knob that cannot arrive in time keeps going after the command ends. Each knob moves a fixed group of joints together, in fixed proportions. Bends go from 0 (straight) to 1 (fully bent toward the palm); spread from -1 to 1. The wrist is fixed. The __N__ knobs:
__KNOBS__""".replace(
    "__FULL__", "{:g}".format(FULL_BEND_S)).replace(
    "__N__", str(len(KNOBS))).replace(
    "__KNOBS__", "\n".join(knob.manual_line() for knob in KNOBS))

_SWAPS = (
    ("and the hand's finger motors.", "and the hand's finger knobs."),
    ("the five fingertips and the 18 finger motors.", "the five fingertips and the {} finger knobs.".format(len(KNOBS))),
    ("(all motors 0)", "(all knobs 0)"),
    ("work out the motor values yourself", "work out the knob values yourself"),
)
_HAND_LINE = ("\nfinger motors: ", "\nfinger knobs: ")  # the observation's hand line (``scene.hand_lines``)


def _swap(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError("1B text: expected {!r} once in the 1A text, found it {} times".format(old, count))
    return text.replace(old, new)


def _build(template_1a: str) -> str:
    for marker in ("\n\nHAND: ", "\n\nGRASPING ("):
        _swap(template_1a, marker, marker)  # exactly once
    head, rest = template_1a.split("\n\nHAND: ")
    _hand_1a, tail = rest.split("\n\nGRASPING (")
    text = head + "\n\n" + _HAND + "\n\nGRASPING (" + tail
    for old, new in _SWAPS:
        text = _swap(text, old, new)
    if "motor" in text.lower():
        raise RuntimeError("1B text still mentions a motor")
    return text


_TEMPLATE = _build(prompt_1a._TEMPLATE)


def system_prompt(limit_s: float) -> str:
    """The system prompt for a robot-time limit of ``limit_s`` seconds."""

    return _TEMPLATE.replace("__LIMIT__", "{:g}".format(float(limit_s)))


def prompt_sha1(limit_s: float) -> str:
    return hashlib.sha1(system_prompt(limit_s).encode("utf-8")).hexdigest()[:12]


time_line = prompt_1a.time_line


def first_message(instruction: str, snap: Snapshot, max_turns: int, limit_s: float) -> str:
    return _swap(prompt_1a.first_message(instruction, snap, max_turns, limit_s), *_HAND_LINE)


def turn_message(report: Sequence[str], problems: Sequence[str], snap: Snapshot, turn: int, max_turns: int,
                 note: str = "", *, elapsed_s: float = 0.0, limit_s: float) -> str:
    return _swap(prompt_1a.turn_message(report, problems, snap, turn, max_turns, note, elapsed_s=elapsed_s,
                                        limit_s=limit_s), *_HAND_LINE)
