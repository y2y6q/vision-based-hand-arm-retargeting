"""The model's reply -> checked direction 2 commands (arm speeds in the world frame, the 20 hand motors).

Reply format (the system prompt asks for exactly this):
    {"plan": "one short sentence", "commands": [ ... ]}
Commands, run in order:
    {"move": [vx, vy, vz], "turn": [wx, wy, wz], "duration": seconds, "hand": {motor: value, ...}}
        the palm point's speed in cm/s and the turning speed about it in deg/s (world x, y, z), held for
        ``duration`` (0.2-2 s, whole 0.05 s ticks, as 1A); "move", "turn" and "hand" are each optional
    {"done": true}
Limits (11-28 update, the Franka Panda Cartesian limits, frankarobotics.github.io/docs/control_parameters.html):
the move speed (length of the vector) at most 170 cm/s (1.7 m/s), the turn speed at most 143.2 deg/s (2.5 rad/s);
a faster vector is scaled down to the limit, direction kept, and the report says so. The arm itself (the shared
action limits and OSC config, unchanged) tops out lower for moves: measured about 44 cm/s (see prompt_2). The
first version (30 cm/s, 57 deg/s) was replaced the same day. Hand values are checked by ``FullHand.parse``. No dead zone, smoothing, axis snapping or frame change. Out-of-range or unreadable
parts are clipped or skipped and reported, as in 1A.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

from .commands import DURATION_RANGE_S, MAX_COMMANDS, PLAN_CHARS, TICK_S, HandParser, _duration, _number, \
    extract_json_object
from .hand_full import FullHand

MAX_MOVE_CM_S = 170.0  # Franka Panda: 1.7 m/s
MAX_TURN_DEG_S = round(math.degrees(2.5), 1)  # Franka Panda: 2.5 rad/s = 143.2 deg/s
ZERO3: Tuple[float, float, float] = (0.0, 0.0, 0.0)

__all__ = ["Command", "ParsedReply", "parse_command", "parse_reply", "MAX_MOVE_CM_S", "MAX_TURN_DEG_S",
           "MAX_COMMANDS", "DURATION_RANGE_S", "TICK_S", "extract_json_object"]


def _g(values: Tuple[float, ...]) -> str:
    return ", ".join("{:g}".format(round(float(v), 2)) for v in values)


@dataclass
class Command:
    kind: str  # "move" or "done" (the loop's own success-check wait is a "spacemouse" kind with zero speeds)
    move: Tuple[float, float, float] = ZERO3  # cm/s, world
    turn: Tuple[float, float, float] = ZERO3  # deg/s, about world x, y, z through the palm point
    duration_s: float = 0.0
    hand: Dict[str, float] = field(default_factory=dict)

    @property
    def ticks(self) -> int:
        return max(1, int(round(self.duration_s / TICK_S)))

    @property
    def timed(self) -> bool:
        return self.kind != "done"

    def text(self) -> str:
        if self.kind == "done":
            return "done"
        parts = []
        if any(self.move):
            parts.append("move [{}] cm/s".format(_g(self.move)))
        if any(self.turn):
            parts.append("turn [{}] deg/s".format(_g(self.turn)))
        parts.append("{:.2f} s".format(self.duration_s) if parts else "wait {:.2f} s".format(self.duration_s))
        if self.hand:
            parts.append("hand {" + ", ".join("{} {:g}".format(k, v) for k, v in self.hand.items()) + "}")
        return " ".join(parts)

    def as_dict(self) -> Dict[str, Any]:
        if self.kind == "done":
            return {"done": True}
        out: Dict[str, Any] = {"move": list(self.move), "turn": list(self.turn), "duration": self.duration_s}
        if self.hand:
            out["hand"] = dict(self.hand)
        return out


@dataclass
class ParsedReply:
    plan: str = ""
    commands: List[Command] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)
    readable: bool = False

    @property
    def done(self) -> bool:
        return any(command.kind == "done" for command in self.commands)


def _vector(item: Dict[str, Any], key: str, limit: float, unit: str, index: int,
            problems: List[str]) -> Optional[Tuple[float, float, float]]:
    """A three-number speed vector, scaled down to ``limit`` (length) if faster; None if unreadable."""

    raw = item.get(key)
    if raw is None:
        return ZERO3
    values = [_number(v) for v in raw] if isinstance(raw, (list, tuple)) else []
    if len(values) != 3 or any(v is None for v in values):
        problems.append("command {}: {} needs three numbers ({}), skipped".format(index, key, unit))
        return None
    vector = tuple(float(v) for v in values)  # type: ignore[arg-type]
    length = math.sqrt(sum(v * v for v in vector))
    if length > limit:
        scale = limit / length
        vector = tuple(v * scale for v in vector)
        problems.append("command {}: {} speed {:.1f} {} is over the limit {:g} {}, scaled down to [{}]".format(
            index, key, length, unit, limit, unit, _g(vector)))
    return vector  # type: ignore[return-value]


def parse_command(item: Any, index: int, problems: List[str],
                  hand_parser: HandParser = FullHand.parse) -> Optional[Command]:
    if not isinstance(item, dict):
        problems.append("command {}: not a JSON object, skipped".format(index))
        return None
    if "done" in item:
        others = [key for key in ("move", "turn", "hand") if key in item]
        if others:
            problems.append("command {}: done cannot be combined with {}, skipped".format(index, " / ".join(others)))
            return None
        if item["done"] is True or str(item["done"]).lower() == "true":
            return Command("done")
        problems.append("command {}: done must be true, skipped".format(index))
        return None
    for old in ("spacemouse", "key"):
        if old in item:
            problems.append("command {}: there is no {} in this setup (use move / turn / hand), skipped".format(
                index, old))
            return None
    if not any(key in item for key in ("move", "turn", "hand")):
        problems.append("command {}: needs move, turn, hand or done, skipped".format(index))
        return None
    if "duration" not in item:
        problems.append("command {}: needs a duration, skipped".format(index))
        return None
    move = _vector(item, "move", MAX_MOVE_CM_S, "cm/s", index, problems)
    turn = _vector(item, "turn", MAX_TURN_DEG_S, "deg/s", index, problems)
    if move is None or turn is None:
        return None
    duration = _duration(item["duration"], index, problems)
    if duration is None:
        return None
    hand: Dict[str, float] = {}
    if item.get("hand") is not None:
        hand = hand_parser(item["hand"], index, problems) or {}
    return Command("move", move=move, turn=turn, duration_s=duration, hand=hand)


def parse_reply(text: str, hand_parser: HandParser = FullHand.parse) -> ParsedReply:
    reply = ParsedReply()
    data = extract_json_object(text)
    if data is None:
        reply.problems.append("your reply had no JSON object; reply with exactly one JSON object")
        return reply
    reply.readable = True
    reply.plan = " ".join(str(data.get("plan", "")).split())[:PLAN_CHARS]
    items = data.get("commands")
    if not isinstance(items, list):
        reply.problems.append('"commands" must be a list')
        return reply
    if len(items) > MAX_COMMANDS:
        reply.problems.append("only the first {} commands were run".format(MAX_COMMANDS))
        items = items[:MAX_COMMANDS]
    for index, item in enumerate(items, start=1):
        command = parse_command(item, index, reply.problems, hand_parser)
        if command is not None:
            reply.commands.append(command)
            if command.kind == "done":
                break
    return reply
