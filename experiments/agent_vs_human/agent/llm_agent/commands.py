"""The model's reply -> checked 1A commands.

Reply format (the system prompt asks for exactly this):
    {"plan": "one short sentence", "commands": [ ... ]}
Commands, run in order:
    {"spacemouse": [n1, n2, n3, n4, n5, n6], "hand": {motor: value, ...}, "duration": seconds}
        hold the six SpaceMouse numbers (-1..1) for ``duration`` (0.2-2 s, whole 0.05 s ticks); "hand" optional
    {"key": 0-9, "hand": {motor: value, ...}}
        press a number key: the planner runs until it arrives, fails or is cancelled; "hand" optional (top speed)
    {"done": true}
Out-of-range numbers are clipped and reported back to the model; anything
unreadable is skipped and reported, so the model can correct itself. The
"hand" object is checked by the hand interface (``FingerMotors.parse``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from .hand import FingerMotors

MAX_COMMANDS = 20
DURATION_RANGE_S = (0.2, 2.0)
TICK_S = 0.05  # LIBERO's 20 Hz control step
PLAN_CHARS = 160
KEYS = range(0, 10)

HandParser = Callable[[Any, int, List[str]], Optional[Dict[str, float]]]


@dataclass
class Command:
    kind: str  # "spacemouse", "key", "done"
    spacemouse: Tuple[float, ...] = (0.0,) * 6
    duration_s: float = 0.0
    key: int = -1
    hand: Dict[str, float] = field(default_factory=dict)

    @property
    def ticks(self) -> int:
        return max(1, int(round(self.duration_s / TICK_S)))

    def text(self) -> str:
        hand = ""
        if self.hand:
            hand = " hand {" + ", ".join("{} {:g}".format(k, v) for k, v in self.hand.items()) + "}"
        if self.kind == "spacemouse":
            return "spacemouse [{}] {:.2f} s{}".format(", ".join("{:g}".format(v) for v in self.spacemouse),
                                                      self.duration_s, hand)
        if self.kind == "key":
            return "key {}{}".format(self.key, hand)
        return "done"

    def as_dict(self) -> Dict[str, Any]:
        if self.kind == "spacemouse":
            out: Dict[str, Any] = {"spacemouse": list(self.spacemouse), "duration": self.duration_s}
        elif self.kind == "key":
            out = {"key": self.key}
        else:
            return {"done": True}
        if self.hand:
            out["hand"] = dict(self.hand)
        return out


@dataclass
class ParsedReply:
    plan: str = ""
    commands: List[Command] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)  # told to the model with the next observation
    readable: bool = False  # a JSON object was found

    @property
    def done(self) -> bool:
        return any(command.kind == "done" for command in self.commands)


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """The first complete ``{...}`` in ``text`` that parses as a JSON object (code fences allowed)."""

    text = str(text)
    start = text.find("{")
    while start >= 0:
        depth, in_string, escape = 0, False, False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:index + 1])
                    except ValueError:
                        break
                    if isinstance(value, dict):
                        return value
                    break
        start = text.find("{", start + 1)
    return None


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _duration(value: Any, index: int, problems: List[str]) -> Optional[float]:
    seconds = _number(value)
    if seconds is None:
        problems.append("command {}: duration needs seconds, skipped".format(index))
        return None
    low, high = DURATION_RANGE_S
    clipped = min(max(seconds, low), high)
    ticks = int(round(clipped / TICK_S))
    used = round(ticks * TICK_S, 2)
    if clipped != seconds:
        problems.append("command {}: duration {:g} is outside {:g}..{:g}, used {:g}".format(index, seconds, low, high,
                                                                                         used))
    return used


def parse_command(item: Any, index: int, problems: List[str],
                  hand_parser: HandParser = FingerMotors.parse) -> Optional[Command]:
    if not isinstance(item, dict):
        problems.append("command {}: not a JSON object, skipped".format(index))
        return None
    kinds = [key for key in ("spacemouse", "key", "done") if key in item]
    if not kinds and "hand" in item and "duration" in item:
        kinds = ["spacemouse"]  # hand only: the SpaceMouse stays at 0 for the duration
    if len(kinds) != 1:
        problems.append("command {}: needs exactly one of spacemouse / key / done, skipped".format(index))
        return None
    kind = kinds[0]
    if kind == "done":
        if item["done"] is True or str(item["done"]).lower() == "true":
            return Command("done")
        problems.append("command {}: done must be true, skipped".format(index))
        return None
    hand: Dict[str, float] = {}
    if item.get("hand") is not None:
        hand = hand_parser(item["hand"], index, problems) or {}
    if kind == "key":
        key = _number(item["key"])
        if key is None or key != int(key) or int(key) not in KEYS:
            problems.append("command {}: key must be a whole number 0-9, skipped".format(index))
            return None
        return Command("key", key=int(key), hand=hand)
    raw = item.get("spacemouse", [0.0] * 6)
    values = [_number(v) for v in raw] if isinstance(raw, (list, tuple)) else []
    if len(values) != 6 or any(v is None for v in values):
        problems.append("command {}: spacemouse needs six numbers, skipped".format(index))
        return None
    clipped = [min(max(float(v), -1.0), 1.0) for v in values]
    if any(c != v for c, v in zip(clipped, values)):
        problems.append("command {}: spacemouse numbers must be within -1..1, clipped to [{}]".format(
            index, ", ".join("{:g}".format(v) for v in clipped)))
    if "duration" not in item:
        problems.append("command {}: spacemouse needs a duration, skipped".format(index))
        return None
    duration = _duration(item["duration"], index, problems)
    if duration is None:
        return None
    return Command("spacemouse", spacemouse=tuple(clipped), duration_s=duration, hand=hand)


def parse_reply(text: str, hand_parser: HandParser = FingerMotors.parse) -> ParsedReply:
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
                break  # nothing after done runs
    return reply
