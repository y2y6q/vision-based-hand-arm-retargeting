"""One 1A command -> control ticks, with the human loop's arm logic.

Per tick, in the human collection loop's order:
  1. the six SpaceMouse numbers (those of a running spacemouse command, else 0)
     go through the human mapper (``AgentSpaceMouse``);
  2. one arm owner per tick: a running planner and a nonzero SpaceMouse delta
     -> the planner is cancelled and the arm holds where it is;
  3. the hand motors take one step toward their goals;
  4. the planner's goal (``PlannerActionComposer.set_goal``) if it drives the
     arm, else the SpaceMouse delta, composed with the 20 hand targets.

A spacemouse command lasts its duration; a key command lasts until the
planner arrives, fails or is cancelled (a failed or cancelled planner skips
the rest of the reply). Nothing else stops a command: no contact checks, the
model sees the result in the next observation as a person would.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .commands import Command

PLANNER_EVENT_END = ("planner_arrived", "planner_failed", "planner_cancel")


@dataclass
class CommandResult:
    index: int
    command: str
    status: str = "ok"  # ok / arrived / failed / cancelled / stopped
    detail: str = ""
    ticks: int = 0
    stops_reply: bool = False
    notes: List[str] = field(default_factory=list)

    def line(self) -> str:
        text = "{}: {}".format(self.command, self.status if not self.detail else "{} ({})".format(self.status,
                                                                                              self.detail))
        if self.notes:
            text += "; " + "; ".join(self.notes)
        return text

    def as_dict(self) -> Dict[str, Any]:
        return {"index": self.index, "command": self.command, "status": self.status, "detail": self.detail,
                "ticks": self.ticks, "stops_reply": self.stops_reply, "notes": list(self.notes)}


@dataclass
class Tick:
    action: np.ndarray
    owner: str  # "planner" or "agent"
    raw_axes: np.ndarray  # device-equivalent SpaceMouse axes this tick
    wrist: np.ndarray  # mapper output (OSC world delta)
    hand_targets: np.ndarray  # 20 Shadow targets, radians


class CommandRunner:
    """``begin(command)``, then per tick ``control()`` -> ``env.step`` -> ``after_step()`` while ``busy``."""

    def __init__(self, composer: Any, spacemouse: Any, keys: Any, hand: Any, dt_s: float) -> None:
        self.composer, self.spacemouse, self.keys, self.hand = composer, spacemouse, keys, hand
        self.dt = float(dt_s)
        self.command: Optional[Command] = None
        self.index = 0
        self.result: Optional[CommandResult] = None
        self.ticks = 0
        self.events: List[Dict[str, Any]] = []  # planner events of the running command (and of every tick)
        self._notes: List[str] = []
        self._values = np.zeros(6)

    @property
    def busy(self) -> bool:
        return self.command is not None and self.result is None

    # ----------------------------------------------------------------- begin
    def begin(self, command: Command, index: int) -> None:
        self.command, self.index, self.result, self.ticks = command, int(index), None, 0
        self.events = []
        self._values = np.zeros(6)
        self._notes = []
        if command.hand:
            self._notes += self.hand.apply(command.hand, command.duration_s if command.kind == "spacemouse" else None)
        if command.kind == "spacemouse":
            self._values = np.asarray(command.spacemouse, dtype=np.float64)
        elif command.kind == "key":
            if command.key == 0:
                cancelled = self.keys.cancel("key 0")
                if cancelled:
                    self.composer.hold_here()
                self._finish("ok", "planner cancelled" if cancelled else "nothing to cancel")
            else:
                started, message = self.keys.press(command.key)
                if not started:
                    self._finish("failed", message, stops=True)
                else:
                    self._notes.append(message)
        else:
            self._finish("ok", "")

    # ------------------------------------------------------------------ tick
    def control(self) -> Tick:
        """This tick's action, as the human loop builds it (call right before ``env.step``)."""

        values = self._values if self.busy and self.command is not None and self.command.kind == "spacemouse" \
            else np.zeros(6)
        wrist, raw = self.spacemouse.map(values)
        if self.keys.active and np.any(wrist != 0.0):  # one owner per tick: the SpaceMouse takes the arm back
            self.keys.cancel("spacemouse")
            self.composer.hold_here()
        self.hand.step(self.dt)
        targets = self.hand.joint_targets()
        ee_pos, ee_rot = self.composer.ee_pose()
        goal = self.keys.tick(self.dt, ee_pos, ee_rot)
        if goal is not None:
            self.composer.set_goal(*goal)
            action = self.composer.compose(np.zeros(6), targets)
            owner = "planner"
        else:
            action = self.composer.compose(wrist, targets)
            owner = "agent"
        return Tick(action, owner, raw, wrist, targets)

    def after_step(self) -> List[Dict[str, Any]]:
        """Advance the command after the step; returns this tick's planner events (for the log)."""

        events = self.keys.drain_events()
        self.events.extend(events)
        if not self.busy:
            return events
        self.ticks += 1
        command = self.command
        assert command is not None
        if command.kind == "spacemouse":
            if self.ticks >= command.ticks:
                self._finish("ok", "")
        elif command.kind == "key" and not self.keys.active:
            last = next((e for e in reversed(self.events) if e.get("event") in PLANNER_EVENT_END), None)
            if last is None:
                self._finish("failed", "the planner stopped", stops=True)
            elif last["event"] == "planner_arrived":
                detail = "{:.0f} mm from the planner's goal{}".format(
                    1e3 * float(last.get("ee_error_m", 0.0)), "" if last.get("within_tolerance") else
                    " (gave up waiting)")
                plan = next((e for e in self.events if e.get("event") == "planner_result"), None)
                if plan is not None:
                    self._notes.append("path {:.0f} cm".format(100.0 * float(plan.get("path_length_m", 0.0))))
                self._finish("arrived", detail)
            elif last["event"] == "planner_failed":
                self._finish("failed", str(last.get("error") or "planning failed"), stops=True)
            else:
                self._finish("cancelled", str(last.get("reason") or ""), stops=True)
        return events

    def stop(self, reason: str) -> None:
        """End the running command at once (success, time limit, R / Q)."""

        if self.busy:
            if self.command is not None and self.command.kind == "key" and self.keys.cancel(reason):
                self.composer.hold_here()
            self._finish("stopped", reason, stops=True)

    def _finish(self, status: str, detail: str, stops: bool = False) -> None:
        assert self.command is not None
        self.result = CommandResult(self.index, self.command.text(), status, detail, self.ticks, stops,
                                    list(self._notes))
