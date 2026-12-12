"""The rule-based stand-in for direction 1B: the 1A rule (``scripted.ScriptedAgent``) with knob values for the hand.

Only for offline tests of the 1B pipeline (knob commands through the parser, the command runner, the recorder,
saving, CSV); the model is given no hand shapes. Knob values from the 2026-11-27 simulator check (see
``hand_knobs``): thumb_oppose 1 with index / middle at 0.3 opens a pinch about 7 cm wide; thumb_bend 0.3 with
index / middle at 0.55 closes it (the tips touch when nothing is between them).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .scene import Snapshot
from .scripted import PINCH, PINCH_READY, ScriptedAgent

KNOB_PINCH_READY: Dict[str, float] = {"thumb_oppose": 1.0, "thumb_bend": 0.0, "index_bend": 0.3, "middle_bend": 0.3}
KNOB_PINCH: Dict[str, float] = {"thumb_oppose": 1.0, "thumb_bend": 0.3, "index_bend": 0.55, "middle_bend": 0.55}


class ScriptedKnobAgent(ScriptedAgent):
    def describe(self) -> Dict[str, Any]:
        return dict(super().describe(), hand="7 finger knobs (1B)")

    def _plan(self, snap: Snapshot) -> Tuple[str, List[Dict[str, Any]]]:
        plan, commands = super()._plan(snap)
        for command in commands:
            hand = command.get("hand")
            if hand is None:
                continue
            if hand == PINCH:
                command["hand"] = dict(KNOB_PINCH)
            elif hand == PINCH_READY:
                command["hand"] = dict(KNOB_PINCH_READY)
            else:
                raise ValueError("no knob values for the scripted hand {}".format(hand))
        return plan, commands
