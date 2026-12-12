"""Agent data collection, direction 1B: Claude takes the human operator's place, with 7 finger knobs for the hand.

Everything is the 1A entry's (run_agent_collect.py: same robot, tasks, random
layouts with base seed 2026, three views, SpaceMouse numbers, number keys,
20 s of robot time, success rule, demo format, options and keys) except the
hand: instead of the 18 finger motors, Claude turns 7 knobs (thumb_oppose,
thumb_bend, index_bend, middle_bend, ring_bend, little_bend, spread) that move
the motors in fixed proportions (llm_agent/hand_knobs.py), and the texts say
so (llm_agent/prompt_1b.py). Claude sees the knob values, not the motors.

Data (every success, same format as the human demos) in
data/agent_vs_human/agent_1b/<suite>/: attempts.csv, attempts.jsonl,
taskNN_<name>/demo_NNN.hdf5, videos/. Run log with every conversation in
outputs/libero_agent/agent_1b/. ``--llm scripted`` replaces Claude with a
fixed rule (for tests; its data goes to outputs/libero_agent/scripted_1b/).

Keys in the simulator window: R skip this layout (a failure once the arm
moved) | Q quit. Run only with .venv-libero.

How: this entry runs the 1A entry and loop unchanged and, at start-up,
swaps the names they use for the hand, the texts, the direction label, the
folders and the scripted stand-in (``use_1b``). The 1A files are not edited:
the 1A collection was running from them when 1B was built (2026-11-27).
"""

from __future__ import annotations

import functools
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

AGENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT_DIR))

import run_agent_collect as entry  # noqa: E402  (the 1A entry; puts src/ and this folder on sys.path)
from llm_agent import episode, prompt_1b  # noqa: E402
from llm_agent.commands import parse_reply  # noqa: E402
from llm_agent.hand_knobs import KnobHand  # noqa: E402
from llm_agent.scripted_1b import ScriptedKnobAgent  # noqa: E402

DIRECTION = "1B"
DATA_ROOT = entry.ROOT / "data" / "agent_vs_human" / "agent_1b"
SCRIPTED_ROOT = entry.ROOT / "outputs" / "libero_agent" / "scripted_1b"
LOG_ROOT = entry.ROOT / "outputs" / "libero_agent" / "agent_1b"

# every name the loop and the 1A entry take from the 1A hand, texts and scripted stand-in (tests check the list)
EPISODE_SWAPS: Dict[str, Any] = {
    "DIRECTION": DIRECTION,
    "FingerMotors": KnobHand,
    "PROMPT_VERSION": prompt_1b.PROMPT_VERSION,
    "system_prompt": prompt_1b.system_prompt,
    "prompt_sha1": prompt_1b.prompt_sha1,
    "first_message": prompt_1b.first_message,
    "turn_message": prompt_1b.turn_message,
    "parse_reply": functools.partial(parse_reply, hand_parser=KnobHand.parse),
}
ENTRY_SWAPS: Dict[str, Any] = {
    "__doc__": __doc__,
    "DATA_ROOT": DATA_ROOT,
    "SCRIPTED_ROOT": SCRIPTED_ROOT,
    "LOG_ROOT": LOG_ROOT,
    "PROMPT_VERSION": prompt_1b.PROMPT_VERSION,
    "system_prompt": prompt_1b.system_prompt,
    "prompt_sha1": prompt_1b.prompt_sha1,
    "ScriptedAgent": ScriptedKnobAgent,
}


def use_1b() -> List[Tuple[Any, str, Any]]:
    """Swap the 1B pieces into the loop and the 1A entry (this process only); returns what was there."""

    swapped = []
    for module, swaps in ((episode, EPISODE_SWAPS), (entry, ENTRY_SWAPS)):
        for name, value in swaps.items():
            if not hasattr(module, name):
                raise RuntimeError("{} has no {} any more: update use_1b".format(module.__name__, name))
            swapped.append((module, name, getattr(module, name)))
            setattr(module, name, value)
    return swapped


def main() -> int:
    use_1b()
    return entry.main()


if __name__ == "__main__":
    sys.exit(main())
