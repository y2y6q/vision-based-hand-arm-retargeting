"""Agent data collection, direction 2: Claude in full control - arm speeds and all 20 hand motors, nothing in between.

Everything is the 1A entry's (run_agent_collect.py: same robot, tasks, random
layouts with base seed 2026, three views, the scene in numbers, 20 s of robot
time, 30 replies, success rule, demo format, options and keys) except the
controls:
  - arm: Claude gives the palm point's speed in the world frame, "move" in cm/s
    and "turn" in deg/s about the palm point, held for a duration; the speeds go
    straight to the arm (llm_agent/executor_2.py), limited to 170 cm/s and
    143.2 deg/s (the Franka Panda limits; the arm itself moves at most about
    44 cm/s), with no SpaceMouse mapping program, dead zone, smoothing or ramp;
  - no number keys and no planner (the badges stay, as the objects' names);
  - hand: all 20 Shadow motors, the 18 finger motors of 1A plus the 2 wrist
    motors (llm_agent/hand_full.py);
  - the texts say so (llm_agent/prompt_2.py); the hand's directions in the
    numbers are read from the palm, so they include the wrist
    (llm_agent/scene_2.py).

Data (every success, same format as the human demos) in
data/agent_vs_human/agent_2/<suite>/: attempts.csv, attempts.jsonl,
taskNN_<name>/demo_NNN.hdf5, videos/. Run log with every conversation in
outputs/libero_agent/agent_2/. ``--llm scripted`` replaces Claude with a fixed
rule (for tests; its data goes to outputs/libero_agent/scripted_2/). The
planner options are accepted and ignored.

Keys in the simulator window: R skip this layout (a failure once the arm
moved) | Q quit. Run only with .venv-libero.

How: as the 1B entry, this runs the 1A entry and loop unchanged and, at
start-up, swaps the names they use for the controls, the hand, the texts, the
scene reader, the direction label, the folders and the scripted stand-in
(``use_2``). The 1A and 1B files are not edited.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

AGENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT_DIR))

import run_agent_collect as entry  # noqa: E402  (the 1A entry; puts src/ and this folder on sys.path)
from llm_agent import commands_2, episode, prompt_2  # noqa: E402
from llm_agent.executor_2 import NoKeys, VelocityArm, VelocityRunner  # noqa: E402
from llm_agent.hand_full import FullHand  # noqa: E402
from llm_agent.scene_2 import WristSceneReader  # noqa: E402
from llm_agent.scripted_2 import ScriptedFullAgent  # noqa: E402

DIRECTION = "2"
DATA_ROOT = entry.ROOT / "data" / "agent_vs_human" / "agent_2"
SCRIPTED_ROOT = entry.ROOT / "outputs" / "libero_agent" / "scripted_2"
LOG_ROOT = entry.ROOT / "outputs" / "libero_agent" / "agent_2"

# every name the loop and the 1A entry take from the 1A controls, hand, texts, scene reader and stand-in
EPISODE_SWAPS: Dict[str, Any] = {
    "DIRECTION": DIRECTION,
    "FingerMotors": FullHand,
    "PROMPT_VERSION": prompt_2.PROMPT_VERSION,
    "system_prompt": prompt_2.system_prompt,
    "prompt_sha1": prompt_2.prompt_sha1,
    "first_message": prompt_2.first_message,
    "turn_message": prompt_2.turn_message,
    "parse_reply": commands_2.parse_reply,
    "Command": commands_2.Command,
    "CommandRunner": VelocityRunner,
    "AgentSpaceMouse": VelocityArm,
    "KeyPlanner": NoKeys,
    "SceneReader": WristSceneReader,
}
ENTRY_SWAPS: Dict[str, Any] = {
    "__doc__": __doc__,
    "DATA_ROOT": DATA_ROOT,
    "SCRIPTED_ROOT": SCRIPTED_ROOT,
    "LOG_ROOT": LOG_ROOT,
    "PROMPT_VERSION": prompt_2.PROMPT_VERSION,
    "system_prompt": prompt_2.system_prompt,
    "prompt_sha1": prompt_2.prompt_sha1,
    "ScriptedAgent": ScriptedFullAgent,
}


def use_2() -> List[Tuple[Any, str, Any]]:
    """Swap the direction 2 pieces into the loop and the 1A entry (this process only); returns what was there."""

    swapped = []
    for module, swaps in ((episode, EPISODE_SWAPS), (entry, ENTRY_SWAPS)):
        for name, value in swaps.items():
            if not hasattr(module, name):
                raise RuntimeError("{} has no {} any more: update use_2".format(module.__name__, name))
            swapped.append((module, name, getattr(module, name)))
            setattr(module, name, value)
    return swapped


def main() -> int:
    use_2()
    return entry.main()


if __name__ == "__main__":
    sys.exit(main())
