"""The human entry's ``DemoRecorder`` with a third arm owner, ``agent``, and two agent columns.

Same arrays, same meaning, same file writer as the human demos
(``libero_shadow_teleop_demo_v2``), so the offline builder reads both. In a
direction-1A agent demo:
  control/arm_owner        1 ("planner") while the planner drives the arm after a number key, as in the human
                           data; 2 ("agent") otherwise (the agent's SpaceMouse numbers; 0 stays the human's)
  human/spacemouse_axes    the agent's six numbers as raw device counts (number x raw range), as the device gives
  human/arm_delta          the mapper's output, as in the human data
  human/hand_targets       the 20 Shadow targets the agent's finger motors gave
  human/spacemouse_buttons False; human/hand_valid True; human/mano_landmarks NaN
  agent/turn               which model reply the step's command came from (1, 2, ...)
  agent/command            that command's index within the reply (1, 2, ...; 0 = the success check after done)
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from wrist_teleop.libero_collection import ARM_OWNERS, DemoRecorder, _fixed

AGENT_ARM_OWNERS = tuple(ARM_OWNERS) + ("agent",)


class AgentDemoRecorder(DemoRecorder):
    def clear(self) -> None:
        super().clear()
        self._rows["agent/turn"] = []
        self._rows["agent/command"] = []

    @property
    def agent_steps(self) -> int:
        code = AGENT_ARM_OWNERS.index("agent")
        return sum(1 for owner in self._rows["control/arm_owner"] if owner == code)

    def append_agent(self, *, state: Any, action: Any, success: bool, goal_status: Sequence[bool], moving: bool,
                     owner: str, raw_axes: Any, arm_delta: Any, hand_targets: Any, turn: int, command: int,
                     wall_s: float, sim_s: float) -> None:
        if owner not in ("planner", "agent"):
            raise ValueError("an agent step is driven by the planner or the agent, not {!r}".format(owner))
        status = [bool(value) for value in goal_status]
        if len(status) != self.goal_count:
            raise ValueError("goal status has {} entries, the task has {}".format(len(status), self.goal_count))
        rows = self._rows
        rows["actions"].append(np.asarray(action, dtype=np.float64).copy())
        rows["states"].append(np.asarray(state, dtype=np.float64).copy())
        rows["success"].append(bool(success))
        rows["goal_status"].append(status)
        rows["human/spacemouse_axes"].append(_fixed(raw_axes, (6,)))
        rows["human/spacemouse_buttons"].append([False] * 8)
        rows["human/arm_delta"].append(_fixed(arm_delta, (6,)))
        rows["human/hand_targets"].append(_fixed(hand_targets, (self.hand_dof,)))
        rows["human/hand_valid"].append(True)
        rows["human/mano_landmarks"].append(np.full((21, 3), np.nan, dtype=np.float32))
        rows["control/arm_owner"].append(AGENT_ARM_OWNERS.index(owner))
        rows["time/wall_s"].append(float(wall_s))
        rows["time/sim_s"].append(float(sim_s))
        rows["agent/turn"].append(int(turn))
        rows["agent/command"].append(int(command))
        if moving and self.first_input_step is None:
            self.first_input_step, self.first_input_wall_s = self.steps - 1, float(wall_s)

    def arrays(self, final_state: Any) -> dict:
        out = super().arrays(final_state)
        out["agent/turn"] = np.asarray(self._rows["agent/turn"], dtype=np.int16)
        out["agent/command"] = np.asarray(self._rows["agent/command"], dtype=np.int16)
        return out
