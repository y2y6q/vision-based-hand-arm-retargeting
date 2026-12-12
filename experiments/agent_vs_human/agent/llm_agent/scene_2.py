"""Direction 2 snapshots: the 1A scene reader, with the hand's directions taken from the palm itself.

The arm's control site (the "palm point") sits on the flange mount (rigid TCP): with the wrist straight it is where
the palm is, but the wrist motors (free in direction 2) turn the palm and fingers around it while the site stays.
1A reads "which way the fingers point and the palm faces" from the site's rotation, which in 1A always equals the
hand's (the wrist is fixed). Here the same two directions are read from the palm body (``gripper0_rh_palm``):
the palm's turn since the attempt's start applied to the same start directions. With the wrist straight this gives
the 1A numbers; with it bent it gives where the fingers and palm really point. Everything else is the 1A reader.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from .scene import HOME_FINGERS, HOME_PALM, SceneReader, Snapshot

PALM_BODY = "gripper0_rh_palm"


class WristSceneReader(SceneReader):
    def __init__(self, env: Any, composer: Any, planner_scene: Any, home_rot: np.ndarray) -> None:
        super().__init__(env, composer, planner_scene, home_rot)
        self.palm_body = int(env.sim.model.body_name2id(PALM_BODY))
        self.palm_home = self.palm_rotation()  # read right after the settle, wrist straight

    def palm_rotation(self) -> np.ndarray:
        return np.array(self.data.xmat[self.palm_body], dtype=np.float64).reshape(3, 3)

    def snapshot(self, hand: Any, goal_states: Sequence[Sequence[Any]], goal_status: Sequence[bool],
                 moved: Sequence[str] = (), control_rotation: Optional[np.ndarray] = None) -> Snapshot:
        snap = super().snapshot(hand, goal_states, goal_status, moved, control_rotation)
        turn = self.palm_rotation() @ self.palm_home.T
        snap.fingers_dir, snap.palm_dir = turn @ HOME_FINGERS, turn @ HOME_PALM
        return snap
