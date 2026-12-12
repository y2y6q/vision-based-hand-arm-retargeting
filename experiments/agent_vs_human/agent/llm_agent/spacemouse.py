"""The agent's six SpaceMouse numbers -> the human entry's own mapping program (``wrist_teleop.mapper``).

Same config file, same speed scales as ``run_libero_collect``'s defaults (arm
3.0, rotation 2.0, sim speed 1), same ``SixDofMapper``: dead zone and release
dead zone, EMA 0.35, dominant coupling (translation or rotation, the stronger
group only), axis snap, scale and clamp, camera frame bound to the main view.
A number of -1..1 stands for the normalized device reading, so it enters the
mapper as ``value * raw_range`` (the raw counts the device would report).

Left out, because they belong to the physical device: the HID read, zero-offset
calibration, the neutral lock / keep-neutral layer and disconnect handling.
The human loop also multiplies the delta by ``clip(loop period * 20 Hz, 1, 2)``
to make up for a late tick; the agent's ticks are exact, so that factor is 1.

Checked 2026-11-27 in the simulator (forward mount, libero_object, main view
bound): +1 on number 1 moves the hand right in the main view, number 2 toward
the main camera (horizontally), number 3 down; number 4 tilts about the main
view's left-right axis (far side up), number 5 rolls counter-clockwise as seen
in the main view, number 6 turns clockwise seen from above. Full push of one
axis: 18 cm/s and 57 deg/s.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from wrist_teleop.config import WristConfig
from wrist_teleop.libero_planner_teleop import arm_config_for_speeds
from wrist_teleop.libero_spatial_teleop import LIBERO_ARM_ROTATION_SPEED_SCALE, LIBERO_ARM_TRANSLATION_SPEED_SCALE
from wrist_teleop.mapper import SixDofMapper

SIM_SPEED = 1.0  # the collection entry's real time


class AgentSpaceMouse:
    def __init__(self, config: WristConfig, arm_speed: float = LIBERO_ARM_TRANSLATION_SPEED_SCALE,
                 rotation_speed: float = LIBERO_ARM_ROTATION_SPEED_SCALE) -> None:
        self.arm_speed, self.rotation_speed = float(arm_speed), float(rotation_speed)
        self.config = arm_config_for_speeds(config, self.arm_speed, self.rotation_speed, SIM_SPEED)
        self.mapper = SixDofMapper(self.config)
        self.raw_ranges = np.asarray(self.config.raw_ranges, dtype=np.float64)

    def bind_camera(self, env: Any, camera_name: str) -> Dict[str, Any]:
        """After the views set the main camera (every new layout), as the human entry's ``rebind``."""
        return self.mapper.set_camera_from_sim(env, camera_name)

    def reset(self) -> None:
        self.mapper.reset()

    def raw_axes(self, values: Any) -> np.ndarray:
        return np.clip(np.asarray(values, dtype=np.float64).reshape(6), -1.0, 1.0) * self.raw_ranges

    def map(self, values: Any) -> Tuple[np.ndarray, np.ndarray]:
        """(OSC world delta for this tick, the raw device-equivalent axes)."""
        raw = self.raw_axes(values)
        return self.mapper.map(raw, valid=True), raw

    def full_speeds(self, control_hz: float) -> Tuple[float, float]:
        """Single-axis full-push speeds: (m/s, rad/s)."""
        return (self.config.translation_scale_m * float(control_hz), self.config.rotation_scale_rad * float(control_hz))

    def describe(self) -> Dict[str, Any]:
        cfg = self.config
        return {"mapper": "wrist_teleop.mapper.SixDofMapper", "arm_speed_scale": self.arm_speed,
                "rotation_speed_scale": self.rotation_speed, "translation_scale_m": cfg.translation_scale_m,
                "rotation_scale_rad": cfg.rotation_scale_rad, "max_translation_delta_m": cfg.max_translation_delta_m,
                "max_rotation_delta_rad": cfg.max_rotation_delta_rad, "deadzone": [cfg.translation_deadzone,
                                                                                   cfg.rotation_deadzone],
                "release_deadzone": [cfg.translation_release_deadzone, cfg.rotation_release_deadzone],
                "smoothing_alpha": cfg.smoothing_alpha, "motion_coupling": cfg.motion_coupling,
                "axis_snap_ratio": cfg.axis_snap_ratio, "control_frame": self.mapper.describe_control_frame(),
                "left_out": ["HID read", "zero-offset calibration", "neutral lock / keep-neutral", "disconnect"]}
