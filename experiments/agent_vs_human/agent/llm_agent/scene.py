"""The scene as numbers (``Snapshot``) and as the text the model reads next to the three view images.

Frame for the model: centimetres; x and y as the world (x away from the robot
base, y to the robot's left), z measured up from the support surface (the
floor in libero_object, the table top in libero_spatial). Every task object
and fixture is a world-aligned box around its collision geoms (the planner's
``geom_world_box``), with its number key when it has one (the planner's
targets 1-9, the badges in the views).

Hand: the palm point (the point the arm controller moves; rotations turn
about it), which way the fingers point and the palm faces, the five
fingertips, the 18 finger motors. No contact information (a person in the
simulator cannot feel either): "held" is kept in the snapshot for the
scripted stand-in only and never written into the text.

v2 (2026-11-27): below the fingertips, the object under the hand and where
each fingertip is against it (height against its top and the surface, inside
its outline or how far outside which side), and, when that object is above
another one, how its bottom and outline lie against that one. Worked out from
the same boxes and fingertip points only (the object is picked by the hand's
position, not by the task); a different form of numbers already given.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from wrist_teleop.libero_collection import describe_predicate, tilt_deg
from wrist_teleop.libero_motion_planning import geom_world_box, held_targets, list_targets

ALL_TARGETS = 64  # every object and fixture (the planner's number keys stop at 9)
KEY_TARGETS = 9
CONTAIN_SUFFIX = "_contain_region"
SURFACE_GROUP_M = 0.01  # objects whose bottoms are this close rest on the same surface
OFF_SURFACE_CM = 5.0  # an object whose top is this far below the surface is off the table
TILT_REPORT_DEG = 10.0  # objects turned more than this away from their upright start pose say so
UNDER_HAND_NEAR_CM = 3.0  # the object under the hand: the highest one whose outline is this near the hand's centre,
UNDER_HAND_RADIUS_CM = 10.0  # else the nearest outline within this (horizontally, both),
UNDER_HAND_ABOVE_CM = 2.0  # among the objects whose top is at most this far above the palm point
STACK_TOLERANCE_CM = 0.5  # an object is above another when its bottom is at most this below the other's top
FLAT_CM = 0.5  # a box whose top is this close to the surface is the surface itself (a floor or table geom)
FINGER_NAMES = (("th", "thumb"), ("ff", "index"), ("mf", "middle"), ("rf", "ring"), ("lf", "little"))
# At the start of every attempt (forward mount) the fingers point along world +x, the thumb is on the +y side
# and the palm faces down; these directions turn with the hand.
HOME_FINGERS = np.array([1.0, 0.0, 0.0])
HOME_PALM = np.array([0.0, 0.0, -1.0])


def support_height(bottoms: Sequence[float], tolerance_m: float = SURFACE_GROUP_M) -> float:
    """The height most objects rest on (ties: the lowest such height), from their bottoms (world z, m).

    Not simply the lowest bottom: LIBERO's random placement now and then puts
    an object off the table (libero_spatial task 2, layout 2: the second bowl
    lies on the floor), and that must not move the frame by 90 cm.
    """

    values = sorted(float(v) for v in bottoms)
    if not values:
        return 0.0
    groups = [[values[0]]]
    for value in values[1:]:
        if value - groups[-1][-1] <= tolerance_m:
            groups[-1].append(value)
        else:
            groups.append([value])
    best = max(groups, key=lambda group: (len(group), -group[0]))
    return round(best[0], 3)


@dataclass
class ObjectBox:
    name: str
    kind: str  # "object" or "fixture"
    lower: np.ndarray  # world, m
    upper: np.ndarray
    key: Optional[int] = None  # number key 1-9 of the planner
    held: bool = False  # scripted stand-in only (contact), never shown to the model
    tilt_deg: float = 0.0  # its up axis against the start of the attempt

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.lower + self.upper)

    @property
    def size(self) -> np.ndarray:
        return self.upper - self.lower


@dataclass
class Snapshot:
    """One moment of the scene, world metres; ``cm`` / ``world`` convert to and from the model's frame."""

    objects: List[ObjectBox]
    palm: np.ndarray
    rotation: np.ndarray  # palm site rotation (world from site)
    fingers_dir: np.ndarray
    palm_dir: np.ndarray
    tips: Dict[str, np.ndarray]
    motors: Dict[str, float]
    goal_states: List[List[str]]
    goal_status: List[bool]
    surface_z: float
    base: np.ndarray
    sim_time_s: float = 0.0
    pending: Dict[str, float] = field(default_factory=dict)  # finger motors still moving: name -> goal
    moved: List[str] = field(default_factory=list)  # the human panel's MOVED lines (objects not in the goal)
    held: List[str] = field(default_factory=list)  # scripted stand-in only
    control_rotation: Optional[np.ndarray] = None  # world from SpaceMouse control axes (scripted stand-in only)

    def cm(self, point: Sequence[float]) -> np.ndarray:
        p = np.asarray(point, dtype=np.float64)
        return np.array([100.0 * p[0], 100.0 * p[1], 100.0 * (p[2] - self.surface_z)])

    def world(self, point_cm: Sequence[float]) -> np.ndarray:
        p = np.asarray(point_cm, dtype=np.float64)
        return np.array([p[0] / 100.0, p[1] / 100.0, p[2] / 100.0 + self.surface_z])

    def obj(self, name: str) -> Optional[ObjectBox]:
        return next((o for o in self.objects if o.name == name), None)

    def key_of(self, name: str) -> Optional[int]:
        found = self.obj(name)
        return None if found is None else found.key


class SceneReader:
    """Reads snapshots of the current model (rebuild after every reset: robosuite 1.4 rebuilds the model)."""

    def __init__(self, env: Any, composer: Any, planner_scene: Any, home_rot: np.ndarray) -> None:
        import mujoco

        self.env, self.composer = env, composer
        self.model = env.sim.model._model
        self.targets = list_targets(env, ALL_TARGETS)
        self.hand_geoms = set(planner_scene.hand_geoms)
        self.fingertips = planner_scene.fingertips
        self.home_rot = np.asarray(home_rot, dtype=np.float64).reshape(3, 3).copy()
        base = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot0_base"))
        self.base = np.array(env.sim.data._data.xpos[base], dtype=np.float64) if base >= 0 else np.zeros(3)
        # Start poses (made after the objects settled): tilt is measured against them.
        self._start_rot = {t.name: np.array(self.data.xmat[t.root_body], dtype=np.float64).reshape(3, 3)
                           for t in self.targets if t.root_body >= 0}
        boxes = self.boxes()
        # Movable objects rest on the support surface at the start (fixtures may sink into it).
        resting = [b.lower[2] for b in boxes if b.kind == "object"] or [b.lower[2] for b in boxes]
        self.surface_z = support_height(resting)

    @property
    def data(self) -> Any:
        return self.env.sim.data._data

    def boxes(self) -> List[ObjectBox]:
        out = []
        for target in self.targets:
            box = geom_world_box(self.model, self.data, target.geoms)
            if box is not None:
                start = self._start_rot.get(target.name)
                tilt = 0.0 if start is None else tilt_deg(start, self.data.xmat[target.root_body])
                out.append(ObjectBox(target.name, target.kind, np.asarray(box.lower), np.asarray(box.upper),
                                     key=target.number if target.number <= KEY_TARGETS else None, tilt_deg=tilt))
        return out

    def held(self) -> List[str]:
        model = self.model
        return [t.name for t in held_targets(model, self.data, self.targets, self.hand_geoms,
                                             lambda g: int(model.geom_bodyid[g]))]

    def snapshot(self, hand: Any, goal_states: Sequence[Sequence[Any]], goal_status: Sequence[bool],
                 moved: Sequence[str] = (), control_rotation: Optional[np.ndarray] = None) -> Snapshot:
        boxes = self.boxes()
        held = self.held()
        for box in boxes:
            box.held = box.name in held
        palm, rot = self.composer.ee_pose()
        turn = np.asarray(rot, dtype=np.float64) @ self.home_rot.T
        tips = {key: np.asarray(value, dtype=np.float64) for key, value in self.fingertips.tips(self.data).items()}
        return Snapshot(
            objects=boxes, palm=np.asarray(palm, dtype=np.float64), rotation=np.asarray(rot, dtype=np.float64),
            fingers_dir=turn @ HOME_FINGERS, palm_dir=turn @ HOME_PALM, tips=tips, motors=hand.state(),
            pending=hand.pending(), goal_states=[[str(v) for v in state] for state in goal_states],
            goal_status=[bool(v) for v in goal_status], surface_z=self.surface_z, base=self.base.copy(),
            sim_time_s=float(self.data.time), moved=list(moved), held=held,
            control_rotation=None if control_rotation is None else np.asarray(control_rotation, dtype=np.float64),
        )


# ------------------------------------------------------------------ text
def _n(value: float) -> str:
    text = "{:.1f}".format(float(value))
    return "0.0" if text == "-0.0" else text


def _v(vector: Sequence[float]) -> str:
    return "({})".format(", ".join("{:.2f}".format(float(v)) if abs(float(v)) >= 0.005 else "0.00" for v in vector))


def goal_text(state: Sequence[str]) -> str:
    """A goal condition with the region spelled out: ``x in basket_1_contain_region (inside basket_1)``."""

    line = describe_predicate(state)
    notes = ["inside " + arg[:-len(CONTAIN_SUFFIX)] for arg in state[1:] if str(arg).endswith(CONTAIN_SUFFIX)]
    return line + (" ({})".format(", ".join(notes)) if notes else "")


def object_line(obj: ObjectBox, snap: Snapshot) -> str:
    centre = snap.cm(obj.center)
    bottom, top = 100.0 * (obj.lower[2] - snap.surface_z), 100.0 * (obj.upper[2] - snap.surface_z)
    size = 100.0 * obj.size
    off = " | off the table, out of reach" if top < -OFF_SURFACE_CM else ""
    tilt = " | tilted {:.0f} deg".format(obj.tilt_deg) if obj.tilt_deg > TILT_REPORT_DEG else ""
    key = " [key {}]".format(obj.key) if obj.key is not None else ""
    return "- {}{}{}: x {} y {} | z {}..{} | size {} x {}{}{}".format(
        obj.name, key, " (fixture)" if obj.kind == "fixture" else "", _n(centre[0]), _n(centre[1]), _n(bottom),
        _n(top), _n(size[0]), _n(size[1]), tilt, off)


# ------------------------------------------------------------------ the object under the hand (v2)
def _top_cm(obj: ObjectBox, snap: Snapshot) -> float:
    return 100.0 * (float(obj.upper[2]) - snap.surface_z)


def _bottom_cm(obj: ObjectBox, snap: Snapshot) -> float:
    return 100.0 * (float(obj.lower[2]) - snap.surface_z)


def _outside(value: float, lower: float, upper: float) -> float:
    """How far ``value`` lies beyond [lower, upper]: + past the upper end, - past the lower end, 0 within."""
    return value - upper if value > upper else value - lower if value < lower else 0.0


def _interval_gap(lower: float, upper: float, other_lower: float, other_upper: float) -> float:
    """How far [lower, upper] lies beyond [other_lower, other_upper]: + past its upper end, - past its lower end, 0
    when the two overlap."""
    return lower - other_upper if lower > other_upper else upper - other_lower if upper < other_lower else 0.0


def _sides(dx: float, dy: float) -> str:
    """``1.2 cm outside its +x side and 0.4 cm outside its -y side`` (empty when within along both)."""
    return " and ".join("{} cm outside its {}{} side".format(_n(abs(d)), "+" if d > 0 else "-", axis)
                        for d, axis in ((dx, "x"), (dy, "y")) if round(abs(d), 1) > 0.0)


def _height(dz: float, what: str) -> str:
    if round(abs(dz), 1) == 0.0:
        return "level with " + what
    return "{} cm {} {}".format(_n(abs(dz)), "below" if dz < 0.0 else "above", what)


def _outline_cm(obj: ObjectBox) -> Tuple[np.ndarray, np.ndarray]:
    return 100.0 * np.asarray(obj.lower[:2], dtype=np.float64), 100.0 * np.asarray(obj.upper[:2], dtype=np.float64)


def hand_centre_cm(snap: Snapshot) -> np.ndarray:
    """The mean of the palm point and the five fingertips (cm): where the hand is, fingers included (with the
    forward mount the fingertips reach well ahead of the palm point)."""

    points = [snap.cm(snap.palm)] + [snap.cm(snap.tips[key]) for key, _name in FINGER_NAMES if key in snap.tips]
    return np.mean(points, axis=0)


def under_hand(snap: Snapshot) -> Optional[ObjectBox]:
    """The object under the hand, by position only (never by the task).

    Candidates: the boxes whose top is at most ``UNDER_HAND_ABOVE_CM`` above
    the palm point (the surface itself and objects off the table left out).
    Of those whose outline lies within ``UNDER_HAND_NEAR_CM`` of the hand's
    centre horizontally, the one with the highest top (the first thing below
    the hand: an object between the fingers before the basket under it);
    if there is none, the nearest outline within ``UNDER_HAND_RADIUS_CM``.
    """

    palm = snap.cm(snap.palm)
    centre = hand_centre_cm(snap)
    near: List[Tuple[float, ObjectBox]] = []
    farther: List[Tuple[float, float, ObjectBox]] = []
    for obj in snap.objects:
        top = _top_cm(obj, snap)
        if top <= FLAT_CM or top > palm[2] + UNDER_HAND_ABOVE_CM:
            continue
        lower, upper = _outline_cm(obj)
        gap = math.hypot(_outside(centre[0], lower[0], upper[0]), _outside(centre[1], lower[1], upper[1]))
        if gap <= UNDER_HAND_NEAR_CM:
            near.append((-top, obj))
        elif gap <= UNDER_HAND_RADIUS_CM:
            farther.append((gap, -top, obj))
    if near:
        return min(near, key=lambda item: item[0])[1]
    if farther:
        return min(farther, key=lambda item: (item[0], item[1]))[2]
    return None


def below_object(obj: ObjectBox, snap: Snapshot) -> Optional[ObjectBox]:
    """The object right below ``obj``: its top at most ``STACK_TOLERANCE_CM`` above obj's bottom, the outlines
    nearest to each other (within ``UNDER_HAND_RADIUS_CM``); ties: the highest top."""

    bottom = _bottom_cm(obj, snap)
    lower, upper = _outline_cm(obj)
    best: Optional[ObjectBox] = None
    best_key: Optional[Tuple[float, float]] = None
    for other in snap.objects:
        top = _top_cm(other, snap)
        if other is obj or top <= FLAT_CM or top > bottom + STACK_TOLERANCE_CM:
            continue
        other_lower, other_upper = _outline_cm(other)
        gap = math.hypot(_interval_gap(lower[0], upper[0], other_lower[0], other_upper[0]),
                         _interval_gap(lower[1], upper[1], other_lower[1], other_upper[1]))
        if gap > UNDER_HAND_RADIUS_CM:
            continue
        key = (round(gap, 3), -top)
        if best_key is None or key < best_key:
            best, best_key = other, key
    return best


def relation_lines(snap: Snapshot) -> List[str]:
    """Where the fingertips are against the object under the hand (and that object against the one below it)."""

    obj = under_hand(snap)
    if obj is None:
        return ["under the hand: no object within {:g} cm".format(UNDER_HAND_RADIUS_CM)]
    top = _top_cm(obj, snap)
    lower, upper = _outline_cm(obj)
    lines = ["under the hand: {} (top z {})".format(obj.name, _n(top))]
    for key, name in FINGER_NAMES:
        if key not in snap.tips:
            continue
        tip = snap.cm(snap.tips[key])
        where = _sides(_outside(tip[0], lower[0], upper[0]), _outside(tip[1], lower[1], upper[1]))
        lines.append("- {} tip: {}, {}; {}".format(name, _height(tip[2] - top, "its top"),
                                                   _height(tip[2], "the surface"), where or "inside its outline"))
    other = below_object(obj, snap)
    if other is not None:
        other_lower, other_upper = _outline_cm(other)
        dx = _interval_gap(lower[0], upper[0], other_lower[0], other_upper[0])
        dy = _interval_gap(lower[1], upper[1], other_lower[1], other_upper[1])
        apart = _sides(dx, dy)
        if apart:
            outline = "is " + apart
        elif np.all(lower >= other_lower - 0.05) and np.all(upper <= other_upper + 0.05):
            outline = "is inside its outline"
        else:
            outline = "overlaps its outline"
        lines.append("below {}: {} (top z {}) - the bottom of {} is {}; the outline of {} {}".format(
            obj.name, other.name, _n(_top_cm(other, snap)), obj.name,
            _height(_bottom_cm(obj, snap) - _top_cm(other, snap), "its top"), obj.name, outline))
    return lines


def hand_lines(snap: Snapshot) -> List[str]:
    palm = snap.cm(snap.palm)
    lines = ["hand: palm point x {} y {} z {} | fingers point {} | palm faces {}".format(
        _n(palm[0]), _n(palm[1]), _n(palm[2]), _v(snap.fingers_dir), _v(snap.palm_dir))]
    tips = []
    for key, name in FINGER_NAMES:
        if key in snap.tips:
            p = snap.cm(snap.tips[key])
            tips.append("{} {} {} {}".format(name, _n(p[0]), _n(p[1]), _n(p[2])))
    lines.append("fingertips x y z: " + " | ".join(tips))
    lines += relation_lines(snap)
    lines.append("finger motors: " + ", ".join("{} {:.2f}".format(k, v) for k, v in snap.motors.items()))
    if snap.pending:
        lines.append("still moving: " + ", ".join("{} -> {:.2f}".format(k, v) for k, v in snap.pending.items()))
    return lines


def observation_text(snap: Snapshot) -> str:
    lines = ["objects (x, y = centre; z = bottom..top; size = x by y), cm:"]
    lines += [object_line(obj, snap) for obj in snap.objects]
    lines += hand_lines(snap)
    lines += ["goal: {} -> {}".format(goal_text(state), "MET" if ok else "not met")
              for state, ok in zip(snap.goal_states, snap.goal_status)]
    if snap.moved:
        lines.append("moved (not part of the goal): " + "; ".join(snap.moved))
    return "\n".join(lines)
