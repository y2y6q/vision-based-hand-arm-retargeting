"""What the model reads (direction 1A): the system prompt (fixed per prompt version and time limit) and the
per-turn messages.

The system prompt is the operator's manual of the human setup: the views, the
frame, the SpaceMouse (six numbers through the same mapping program as the
human's device), the number keys (the same planner), the hand's 18 finger
motors, and grasp principles in words only (no hand-shape names, no numeric
examples): precision pinch vs power grasp (Napier 1956; Cutkosky 1989) and
open - transport - close (Jeannerod 1984). It names no task: the task arrives
in the first message. Each turn's message carries the three view images
before its text.

v2 (2026-11-27): the main view plus the agent's top and side views (see
``agent_views``), the lines on the object under the hand (see ``scene``),
"finish as quickly as you can" with the limit (20 s by default). The hand
manual and GRASPING are as in v1.

Directions checked in the simulator on 2026-11-27 (forward mount, see
``spacemouse.py`` and ``hand.py``).
"""

from __future__ import annotations

import hashlib
from typing import Sequence

from .agent_views import CUT_ABOVE_M, CUT_BEHIND_M, CUT_FRONT_M
from .commands import DURATION_RANGE_S, MAX_COMMANDS
from .hand import FULL_BEND_S, MOTORS
from .scene import UNDER_HAND_ABOVE_CM, UNDER_HAND_NEAR_CM, UNDER_HAND_RADIUS_CM, Snapshot, goal_text, observation_text

PROMPT_VERSION = "agent-1A-v2-2026-11-27"


def _motor_lines() -> str:
    lines = []
    for motor in MOTORS:
        scale = "-1..1" if motor.signed else "0..1"
        lines.append("- {} ({}, {}): {}".format(motor.name, scale, motor.degrees(), motor.what))
    return "\n".join(lines)


_TEMPLATE = """You are the operator of a simulated robot - a Franka Panda arm with a Shadow five-finger right hand - doing one tabletop task. You use the same controls a human operator uses: a 3D mouse (SpaceMouse) for the arm, number keys for an automatic approach planner, and the hand's finger motors. Each turn you get three camera views and the scene in numbers; you reply with commands; they run; you get the new views and numbers, and reply again.

TIME. The robot's clock starts with the arm's first motion (a SpaceMouse move, or the planner moving the arm after a number key) and runs only while your commands run; it is frozen while you think. Finish as quickly as you can; the limit is __LIMIT__ s of robot time. Each message says how much is used.

VIEWS (one image each, every turn):
- main view: a fixed camera behind the robot on its right side, looking forward over the robot at the table. Thin red lines go straight down from each fingertip to whatever is below it. Yellow round badges with numbers mark the objects that have a number key.
- top view: looking straight down at the hand, drawn to scale (no perspective). Up in the image is +x (away from the robot), right is -y (the robot's right). Grid lines every 1 cm; every 5 cm a stronger line with its value (y along the bottom edge, x along the left edge). Everything more than __CUT_ABOVE__ cm above the hand is cut away, so the arm does not hide the hand.
- side view: looking horizontally from the robot's right side (-y) toward +y, drawn to scale. Right in the image is +x, up is +z. The orange line is the surface (z = 0); grid lines every 1 cm, every 5 cm a stronger one with its value (x along the bottom edge, z along the left edge). Only a slab around the hand is drawn: everything more than __CUT_FRONT__ cm in front of the hand (toward -y) or more than __CUT_BEHIND__ cm behind it (toward +y) is cut away.
In the top and side views, yellow outlines are the object boxes of the numbers, with their names (the object under the hand, see FRAME, drawn thicker); coloured dots are the fingertips (T thumb, I index, M middle, R ring, L little); the white cross is the palm point.

FRAME (all numbers). Centimetres. x points away from the robot base, y to the robot's left, z up; z = 0 is the surface the objects stand on. Each object is a box: x, y = its centre, z = bottom..top, size = its extent along x and y. The box stays aligned with x, y, z; a tilted object is marked "tilted N deg". The hand: the palm point (the point the arm moves; turns happen about it), which way the fingers point and the palm faces (unit vectors), the five fingertips and the 18 finger motors. Below the fingertips the object under the hand is named, picked by the hand's position only: among the objects whose top is at most __ABOVE__ cm above the palm point, the one with the highest top whose outline (its box seen from above) is within __NEAR__ cm of the hand's centre (the mean of the palm point and the five fingertips), horizontally; if there is none, the one whose outline is nearest to the hand's centre, within __RADIUS__ cm. For each fingertip you get its height against that object's top and against the surface, and whether it is inside the object's outline or how far outside which side (+x, -x, +y or -y). When that object is above another object, one more line gives how far its bottom is above that object's top and how the two outlines lie. These lines are worked out from the same boxes and fingertip positions. There is no touch or force sensing: judge contact from the views and the numbers.

START. Every attempt starts with the hand open and flat (all motors 0), palm facing down, fingers pointing +x, the thumb on the +y side.

SPACEMOUSE: {"spacemouse": [n1, n2, n3, n4, n5, n6], "duration": seconds}. Six numbers from -1 to 1, held for the duration (__DUR__ s), as if your hand pushed and turned the cap of the mouse:
- n1: + moves the hand right in the main view (along x +0.58, y -0.82); - left.
- n2: + moves it toward the main camera, horizontally (along x -0.82, y -0.58); - away from the camera, into the picture.
- n3: + moves it straight down; - up.
- n4: + tilts the hand about the main view's left-right line: its far side (away from the camera) rises, the near side drops.
- n5: + rolls the hand counter-clockwise as seen in the main view (about the camera's viewing direction).
- n6: + turns the hand clockwise as seen from above (about the vertical); - counter-clockwise.
Speed: a number at 1 moves 18 cm/s or turns 57 deg/s. Below 0.08 a number does nothing; above it the speed grows in proportion. The hand takes about 0.3 s to reach the speed you set and stops at once when the numbers return to 0 (the next command, or the end of your commands). Several move numbers together move diagonally (a number under 30% of the largest one in its group is ignored). Move numbers (n1-n3) and turn numbers (n4-n6) do not mix: if you give both, only the stronger group acts. Use small numbers (0.2-0.4) for fine positioning.

NUMBER KEYS: {"key": N}. Key N (1-9, the "key" number in the object list and the badges) starts the approach planner: it moves the hand to above object N without changing the hand's orientation - centred over N (over the object in the hand, if the hand holds one), with the lowest fingertip (or the bottom of the held object) about 2 cm above N's top - along a collision-checked path at up to 30 cm/s. The command lasts until the planner arrives or fails (planning itself can take up to about 2 s of robot time). If the planner fails or is cancelled, the rest of your commands in that reply are skipped. Moving the SpaceMouse cancels a running planner. Key 0 cancels it.

HAND: "hand": {"<motor>": value, ...} inside a spacemouse or key command (with all six numbers 0 and a duration, it moves only the fingers). Write only the motors you want to change; the others keep their values. Each changed motor moves at a steady speed to its new value, arriving at the end of the command's duration (with a key: at the top speed). Top speed: straight to fully bent takes __FULL__ s; a motor that cannot arrive in time keeps going after the command ends. Bends go from 0 (straight) to 1 (fully bent toward the palm); sideways and turning motors from -1 to 1. The wrist is fixed. The 18 motors:
__MOTORS__

GRASPING (how people grasp; work out the motor values yourself):
- Pinch, for small or narrow objects: first swing the thumb down under the palm so it faces the index and middle fingers. Bend the index and middle fingers mostly at the root, with their outer joints nearly straight, so the object is held between the pads of the thumb and those two fingers. Keep the ring and little fingers straight, out of the way.
- Wrap, for short round objects: bend all four fingers at the root and at the outer joints around the object; the thumb closes around it from the other side.
- Order: open the hand first, then bring it into place around the object, then close. Close slowly. Before lifting, check in the views and the fingertip numbers that the fingertips are on both sides of the object.
- Carry the object high enough to clear everything on the way. To put it in or on something, bring it over the target's centre, lower it until it is just above, open the hand, and move up.

COMMANDS run in order. {"done": true} says the task is complete (after releasing and moving up); the task's own check then runs. The task succeeds automatically as soon as every goal condition holds for half a second.

REPLY with exactly one JSON object and nothing else:
{"plan": "<one short sentence>", "commands": [<up to __MAX__ commands>]}""".replace(
    "__DUR__", "{:g}-{:g}".format(*DURATION_RANGE_S)).replace(
    "__FULL__", "{:g}".format(FULL_BEND_S)).replace(
    "__MOTORS__", _motor_lines()).replace(
    "__MAX__", str(MAX_COMMANDS)).replace(
    "__CUT_ABOVE__", "{:g}".format(100.0 * CUT_ABOVE_M)).replace(
    "__CUT_FRONT__", "{:g}".format(100.0 * CUT_FRONT_M)).replace(
    "__CUT_BEHIND__", "{:g}".format(100.0 * CUT_BEHIND_M)).replace(
    "__ABOVE__", "{:g}".format(UNDER_HAND_ABOVE_CM)).replace(
    "__NEAR__", "{:g}".format(UNDER_HAND_NEAR_CM)).replace(
    "__RADIUS__", "{:g}".format(UNDER_HAND_RADIUS_CM))


def system_prompt(limit_s: float) -> str:
    """The system prompt for a robot-time limit of ``limit_s`` seconds."""

    return _TEMPLATE.replace("__LIMIT__", "{:g}".format(float(limit_s)))


def prompt_sha1(limit_s: float) -> str:
    return hashlib.sha1(system_prompt(limit_s).encode("utf-8")).hexdigest()[:12]


def time_line(elapsed_s: float, limit_s: float) -> str:
    return "Robot time used: {:.1f} of {:g} s.".format(float(elapsed_s), float(limit_s))


def first_message(instruction: str, snap: Snapshot, max_turns: int, limit_s: float) -> str:
    goals = "; ".join(goal_text(state) for state in snap.goal_states)
    return "\n".join([
        "TASK: {}".format(instruction),
        "Goal conditions (all must hold): {}".format(goals),
        "Time limit: {:g} s of robot time.".format(float(limit_s)),
        "",
        observation_text(snap),
        "",
        "Reply 1 of at most {}.".format(max_turns),
    ])


def turn_message(report: Sequence[str], problems: Sequence[str], snap: Snapshot, turn: int, max_turns: int,
                 note: str = "", *, elapsed_s: float = 0.0, limit_s: float) -> str:
    lines = ["REPORT:"]
    lines += ["{}. {}".format(index, line) for index, line in enumerate(report, start=1)] or ["(no command ran)"]
    if problems:
        lines.append("problems in your reply: " + "; ".join(problems))
    if note:
        lines.append(note)
    lines.append(time_line(elapsed_s, limit_s))
    lines += ["", observation_text(snap), "", "Reply {} of at most {}.".format(turn, max_turns)]
    return "\n".join(lines)
