"""Offline tests of the direction-1A agent package (no simulator window, no Claude).

Parsing and clipping, finger motor motion and speed limit, the agent's
SpaceMouse path against the human mapper, number keys and the planner,
recorder owner codes, view images (v2: the main view, then the top and side
views: pixel math, drawing, an OpenGL render when there is a display), CLI
protocol (images included), texts (v2: the object under the hand, 20 s).
"""

from __future__ import annotations

import base64
import dataclasses
import json
import math
from pathlib import Path
import sys
import textwrap
import threading
from types import SimpleNamespace

import numpy as np
import pytest

AGENT_DIR = Path(__file__).resolve().parents[1]
ROOT = AGENT_DIR.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AGENT_DIR))
sys.path.insert(0, str(AGENT_DIR.parent))

from llm_agent import claude_cli  # noqa: E402
from llm_agent.agent_views import (  # noqa: E402
    BACKGROUND_RGB, CUT_ABOVE_M, CUT_BEHIND_M, CUT_FRONT_M, OUTLINE_RGB, SIDE_ABOVE_HAND_M, SIDE_BELOW_SURFACE_M, SIDE_MIN_EXTENT_M, SURFACE_RGB,
    TIP_STYLE, VIEWS as AGENT_VIEWS, AgentViews, OrthoFrame, OrthoRenderer, _grid, draw_side, draw_top, scene_option,
    side_frame, top_frame)
from llm_agent.claude_cli import (  # noqa: E402
    ClaudeSession, LlmTurnFailed, LlmUnavailable, classify_error, find_claude_cli, model_usage_totals)
from llm_agent.commands import (  # noqa: E402
    DURATION_RANGE_S, MAX_COMMANDS, Command, extract_json_object, parse_reply)
from llm_agent.episode import AGENT_CSV_FIELDS, MAX_SIM_S, AgentAttemptTable  # noqa: E402
from llm_agent.executor import CommandRunner  # noqa: E402
from llm_agent.hand import ACTUATORS, FULL_BEND_S, MOTOR_NAMES, MOTORS, FingerMotors  # noqa: E402
from llm_agent.prompt import PROMPT_VERSION, first_message, prompt_sha1, system_prompt, turn_message  # noqa: E402
from llm_agent.recorder import AGENT_ARM_OWNERS, AgentDemoRecorder  # noqa: E402
from llm_agent.scene import (  # noqa: E402
    ObjectBox, Snapshot, goal_text, hand_centre_cm, observation_text, relation_lines, support_height, under_hand)
from llm_agent.scripted import PINCH_READY, ScriptedAgent, destination, spacemouse_for  # noqa: E402
from llm_agent.spacemouse import AgentSpaceMouse  # noqa: E402
from llm_agent.views import AGENT_VIEW_NAMES, VIEW_ORDER, ViewImage, capture_views, encode_png, scaled  # noqa: E402
from wrist_teleop.config import WristConfig  # noqa: E402
from wrist_teleop.libero_planner_teleop import arm_config_for_speeds  # noqa: E402
from wrist_teleop.libero_spatial_teleop import (  # noqa: E402
    LIBERO_ARM_ROTATION_SPEED_SCALE, LIBERO_ARM_TRANSLATION_SPEED_SCALE)
from wrist_teleop.mapper import SixDofMapper  # noqa: E402

CONFIG = ROOT / "configs" / "spacemouse_wrist.json"
DT = 0.05


# ------------------------------------------------------------------ parsing
def test_extract_json_handles_fences_braces_in_strings_and_junk():
    assert extract_json_object('```json\n{"plan": "a {b}", "commands": []}\n```') == {"plan": "a {b}", "commands": []}
    assert extract_json_object('I think {not json} then {"x": {"y": 1}}') == {"x": {"y": 1}}
    assert extract_json_object('{"s": "quote \\" and } brace"}') == {"s": 'quote " and } brace'}
    assert extract_json_object("no object here") is None
    assert extract_json_object("[1, 2]") is None


def test_parse_reply_reads_every_command_kind():
    reply = parse_reply(json.dumps({"plan": "  go   to the  ketchup ", "commands": [
        {"spacemouse": [0.5, 0, -0.2, 0, 0, 0], "duration": 0.6},
        {"spacemouse": [0, 0, 0, 0, 0, 0], "hand": {"thumb_swing": 1, "index_base_bend": 0.5}, "duration": 0.4},
        {"hand": {"middle_base_bend": 0.3}, "duration": 1.0},  # hand only: SpaceMouse 0 for the duration
        {"key": 3, "hand": {"thumb_rotate": -0.5}},
        {"key": 0},
        {"done": True},
    ]}))
    assert reply.readable and not reply.problems and reply.plan == "go to the ketchup"
    kinds = [c.kind for c in reply.commands]
    assert kinds == ["spacemouse", "spacemouse", "spacemouse", "key", "key", "done"] and reply.done
    first, second, third, key = reply.commands[:4]
    assert first.spacemouse == (0.5, 0.0, -0.2, 0.0, 0.0, 0.0) and first.duration_s == 0.6 and first.ticks == 12
    assert second.hand == {"thumb_swing": 1.0, "index_base_bend": 0.5}
    assert third.spacemouse == (0.0,) * 6 and third.hand == {"middle_base_bend": 0.3} and third.ticks == 20
    assert key.key == 3 and key.hand == {"thumb_rotate": -0.5} and reply.commands[4].key == 0


def test_parse_reply_clips_skips_and_reports():
    reply = parse_reply(json.dumps({"plan": "x", "commands": [
        {"spacemouse": [1.5, 0, 0, 0, 0, -3], "duration": 0.5},  # clipped
        {"spacemouse": [0.2, 0, 0, 0, 0, 0], "duration": 0.05},  # duration clipped up
        {"spacemouse": [0.2, 0, 0, 0, 0, 0], "duration": 9},  # duration clipped down
        {"spacemouse": [0.2, 0, 0, 0, 0, 0], "duration": 0.33},  # rounded to whole ticks
        {"spacemouse": [0.2, 0, 0, 0, 0], "duration": 0.5},  # five numbers: skipped
        {"spacemouse": [0.2, 0, 0, 0, 0, 0]},  # no duration: skipped
        {"spacemouse": [True, 0, 0, 0, 0, 0], "duration": 0.5},  # a bool is not a number: skipped
        {"key": 10}, {"key": 1.5}, {"key": "x"},  # skipped
        {"key": 2, "spacemouse": [0] * 6, "duration": 1},  # two kinds: skipped
        {"spacemouse": [0] * 6, "duration": 0.5, "hand": {"index_base_bend": 1.7, "index_tip_bend": -0.2,
                                                          "thumb_rotate": -2, "wrist": 0.3, "ring_spread": "a"}},
        "not an object",
    ]}))
    commands = reply.commands
    assert [c.kind for c in commands] == ["spacemouse"] * 5
    assert commands[0].spacemouse == (1.0, 0.0, 0.0, 0.0, 0.0, -1.0)
    assert commands[1].duration_s == DURATION_RANGE_S[0] and commands[2].duration_s == DURATION_RANGE_S[1]
    assert commands[3].duration_s == 0.35 and commands[3].ticks == 7
    assert commands[4].hand == {"index_base_bend": 1.0, "index_tip_bend": 0.0, "thumb_rotate": -1.0}
    text = " | ".join(reply.problems)
    for expected in ("clipped to [1, 0, 0, 0, 0, -1]", "duration 0.05 is outside", "duration 9 is outside",
                     "six numbers", "needs a duration", "key must be a whole number", "exactly one of",
                     "index_base_bend 1.7 is outside", "unknown hand motor 'wrist'", "ring_spread needs a number",
                     "not a JSON object"):
        assert expected in text, expected


def test_parse_reply_truncates_and_stops_after_done():
    many = [{"key": 1}] * (MAX_COMMANDS + 3)
    reply = parse_reply(json.dumps({"plan": "p", "commands": many}))
    assert len(reply.commands) == MAX_COMMANDS and "only the first" in reply.problems[0]
    reply = parse_reply('{"plan": "p", "commands": [{"done": true}, {"key": 1}]}')
    assert [c.kind for c in reply.commands] == ["done"]
    assert parse_reply("no json").problems and not parse_reply("no json").readable
    assert parse_reply('{"plan": "p", "commands": 3}').problems == ['"commands" must be a list']


def test_command_text_round_trip():
    command = Command("spacemouse", spacemouse=(0.5, 0, 0, 0, 0, -0.25), duration_s=0.6, hand={"thumb_swing": 1.0})
    assert command.text() == "spacemouse [0.5, 0, 0, 0, 0, -0.25] 0.60 s hand {thumb_swing 1}"
    again = parse_reply(json.dumps({"plan": "", "commands": [command.as_dict(), Command("key", key=4).as_dict(),
                                                             Command("done").as_dict()]}))
    assert again.commands[0] == command and again.commands[1].key == 4 and again.commands[2].kind == "done"


# ------------------------------------------------------------------ hand
def test_motor_ranges_and_signs_follow_the_shadow_model():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "shadow_hand" / "right_hand.xml"))
    assert model.nu == ACTUATORS and len(MOTORS) == 18 and len(set(MOTOR_NAMES)) == 18
    for motor in MOTORS:
        name = model.actuator(motor.actuator).name
        assert name.endswith("_" + motor.joint), (motor.name, name)
        low, high = model.actuator_ctrlrange[motor.actuator]
        ends = sorted([motor.to_radians(motor.low), motor.to_radians(motor.high)])
        assert low - 1e-4 <= ends[0] and ends[1] <= high + 1e-4, motor.name
        if not motor.signed:  # bends: 0 = straight, 1 = the model's full bend (its small back-bend is not offered)
            assert ends == pytest.approx([0.0, high], abs=1e-4), motor.name
    spread = {m.name: m.sign for m in MOTORS if m.name.endswith("_spread")}
    # +1 turns every finger toward the thumb side (index / middle flipped, checked in the simulator)
    assert spread == {"index_spread": -1.0, "middle_spread": -1.0, "ring_spread": 1.0, "little_spread": 1.0}


def test_finger_motion_is_linear_over_the_duration():
    hand = FingerMotors()
    assert hand.apply({"index_base_bend": 0.5}, 1.0) == []
    for _ in range(10):
        hand.step(DT)
    assert hand.state()["index_base_bend"] == pytest.approx(0.25) and hand.moving
    assert hand.pending() == {"index_base_bend": 0.5}
    for _ in range(10):
        hand.step(DT)
    assert hand.values[MOTOR_NAMES.index("index_base_bend")] == 0.5 and not hand.moving and hand.pending() == {}


def test_finger_speed_limit_and_key_top_speed():
    hand = FingerMotors()
    notes = hand.apply({"middle_base_bend": 1.0}, 0.2)  # straight -> fully bent needs FULL_BEND_S
    assert notes == ["middle_base_bend needs {:.2f} s at the top speed".format(FULL_BEND_S)]
    for _ in range(4):
        hand.step(DT)
    assert hand.state()["middle_base_bend"] == pytest.approx(0.2 / FULL_BEND_S)
    for _ in range(4):
        hand.step(DT)
    assert hand.state()["middle_base_bend"] == pytest.approx(1.0) and not hand.moving
    hand.apply({"middle_base_bend": 0.0}, None)  # with a key: top speed
    hand.step(DT)
    assert hand.values[MOTOR_NAMES.index("middle_base_bend")] == pytest.approx(1.0 - DT / FULL_BEND_S)


def test_only_the_named_motors_change_and_targets_are_radians():
    hand = FingerMotors()
    hand.apply({"index_base_bend": 1.0, "index_spread": 1.0, "thumb_rotate": -0.5}, 0.4)
    for _ in range(8):
        hand.step(DT)
    hand.apply({"middle_tip_bend": 0.5}, 0.4)  # the others keep their values
    for _ in range(8):
        hand.step(DT)
    state = hand.state()
    assert state["index_base_bend"] == 1.0 and state["index_spread"] == 1.0 and state["middle_tip_bend"] == 0.5
    targets = hand.joint_targets()
    assert targets.shape == (ACTUATORS,) and targets[0] == 0.0 and targets[1] == 0.0  # wrist fixed
    assert targets[8] == pytest.approx(1.5708)  # FFJ3
    assert targets[7] == pytest.approx(-0.349066)  # FFJ4: +1 toward the thumb is negative on this joint
    assert targets[2] == pytest.approx(-0.5236)  # THJ5
    assert targets[12] == pytest.approx(0.5 * 3.1415)  # MFJ0 (tendon J1 + J2)
    assert FingerMotors().describe()["full_bend_s"] == pytest.approx(FULL_BEND_S)


# ------------------------------------------------------------------ SpaceMouse = the human mapper
def human_mapper(config):
    return SixDofMapper(arm_config_for_speeds(config, LIBERO_ARM_TRANSLATION_SPEED_SCALE,
                                              LIBERO_ARM_ROTATION_SPEED_SCALE, 1.0))


def test_agent_spacemouse_gives_the_human_mapper_output():
    config = WristConfig.load(CONFIG)
    agent, human = AgentSpaceMouse(config), human_mapper(config)
    ranges = np.asarray(config.raw_ranges, dtype=np.float64)
    sequence = ([[0.0] * 6] * 2 + [[0.8, 0, 0, 0, 0, 0]] * 10 + [[0.5, 0.3, -0.4, 0, 0, 0]] * 6
                + [[0.05, 0, 0, 0, 0, 0]] * 3 + [[0, 0, 0, 0, 0, 0.9]] * 6 + [[0.6, 0, 0, 0.9, 0, 0]] * 6
                + [[0.5, 0.1, 0, 0, 0, 0]] * 5 + [[-1, 0, 0, 0, 0, 0]] * 30 + [[0.0] * 6] * 4)
    for values in sequence:
        mine, raw = agent.map(values)
        theirs = human.map(np.asarray(values, dtype=np.float64) * ranges, valid=True)
        assert np.array_equal(mine, theirs), values
        assert np.allclose(raw, np.asarray(values) * ranges)


def test_agent_spacemouse_speed_dead_zone_and_release():
    config = WristConfig.load(CONFIG)
    agent = AgentSpaceMouse(config)
    metres, radians = agent.full_speeds(20.0)
    assert metres == pytest.approx(0.18) and radians == pytest.approx(1.0, rel=0.01)  # 18 cm/s, 57 deg/s
    for _ in range(40):
        delta, _raw = agent.map([1.0, 0, 0, 0, 0, 0])
    assert np.linalg.norm(delta[:3]) == pytest.approx(0.009) and not delta[3:].any()
    assert not agent.map([0.0] * 6)[0].any()  # stops at once on release
    assert not agent.map([0.07, 0, 0, 0, 0, 0])[0].any()  # inside the dead zone
    agent.reset()
    first, _ = agent.map([0.8, 0, 0, 0, 0, 0])
    assert 0.0 < np.linalg.norm(first[:3]) < 0.5 * 0.009 * 0.78  # the smoothing ramps up


# ------------------------------------------------------------------ executor (fake planner, fake arm)
class FakeComposer:
    def __init__(self):
        self.holds = 0
        self.goals = []
        self.composed = []

    def hold_here(self):
        self.holds += 1

    def set_goal(self, pos, rot):
        self.goals.append((np.array(pos), np.array(rot)))

    def compose(self, wrist, hand):
        self.composed.append(np.array(wrist))
        return np.concatenate([np.asarray(wrist, dtype=np.float64), np.asarray(hand, dtype=np.float64)])

    def ee_pose(self):
        return np.zeros(3), np.eye(3)


class FakeKeys:
    """The KeyPlanner interface: ``press`` starts a 3-tick plan that arrives (or fails / is cancelled)."""

    def __init__(self, targets=3, ending="planner_arrived"):
        self.targets, self.ending = targets, ending
        self.active, self.pressed, self.cancels, self.events, self.left = False, [], [], [], 0

    def press(self, number):
        if number > self.targets:
            return False, "no target {} in this task (1-{})".format(number, self.targets)
        self.pressed.append(number)
        self.active, self.left = True, 3
        self.events.append({"event": "planner_request", "target": number})
        return True, "planning -> {} thing_{}".format(number, number)

    def cancel(self, reason):
        if not self.active:
            return False
        self.active = False
        self.cancels.append(reason)
        self.events.append({"event": "planner_cancel", "reason": reason})
        return True

    def tick(self, dt, pos, rot):
        if not self.active:
            return None
        self.left -= 1
        if self.left == 2:
            self.events.append({"event": "planner_result", "path_length_m": 0.31})
        if self.left <= 0:
            self.active = False
            if self.ending == "planner_arrived":
                self.events.append({"event": "planner_arrived", "within_tolerance": True, "ee_error_m": 0.004})
            else:
                self.events.append({"event": "planner_failed", "error": "no path", "reason": "ompl"})
            return None
        return pos + np.array([0.01, 0.0, 0.0]), rot

    def drain_events(self):
        out, self.events = self.events, []
        return out


def make_runner(keys=None):
    config = WristConfig.load(CONFIG)
    composer, keys, hand = FakeComposer(), keys or FakeKeys(), FingerMotors()
    return CommandRunner(composer, AgentSpaceMouse(config), keys, hand, DT), composer, keys, hand


def run_command(runner, command, index=1, limit=100):
    runner.begin(command, index)
    ticks = []
    while runner.busy and len(ticks) < limit:
        ticks.append(runner.control())
        runner.after_step()
    return ticks


def test_key_starts_the_planner_and_waits_for_arrival():
    runner, composer, keys, hand = make_runner()
    ticks = run_command(runner, Command("key", key=2, hand={"thumb_swing": 1.0}))
    assert keys.pressed == [2] and len(ticks) == 3
    assert [t.owner for t in ticks] == ["planner", "planner", "agent"] and len(composer.goals) == 2
    assert all(not t.action[:6].any() for t in ticks)  # the planner's goal, no SpaceMouse delta
    result = runner.result
    assert result.status == "arrived" and result.detail == "4 mm from the planner's goal" and not result.stops_reply
    assert "planning -> 2 thing_2" in result.notes and "path 31 cm" in result.notes
    assert hand.values[MOTOR_NAMES.index("thumb_swing")] == pytest.approx(3 * DT / FULL_BEND_S)  # top speed (key)


def test_key_problems_stop_the_reply():
    runner, composer, keys, _hand = make_runner()
    run_command(runner, Command("key", key=7))
    assert runner.result.status == "failed" and runner.result.stops_reply and "no target 7" in runner.result.detail
    runner, composer, keys, _hand = make_runner(FakeKeys(ending="planner_failed"))
    run_command(runner, Command("key", key=1))
    assert runner.result.status == "failed" and runner.result.detail == "no path" and runner.result.stops_reply
    run_command(runner, Command("key", key=0))
    assert runner.result.status == "ok" and runner.result.detail == "nothing to cancel"


def test_spacemouse_cancels_a_running_planner():
    runner, composer, keys, _hand = make_runner()
    keys.press(1)
    keys.drain_events()
    ticks = run_command(runner, Command("spacemouse", spacemouse=(0.8, 0, 0, 0, 0, 0), duration_s=0.5))
    assert keys.cancels == ["spacemouse"] and composer.holds == 1
    assert len(ticks) == 10 and all(t.owner == "agent" for t in ticks) and not composer.goals
    assert runner.result.status == "ok" and runner.result.ticks == 10
    assert all(np.any(t.wrist != 0.0) for t in ticks)


def test_key_zero_cancels_and_stop_ends_a_command():
    runner, composer, keys, _hand = make_runner()
    keys.press(1)
    run_command(runner, Command("key", key=0))
    assert keys.cancels == ["key 0"] and composer.holds == 1 and runner.result.detail == "planner cancelled"
    runner.begin(Command("key", key=2), 3)
    runner.control()
    runner.after_step()
    runner.stop("time limit")
    assert runner.result.status == "stopped" and runner.result.stops_reply and keys.cancels[-1] == "time limit"
    assert composer.holds == 2 and not runner.busy


def test_spacemouse_command_moves_the_fingers_over_its_duration():
    runner, _composer, _keys, hand = make_runner()
    ticks = run_command(runner, Command("spacemouse", duration_s=0.2, hand={"index_base_bend": 1.0}))
    assert len(ticks) == 4 and runner.result.notes == ["index_base_bend needs 0.40 s at the top speed"]
    assert hand.state()["index_base_bend"] == pytest.approx(0.5) and hand.moving
    assert ticks[-1].hand_targets[8] == pytest.approx(0.5 * 1.5708)
    assert all(not t.wrist.any() for t in ticks)
    run_command(runner, Command("spacemouse", duration_s=0.2))  # keeps going at the top speed
    assert hand.state()["index_base_bend"] == pytest.approx(1.0)


# ------------------------------------------------------------------ recorder / table
def test_recorder_owner_codes_match_the_dataset_builder():
    import build_dataset

    assert AGENT_ARM_OWNERS == build_dataset.ARM_OWNER_CODES and AGENT_ARM_OWNERS[1:] == ("planner", "agent")
    recorder = AgentDemoRecorder(1, hand_dof=20)
    for step, owner in enumerate(("planner", "agent", "agent")):
        recorder.append_agent(state=np.zeros(5), action=np.zeros(26), success=False, goal_status=[False],
                              moving=True, owner=owner, raw_axes=np.full(6, 280.0), arm_delta=np.zeros(6),
                              hand_targets=np.full(20, 0.1), turn=1, command=step + 1, wall_s=0.05 * step,
                              sim_s=0.05 * step)
    arrays = recorder.arrays(np.zeros(5))
    assert arrays["control/arm_owner"].tolist() == [1, 2, 2] and recorder.agent_steps == 2
    assert recorder.first_input_step == 0 and arrays["agent/command"].tolist() == [1, 2, 3]
    assert arrays["agent/turn"].dtype == np.int16 and np.allclose(arrays["human/spacemouse_axes"], 280.0)
    assert np.isnan(arrays["human/mano_landmarks"]).all() and arrays["human/hand_valid"].all()
    with pytest.raises(ValueError):
        recorder.append_agent(state=np.zeros(5), action=np.zeros(26), success=False, goal_status=[False],
                              moving=True, owner="spacemouse", raw_axes=None, arm_delta=None, hand_targets=None,
                              turn=1, command=1, wall_s=0, sim_s=0)


def test_agent_table_keeps_its_columns(tmp_path):
    table = AgentAttemptTable(tmp_path / "attempts.csv")
    assert table.fields == AGENT_CSV_FIELDS
    assert table.append({"attempt": 1, "task_id": 5, "layout": 0, "result": "success", "time_s": "12.00",
                         "replies": 4, "input_tokens": 100, "cost_usd": "0.0100", "llm_wait_s": "30.5"})
    again = AgentAttemptTable(tmp_path / "attempts.csv")
    assert again.fields == AGENT_CSV_FIELDS and again.success_count(5) == 1
    assert again.rows[0]["replies"] == "4" and again.next_attempt_number() == 2 and again.next_layout(5) == 1


# ------------------------------------------------------------------ view images
class FakeView:
    """The parts of ``CollectionViewWindow`` that ``capture_views`` uses."""

    def __init__(self):
        self._lock = threading.Condition()
        self._ready = self._rendering = None
        self._lookat_time = 12.0
        self.panel_lines = (("TASK 5", (255, 255, 255)),)
        self.rects = {"front": (0, 0, 600, 400), "wrist": (600, 0, 300, 200), "side": (600, 200, 300, 200)}
        self.frames = 0
        self.last_frame = None
        self.seen = []

    def display_stats(self):
        return {"frames": self.frames}

    def update(self, env, status_text=""):
        self.seen.append((tuple(self.panel_lines), status_text, self._lookat_time))
        frame = np.zeros((400, 900, 3), dtype=np.uint8)
        frame[:, :600] = (255, 0, 0)  # main view red, close-up green, 3D view blue (RGB)
        frame[:200, 600:] = (0, 255, 0)
        frame[200:, 600:] = (0, 0, 255)
        self.last_frame = frame
        self.frames += 1
        return {}


class FakeAgentViews:
    """``AgentViews.capture`` without OpenGL: the two named images, or an error."""

    def __init__(self, error=None):
        self.calls, self.error = [], error

    def capture(self, env, snap, size):
        self.calls.append((env, snap, size))
        if self.error is not None:
            raise self.error
        return [ViewImage(name, name.encode(), size, size) for name in AGENT_VIEW_NAMES]


def test_capture_views_sends_the_main_view_then_the_top_and_side_views(capsys):
    cv2 = pytest.importorskip("cv2")
    view, env, snap, agent = FakeView(), object(), make_snapshot(), FakeAgentViews()
    images = capture_views(view, env, 384, snap, agent)
    assert [i.name for i in images] == ["main view", "top view", "side view"]
    assert [name for _slot, name in VIEW_ORDER] + list(AGENT_VIEW_NAMES) == [i.name for i in images]
    assert [name for name, _frame, _draw in AGENT_VIEWS] == list(AGENT_VIEW_NAMES)
    assert agent.calls == [(env, snap, 384)]
    assert view.seen == [((), "", None)]  # no text panel, no status line
    assert view.panel_lines == (("TASK 5", (255, 255, 255)),)  # restored
    main = images[0]
    assert (main.width, main.height) == (384, 256)  # the 600 x 400 main view, scaled
    bgr = cv2.imdecode(np.frombuffer(main.png, np.uint8), cv2.IMREAD_COLOR)
    assert bgr.shape[:2] == (256, 384) and (bgr == (0, 0, 255)).all()  # only the main view (red), BGR
    broken = capture_views(FakeView(), env, 384, snap, FakeAgentViews(RuntimeError("no GL")))
    assert [i.name for i in broken] == ["main view"]  # the run goes on with the main view
    assert "could not be drawn: RuntimeError: no GL" in capsys.readouterr().err
    assert capture_views(None, None) == []


def test_scaled_and_png_keep_colour_order():
    cv2 = pytest.importorskip("cv2")
    frame = np.zeros((600, 900, 3), dtype=np.uint8)
    frame[..., 0] = 200
    small = scaled(frame, 384)
    assert small.shape == (256, 384, 3) and scaled(frame, 2000).shape == frame.shape
    decoded = cv2.imdecode(np.frombuffer(encode_png(small), np.uint8), cv2.IMREAD_COLOR)
    assert decoded[0, 0].tolist() == [0, 0, 200]


# ------------------------------------------------------------------ CLI
def test_find_claude_cli_order(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv(claude_cli.CLI_ENV, raising=False)
    explicit = tmp_path / "my_claude.exe"
    explicit.write_text("x")
    assert find_claude_cli(str(explicit)) == explicit
    assert find_claude_cli(str(tmp_path / "missing.exe")) is None
    monkeypatch.setenv(claude_cli.CLI_ENV, str(explicit))
    assert find_claude_cli() == explicit
    monkeypatch.delenv(claude_cli.CLI_ENV)
    for version in ("2.1.9", "2.1.330", "2.0.400"):
        exe = tmp_path / "Claude-Data" / "claude_abc" / "claude-code" / version / "hash" / "claude.exe"
        exe.parent.mkdir(parents=True)
        exe.write_text("x")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert find_claude_cli().parts[-3] == "2.1.330"


def test_classify_error():
    assert classify_error("Not logged in · Please run /login")[0] == "fatal"
    assert classify_error("Claude AI usage limit reached")[0] == "fatal"
    assert classify_error("API Error: 529 overloaded")[0] == "transient"
    assert classify_error("something odd")[0] == "other"


def test_message_content_puts_each_image_after_its_caption():
    images = [ViewImage("main view", b"\x89PNG-a", 4, 3), ViewImage("close-up", b"\x89PNG-b", 4, 3)]
    content = ClaudeSession.message_content("hello", images)
    assert [c["type"] for c in content] == ["text", "image", "text", "image", "text"]
    assert content[0]["text"] == "[main view]" and content[2]["text"] == "[close-up]" and content[-1]["text"] == "hello"
    assert content[1]["source"]["media_type"] == "image/png" and content[1]["source"]["type"] == "base64"
    assert base64.b64decode(content[3]["source"]["data"]) == b"\x89PNG-b"
    assert ClaudeSession.message_content("x") == [{"type": "text", "text": "x"}]


FAKE_CLI = textwrap.dedent('''
    import json, sys, time
    mode = sys.argv[1]
    total = 0.0
    # Running totals per model, like the CLI's modelUsage (a small helper model call rides along each turn).
    sonnet = {"inputTokens": 0, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}
    helper = {"inputTokens": 0, "outputTokens": 0}
    print(json.dumps({"type": "system", "subtype": "init", "model": "fake-sonnet", "session_id": "s1", "tools": []}),
          flush=True)
    for turn, line in enumerate(sys.stdin, start=1):
        content = json.loads(line)["message"]["content"]
        text = content[-1]["text"]
        images = sum(1 for block in content if block["type"] == "image")
        if mode == "hang":
            time.sleep(60)
        if mode == "login":
            print(json.dumps({"type": "result", "is_error": True, "result": "Not logged in - Please run /login"}),
                  flush=True)
            continue
        total += 0.01 * turn
        sonnet["inputTokens"] += 10 * turn
        sonnet["outputTokens"] += 5
        sonnet["cacheReadInputTokens"] += 100
        sonnet["cacheCreationInputTokens"] += 50 if turn == 1 else 0
        helper["inputTokens"] += 2
        helper["outputTokens"] += 1
        body = "echo " + text + (" ({} images)".format(images) if images else "")
        result = {"type": "result", "is_error": False, "result": body, "total_cost_usd": total,
                  "usage": {"input_tokens": 10 * turn, "output_tokens": 5, "cache_read_input_tokens": 100}}
        if mode != "plain":
            result["modelUsage"] = {"helper": dict(helper), "fake-sonnet": dict(sonnet)}
        print(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "x"}]}}), flush=True)
        print(json.dumps(result), flush=True)
''')


class FakeSession(ClaudeSession):
    """The real session, with a small Python script in place of the CLI (same JSON lines)."""

    def __init__(self, script: Path, mode: str, **kwargs):
        super().__init__(script, system_prompt="test", **kwargs)
        self.mode = mode

    def command(self):
        return [sys.executable, str(self.cli), self.mode]


def test_session_protocol_images_costs_and_model(tmp_path):
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI)
    session = FakeSession(script, "ok")
    images = [ViewImage("main view", b"png-a", 4, 3), ViewImage("close-up", b"png-b", 4, 3)]
    try:
        first = session.ask("hello", images=images)
        second = session.ask("again")
    finally:
        session.close()
    assert first.text == "echo hello (2 images)" and second.text == "echo again"
    assert first.model == "fake-sonnet"  # the model with the most output, not the helper
    # Tokens per reply = increase of the running totals over every model (sonnet + helper).
    assert first.usage == {"input_tokens": 12, "output_tokens": 6, "cache_read_tokens": 100, "cache_write_tokens": 50}
    assert second.usage == {"input_tokens": 22, "output_tokens": 6, "cache_read_tokens": 100, "cache_write_tokens": 0}
    assert math.isclose(first.cost_usd, 0.01) and math.isclose(second.cost_usd, 0.02)  # increase of the running total
    assert second.raw["total_cost_usd"] == pytest.approx(0.03)
    session.close()  # twice is fine


def test_session_usage_without_running_totals(tmp_path):
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI)
    session = FakeSession(script, "plain")
    try:
        first = session.ask("hello")
        second = session.ask("again")
    finally:
        session.close()
    assert first.usage == {"input_tokens": 10, "output_tokens": 5, "cache_read_tokens": 100, "cache_write_tokens": 0}
    assert second.usage["input_tokens"] == 20 and first.model == "fake-sonnet"


def test_model_usage_totals_sum_over_models():
    assert model_usage_totals(None) is None and model_usage_totals({}) is None
    totals = model_usage_totals({"a": {"inputTokens": 3, "outputTokens": 1},
                                 "b": {"inputTokens": 4, "cacheReadInputTokens": 7}, "c": None})
    assert totals == {"input_tokens": 7, "output_tokens": 1, "cache_read_tokens": 7, "cache_write_tokens": 0}


def test_session_login_error_is_fatal(tmp_path):
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI)
    session = FakeSession(script, "login")
    with pytest.raises(LlmUnavailable):
        session.ask("hello")
    session.close()


def test_session_abort_ends_a_pending_reply(tmp_path):
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI)
    session = FakeSession(script, "hang")
    box = {}

    def work():
        try:
            session.ask("hello")
        except Exception as exc:
            box["error"] = exc

    worker = threading.Thread(target=work)
    worker.start()
    worker.join(1.0)
    assert worker.is_alive()
    session.abort()
    worker.join(10.0)
    assert not worker.is_alive() and isinstance(box.get("error"), LlmTurnFailed)


# ------------------------------------------------------------------ scene / prompt texts
def make_snapshot(held=(), status=(False,)):
    ketchup = ObjectBox("ketchup_1", "object", np.array([0.10, -0.05, 0.0]), np.array([0.14, -0.01, 0.12]), key=1)
    basket = ObjectBox("basket_1", "object", np.array([0.0, 0.15, 0.0]), np.array([0.2, 0.30, 0.08]), key=2)
    table = ObjectBox("floor_1", "fixture", np.array([-0.5, -0.5, -0.02]), np.array([0.5, 0.5, 0.0]))
    ketchup.held = "ketchup_1" in held
    tips = {"th": np.array([0.0, 0.03, 0.30]), "ff": np.array([0.08, 0.02, 0.31]), "mf": np.array([0.08, 0.0, 0.31]),
            "rf": np.array([0.08, -0.02, 0.31]), "lf": np.array([0.07, -0.04, 0.31])}
    motors = FingerMotors().state()
    return Snapshot(objects=[ketchup, basket, table], palm=np.array([-0.02, 0.0, 0.32]), rotation=np.eye(3),
                    fingers_dir=np.array([1.0, 0.0, 0.0]), palm_dir=np.array([0.0, 0.0, -1.0]), tips=tips,
                    motors=motors, goal_states=[["In", "ketchup_1", "basket_1_contain_region"]],
                    goal_status=list(status), surface_z=0.0, base=np.array([-0.6, 0.0, 0.0]),
                    pending={"index_base_bend": 0.5}, held=list(held), control_rotation=np.eye(3))


def test_support_height_ignores_an_object_off_the_table():
    # libero_spatial task 2, layout 2: four objects on the table (0.900), the second bowl on the floor
    assert support_height([0.900, -0.000, 0.900, 0.9003, 0.8998]) == 0.9
    assert support_height([0.0, 0.0, 0.0001, 0.0]) == 0.0  # libero_object: the floor


def test_scene_text_has_keys_hand_and_goal_but_no_contact():
    text = observation_text(make_snapshot())
    assert "- ketchup_1 [key 1]: x 12.0 y -3.0 | z 0.0..12.0 | size 4.0 x 4.0" in text
    assert "floor_1 (fixture)" in text and "[key" not in text.split("floor_1")[1].split("\n")[0]
    assert "hand: palm point x -2.0 y 0.0 z 32.0 | fingers point (1.00, 0.00, 0.00) | palm faces (0.00, 0.00, -1.00)" \
        in text
    assert "fingertips x y z: thumb 0.0 3.0 30.0 | index 8.0 2.0 31.0" in text
    assert "finger motors: thumb_rotate 0.00" in text and "still moving: index_base_bend -> 0.50" in text
    assert "-> not met" in text and "(inside basket_1)" in text
    # The hand's centre (palm point + fingertips) is 5.2 cm from the ketchup's outline: no outline within 3 cm, the
    # nearest within 10 cm. The lines sit between the fingertips and the finger motors.
    assert "\nunder the hand: ketchup_1 (top z 12.0)\n- thumb tip: 18.0 cm above its top, 30.0 cm above the surface; " \
           "10.0 cm outside its -x side and 4.0 cm outside its +y side\n" in text
    assert "- ring tip: 19.0 cm above its top, 31.0 cm above the surface; 2.0 cm outside its -x side\n" in text
    assert text.index("fingertips x y z") < text.index("under the hand") < text.index("finger motors")
    held = observation_text(make_snapshot(held=("ketchup_1",)))
    assert held == text  # what touches what is never in the text
    for word in ("held", "holding", "contact", "touch", "grasped"):
        assert word not in text.lower(), word
    assert "-> MET" in observation_text(make_snapshot(status=(True,)))
    assert goal_text(["On", "bowl_1", "plate_1"]).endswith("plate_1")


def test_system_prompt_is_a_manual_without_hand_shapes():
    prompt = system_prompt(20.0)
    for name in MOTOR_NAMES:
        assert "- {} (".format(name) in prompt, name
    grasping = prompt.split("GRASPING")[1].split("COMMANDS run")[0]
    assert not any(ch.isdigit() for ch in grasping)  # principles in words, no numbers
    for banned in ("pinch_ready", '"shape"', "preset", "power_grasp", "tripod", "contact sensor", "close-up"):
        assert banned not in prompt, banned
    for needed in ('{"spacemouse": [n1, n2, n3, n4, n5, n6], "duration": seconds}', '{"key": N}', '{"done": true}',
                   "0.2-2 s", "18 cm/s", "57 deg/s", "0.08", "{} s".format(FULL_BEND_S), "up to 20 commands",
                   "no touch or force sensing"):
        assert needed in prompt, needed


def test_system_prompt_v2_views_frame_and_time():
    prompt = system_prompt(MAX_SIM_S)
    assert MAX_SIM_S == 20.0 and PROMPT_VERSION.startswith("agent-1A-v2")
    assert "__" not in prompt  # every placeholder filled
    for needed in ("Finish as quickly as you can; the limit is 20 s of robot time.",
                   "- main view:", "- top view: looking straight down", "- side view: looking horizontally",
                   "Up in the image is +x", "Right in the image is +x, up is +z", "Grid lines every 1 cm",
                   "{:g} cm above the hand is cut away".format(100 * CUT_ABOVE_M),
                   "{:g} cm in front of the hand".format(100 * CUT_FRONT_M),
                   "more than {:g} cm behind it (toward +y) is cut away".format(100 * CUT_BEHIND_M),
                   "at most 2 cm above the palm point", "within 3 cm of the hand's centre", "within 10 cm",
                   "T thumb, I index, M middle, R ring, L little"):
        assert needed in prompt, needed
    views = prompt.split("VIEWS")[1].split("FRAME")[0]
    assert "mirror" not in views and "close-up" not in views and "3D" not in views  # the v1 views are gone
    assert "the limit is 15 s" in system_prompt(15.0) and prompt_sha1(15.0) != prompt_sha1(20.0)


def test_messages_carry_task_time_and_report():
    snap = make_snapshot()
    first = first_message("put the ketchup in the basket", snap, 30, 20.0)
    assert first.startswith("TASK: put the ketchup in the basket")
    assert "Time limit: 20 s of robot time." in first and first.endswith("Reply 1 of at most 30.")
    assert "under the hand: ketchup_1" in first
    turn = turn_message(["key 1: arrived (4 mm from the planner's goal)"], ["command 2: duration 9 is outside"],
                        snap, 2, 30, "You said done, but the goal is not met. Continue.", elapsed_s=3.24,
                        limit_s=20.0)
    assert turn.startswith("REPORT:\n1. key 1: arrived")
    assert "problems in your reply: command 2" in turn and "Robot time used: 3.2 of 20 s." in turn
    assert "You said done" in turn and turn.endswith("Reply 2 of at most 30.")
    assert "(no command ran)" in turn_message([], [], snap, 3, 30, limit_s=20.0)


# ------------------------------------------------------------------ the object under the hand (v2)
BUTTER_TIPS = {"th": (0.41, 0.09, 0.01), "ff": (0.42, 0.04, 0.012), "mf": (0.43, 0.035, 0.012),
               "rf": (0.46, 0.05, 0.03), "lf": (0.45, 0.07, 0.02)}
BASKET_FAR = ((0.30, -0.25), (0.50, -0.10))
BASKET_UNDER = ((0.35, 0.02), (0.55, 0.12))


def butter_snapshot(lift=0.0, shift=0.0, basket=BASKET_FAR, z0=0.9, extra=()):
    """The hand around butter_1 (x 40..44, y 5..8, 2 cm high), the hand and butter ``lift`` up and ``shift`` along
    x; basket_1 (8 cm high) with the given outline; the table top at world z ``z0`` (libero_spatial)."""

    def at(x, y, z):
        return np.array([x + shift, y, z0 + lift + z])

    butter = ObjectBox("butter_1", "object", at(0.40, 0.05, 0.0), at(0.44, 0.08, 0.02), key=1)
    (bx0, by0), (bx1, by1) = basket
    basket_box = ObjectBox("basket_1", "object", np.array([bx0, by0, z0]), np.array([bx1, by1, z0 + 0.08]), key=2)
    table = ObjectBox("table_1", "fixture", np.array([-0.2, -0.6, z0 - 0.05]), np.array([0.9, 0.6, z0]))
    return Snapshot(objects=[butter, basket_box, table] + list(extra), palm=at(0.36, 0.065, 0.06), rotation=np.eye(3),
                    fingers_dir=np.array([1.0, 0.0, 0.0]), palm_dir=np.array([0.0, 0.0, -1.0]),
                    tips={key: at(*point) for key, point in BUTTER_TIPS.items()}, motors=FingerMotors().state(),
                    goal_states=[], goal_status=[], surface_z=z0, base=np.zeros(3))


def test_relation_lines_around_an_object_on_the_table():
    snap = butter_snapshot()
    assert hand_centre_cm(snap) == pytest.approx([253.0 / 6.0, 35.0 / 6.0, 14.4 / 6.0])
    assert relation_lines(snap) == [
        "under the hand: butter_1 (top z 2.0)",
        "- thumb tip: 1.0 cm below its top, 1.0 cm above the surface; 1.0 cm outside its +y side",
        "- index tip: 0.8 cm below its top, 1.2 cm above the surface; 1.0 cm outside its -y side",
        "- middle tip: 0.8 cm below its top, 1.2 cm above the surface; 1.5 cm outside its -y side",
        "- ring tip: 1.0 cm above its top, 3.0 cm above the surface; 2.0 cm outside its +x side",
        "- little tip: level with its top, 2.0 cm above the surface; 1.0 cm outside its +x side",
    ]  # nothing below the butter but the table (the surface itself is never an object here)
    text = "\n".join(relation_lines(snap)).lower()
    for word in ("held", "holding", "contact", "touch", "grasp", "pinch"):
        assert word not in text, word


def test_relation_lines_of_an_object_carried_over_another():
    snap = butter_snapshot(lift=0.10, basket=BASKET_UNDER)
    lines = relation_lines(snap)
    # Both outlines lie under the hand's centre: the highest top (the butter between the fingers) is named.
    assert lines[0] == "under the hand: butter_1 (top z 12.0)"
    assert lines[1] == "- thumb tip: 1.0 cm below its top, 11.0 cm above the surface; 1.0 cm outside its +y side"
    assert lines[-1] == ("below butter_1: basket_1 (top z 8.0) - the bottom of butter_1 is 2.0 cm above its top; "
                         "the outline of butter_1 is inside its outline")
    edge = relation_lines(butter_snapshot(lift=0.10, shift=0.13, basket=BASKET_UNDER))  # x 53..57 over 35..55
    assert edge[0] == "under the hand: butter_1 (top z 12.0)" and edge[-1].endswith("overlaps its outline")
    past = relation_lines(butter_snapshot(lift=0.10, shift=0.17, basket=BASKET_UNDER))  # x 57..61
    assert past[-1].endswith("the outline of butter_1 is 2.0 cm outside its +x side")


def test_under_hand_is_picked_by_position_only():
    # Not an object whose top is more than 2 cm above the palm point, even when the hand is over it.
    bottle = ObjectBox("bottle_1", "object", np.array([0.41, 0.055, 0.9]), np.array([0.43, 0.075, 1.15]), key=3)
    assert under_hand(butter_snapshot(extra=[bottle])).name == "butter_1"
    snap = butter_snapshot()
    away = dataclasses.replace(snap, palm=snap.palm + [0.0, 0.3, 0.0],
                               tips={key: tip + [0.0, 0.3, 0.0] for key, tip in snap.tips.items()})
    assert under_hand(away) is None and relation_lines(away) == ["under the hand: no object within 10 cm"]
    # The task does not matter: the same lines whatever the goal says.
    goal = dataclasses.replace(snap, goal_states=[["In", "basket_1", "butter_1"]], goal_status=[False])
    assert relation_lines(goal) == relation_lines(snap)


# ------------------------------------------------------------------ the top and side views (v2)
def test_ortho_frames_map_world_points_to_pixels():
    top = OrthoFrame("top", (0.5, 0.1, 0.2), 0.24, 384, 384, 0.3)
    assert top.px_per_m == pytest.approx(1600.0)  # 1 cm = 16 px
    assert top.pixel((0.5, 0.1, 0.9)) == pytest.approx((192.0, 192.0))  # at any height: no perspective
    assert top.pixel((0.51, 0.1, 0.2)) == pytest.approx((192.0, 176.0))  # +x is up
    assert top.pixel((0.5, 0.11, 0.2)) == pytest.approx((176.0, 192.0))  # +y is left (right is -y)
    (h_lo, h_hi), (v_lo, v_hi) = top.span()
    assert (h_lo, h_hi, v_lo, v_hi) == pytest.approx((-0.02, 0.22, 0.38, 0.62))
    lookat, distance, azimuth, elevation = top.camera(0.01)
    assert (azimuth, elevation) == (0.0, -90.0)  # MuJoCo: eye = lookat - distance * (cos el cos az, .., sin el)
    assert lookat + distance * np.array([0.0, 0.0, 1.0]) == pytest.approx([0.5, 0.1, 0.31])  # near plane on the cut
    side = OrthoFrame("side", (0.5, 0.0, 0.1), 0.24, 384, 384, 0.0)
    assert side.pixel((0.51, 0.7, 0.1)) == pytest.approx((208.0, 192.0))  # +x is right, at any y
    assert side.pixel((0.5, 0.0, 0.11)) == pytest.approx((192.0, 176.0))  # +z is up
    lookat, distance, azimuth, elevation = side.camera(0.01)
    assert (azimuth, elevation) == (90.0, 0.0)
    assert lookat - distance * np.array([0.0, 1.0, 0.0]) == pytest.approx([0.5, -0.01, 0.1])


def test_top_and_side_frames_follow_the_hand():
    snap = butter_snapshot()
    points = np.vstack([snap.palm] + [snap.tips[key] for key in ("th", "ff", "mf", "rf", "lf")])
    top = top_frame(snap, 384)
    assert top.centre == pytest.approx(tuple(points.mean(axis=0))) and top.extent_m == pytest.approx(0.24)
    assert top.cut == pytest.approx(points[:, 2].max() + CUT_ABOVE_M)
    side = side_frame(snap, 384)
    low = 0.9 - SIDE_BELOW_SURFACE_M
    assert side.extent_m == pytest.approx(SIDE_MIN_EXTENT_M) and side.cut == pytest.approx(0.035 - CUT_FRONT_M)
    assert side.depth_m == pytest.approx(0.09 + CUT_BEHIND_M - side.cut) and top.depth_m is None  # y 0.5..14 cm
    assert side.pixel((0.0, 0.0, low))[1] == pytest.approx(384.0) and side.pixel((0.0, 0.0, 0.9))[1] == pytest.approx(336.0)
    tall = side_frame(butter_snapshot(lift=0.30), 384)  # the palm point 36 cm up: the view grows above it
    assert tall.extent_m == pytest.approx(0.9 + 0.36 + SIDE_ABOVE_HAND_M - low) and tall.width == tall.height == 384
    assert tall.pixel((0.0, 0.0, 0.9 + 0.36 + SIDE_ABOVE_HAND_M))[1] == pytest.approx(0.0)


def has_colour(image, col, row, colour, tolerance=40):
    """Some pixel within 1 px of (col, row) has ``colour`` (RGB)."""

    row, col = int(round(row)), int(round(col))
    patch = image[max(row - 1, 0):row + 2, max(col - 1, 0):col + 2].astype(int)
    return bool((np.abs(patch - np.asarray(colour)).max(axis=-1) <= tolerance).any())


def test_drawings_put_outlines_fingertips_and_the_surface_where_they_are():
    pytest.importorskip("cv2")
    snap = butter_snapshot()
    butter = snap.obj("butter_1")
    for make_frame, draw, edge in (
            (top_frame, draw_top, (butter.upper[0] - 0.02, butter.lower[1], 0.0)),  # the middle of its -y side
            (side_frame, draw_side, (butter.upper[0], 0.0, butter.lower[2] + 0.01))):  # the middle of its +x side
        frame = make_frame(snap, 384)
        image = np.zeros((384, 384, 3), dtype=np.uint8)
        draw(image, frame, snap)
        for key, (_letter, colour) in TIP_STYLE.items():
            col, row = frame.pixel(snap.tips[key])
            assert has_colour(image, col, row, colour, 10), (frame.kind, key)
        assert has_colour(image, *frame.pixel(edge), OUTLINE_RGB), frame.kind
        if frame.kind == "side":
            assert has_colour(image, 300, frame.pixel((0.0, 0.0, 0.9))[1], SURFACE_RGB, 10)


def test_grid_has_a_line_every_cm_and_a_stronger_one_every_5_cm():
    cv2 = pytest.importorskip("cv2")
    frame = OrthoFrame("top", (0.503, 0.1, 0.0), 0.24, 384, 384, 0.1)
    image = np.zeros((384, 384, 3), dtype=np.uint8)
    _grid(cv2, image, frame, 0.0, 0.0, ("y", "x"), 1.0)
    values = image[173, :, 0].astype(int)  # a row between the x = 51 and 52 cm lines, clear of the value labels
    lines = list(range(0, 384, 16))  # y = 22, 21, ... -1 cm: 16 px apart
    assert all(values[col] >= 50 for col in lines) and all(values[col + 8] == 0 for col in lines[:-1])
    strong = [col for col in lines if values[col] > 120]
    assert strong == [32, 112, 192, 272, 352]  # y = 20, 15, 10, 5, 0 cm


ORTHO_XML = """
<mujoco>
  <visual><global offwidth="64" offheight="64"/></visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="32" height="32"/>
    <material name="red" rgba="1 0 0 1" emission="1"/>
    <material name="green" rgba="0 1 0 1" emission="1"/>
    <material name="blue" rgba="0 0 1 1" emission="1"/>
  </asset>
  <worldbody>
    <geom type="plane" size="1 1 0.01" rgba="0.3 0.3 0.3 1"/>
    <geom type="box" pos="0.52 0.11 0.02" size="0.02 0.01 0.02" material="red"/>
    <geom type="box" pos="0.45 0.05 0.40" size="0.03 0.03 0.01" material="green"/>
    <geom type="box" pos="0.45 -0.05 0.02" size="0.01 0.01 0.02" material="blue"/>
    <geom type="box" pos="0.47 0.40 0.02" size="0.01 0.01 0.02" material="green"/>
  </worldbody>
</mujoco>
"""


def colour_box(image, channel):
    """Bounding box (col_lo, row_lo, col_hi, row_hi) of the pixels that are clearly that one colour, or None."""

    others = [c for c in range(3) if c != channel]
    mask = (image[..., channel] > 150) & (image[..., others[0]] < 80) & (image[..., others[1]] < 80)
    if not mask.any():
        return None
    rows, cols = np.nonzero(mask)
    return cols.min(), rows.min(), cols.max(), rows.max()


def test_ortho_render_is_to_scale_and_cut():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(ORTHO_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fovy, zfar = float(model.vis.global_.fovy), float(model.vis.map.zfar)
    renderer = OrthoRenderer()
    try:
        try:
            top = renderer.render(model, data, OrthoFrame("top", (0.5, 0.1, 0.05), 0.24, 384, 384, 0.2))
        except Exception as exc:  # no display / OpenGL on this machine
            pytest.skip("no OpenGL context: {}: {}".format(type(exc).__name__, exc))
        side = renderer.render(model, data, OrthoFrame("side", (0.5, 0.0, 0.03), 0.24, 384, 384, 0.0, 0.15))
        deep = renderer.render(model, data, OrthoFrame("side", (0.5, 0.0, 0.03), 0.24, 384, 384, 0.0))
        hidden = renderer.render(model, data, OrthoFrame("top", (0.5, 0.1, 0.05), 0.24, 384, 384, 0.2),
                                 scene_option(SimpleNamespace()))
    finally:
        renderer.close()
    assert model.vis.global_.orthographic == 0 and float(model.vis.global_.fovy) == fovy  # restored
    assert float(model.vis.map.zfar) == zfar
    # The red box: x 50..54, y 10..12, z 0..4 cm. Top view: rows 128..191 (x up), columns 160..191 (y left).
    assert np.allclose(colour_box(top, 0), (160, 128, 191, 191), atol=2)
    assert colour_box(top, 1) is None  # the green box above the cut (z 39..41 cm) is cut away
    # Side view (from -y): columns 192..255 (x right), rows 176..239 (z up). The blue box in front of the cut and
    # the green one 40 cm behind (past the 15 cm slab) are cut away; without the far cut that one shows.
    assert np.allclose(colour_box(side, 0), (192, 176, 255, 239), atol=2)
    assert colour_box(side, 2) is None and colour_box(side, 1) is None
    assert np.allclose(colour_box(deep, 1), (128, 176, 159, 239), atol=2)
    assert colour_box(hidden, 0) is None  # geom group 0 (robosuite's collision geoms) is hidden, as in the window
    assert side[5, 5].tolist() == list(BACKGROUND_RGB)  # nothing there: grey, not the (white) skybox


def test_scene_option_uses_the_human_windows_groups():
    pytest.importorskip("mujoco")
    plain = scene_option(SimpleNamespace())  # no robosuite renderer: hide group 0 only
    assert plain.geomgroup[0] == 0 and plain.geomgroup[1] == 1
    vopt = SimpleNamespace(geomgroup=np.array([0, 1, 0, 1, 0, 0], np.uint8), sitegroup=np.zeros(6, np.uint8))
    option = scene_option(SimpleNamespace(sim=SimpleNamespace(_render_context_offscreen=SimpleNamespace(vopt=vopt))))
    assert list(option.geomgroup) == [0, 1, 0, 1, 0, 0] and not any(option.sitegroup)


def test_agent_views_capture_two_pngs_of_the_snapshot():
    mujoco = pytest.importorskip("mujoco")
    cv2 = pytest.importorskip("cv2")
    model = mujoco.MjModel.from_xml_string(ORTHO_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    env = SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=model), data=SimpleNamespace(_data=data)))
    snap = butter_snapshot(shift=0.10, z0=0.0)  # the hand over the red box
    views = AgentViews()
    try:
        try:
            images = views.capture(env, snap, 256)
        except Exception as exc:
            pytest.skip("no OpenGL context: {}: {}".format(type(exc).__name__, exc))
    finally:
        views.close()
    assert [(i.name, i.width, i.height) for i in images] == [("top view", 256, 256), ("side view", 256, 256)]
    for image in images:
        assert cv2.imdecode(np.frombuffer(image.png, np.uint8), cv2.IMREAD_COLOR).shape == (256, 256, 3)
    assert set(AgentViews.describe()) >= {"top view", "side view", "grid_cm"}


# ------------------------------------------------------------------ scripted stand-in
def test_scripted_agent_first_reply_is_a_key_after_opening_the_hand():
    snap = make_snapshot()
    assert destination("basket_1_contain_region", snap).name == "basket_1"
    agent = ScriptedAgent()
    reply = parse_reply(agent.ask("", snap).text)
    assert not reply.problems and [c.kind for c in reply.commands] == ["spacemouse", "key"]
    assert reply.commands[0].hand == PINCH_READY and reply.commands[1].key == 1
    second = parse_reply(agent.ask("", snap).text)  # the pinch point is far from the ketchup: SpaceMouse moves
    assert [c.kind for c in second.commands] == ["spacemouse"] and any(second.commands[0].spacemouse)


def test_scripted_spacemouse_inverse_moves_the_planned_way():
    config = WristConfig.load(CONFIG)
    agent = AgentSpaceMouse(config)
    rotation = agent.mapper.control_rotation
    move = 0.05 * rotation[:, 0]  # 5 cm along the first control axis (no snapping in play)
    numbers, duration = spacemouse_for(move, 0.10, rotation, config.axis_inversion)
    total = np.zeros(3)
    for _ in range(int(round(duration / DT))):
        total += agent.map(numbers)[0][:3]
    assert not agent.map([0.0] * 6)[0].any()
    cosine = float(total @ move) / (np.linalg.norm(total) * np.linalg.norm(move))
    assert cosine > 0.999 and 0.8 < np.linalg.norm(total) / 0.05 < 1.3
