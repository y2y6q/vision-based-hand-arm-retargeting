"""Offline tests of the direction 2 pieces (no simulator window, no Claude).

The 20-motor hand (1A's finger motors unchanged, the two wrist motors with the Shadow ranges, top speeds), the
move / turn commands (limits, reports, what is refused), the runner (speed x 0.05 s straight to the composer, no
ramp, stop at the end), the texts (only the controls differ from 1A v2; GRASPING word for word), the entry's swaps
and the scripted stand-in.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys

import numpy as np
import pytest

AGENT_DIR = Path(__file__).resolve().parents[1]
ROOT = AGENT_DIR.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AGENT_DIR))

from llm_agent import commands as commands_1a  # noqa: E402
from llm_agent import prompt as prompt_1a  # noqa: E402
from llm_agent import prompt_2  # noqa: E402
from llm_agent.commands_2 import MAX_MOVE_CM_S, MAX_TURN_DEG_S, Command, parse_reply  # noqa: E402
from llm_agent.executor_2 import NoKeys, VelocityArm, VelocityRunner  # noqa: E402
from llm_agent.hand import FULL_BEND_S, MOTOR_NAMES, MOTORS, FingerMotors  # noqa: E402
from llm_agent.hand_full import ALL_NAMES, FULL_RANGE_S, WRIST_MOTORS, FullHand  # noqa: E402
from llm_agent.scene import ObjectBox, Snapshot  # noqa: E402

DT = 0.05


# ------------------------------------------------------------------ the hand
def test_hand_is_the_1a_finger_motors_plus_two_wrist_motors():
    assert ALL_NAMES == MOTOR_NAMES + ("wrist_side", "wrist_flex")
    assert [m.actuator for m in WRIST_MOTORS] == [0, 1] and [m.joint for m in WRIST_MOTORS] == ["WRJ2", "WRJ1"]
    hand, one_a = FullHand(), FingerMotors()
    values = {m.name: (0.7 if not m.signed else -0.4) for m in MOTORS}
    for h in (hand, one_a):
        h.apply(values, None)
        for _ in range(20):
            h.step(DT)
    assert np.allclose(hand.joint_targets(), one_a.joint_targets())  # same finger targets, wrist 0
    assert hand.joint_targets()[0] == hand.joint_targets()[1] == 0.0
    assert FullHand.parse({"wrist_flex": 2, "thumb_swing": -1, "wrist_twist": 1}, 3, problems := []) == \
        {"wrist_flex": 1.0, "thumb_swing": 0.0}
    assert problems == ["command 3: wrist_flex 2 is outside -1..1, used 1",
                        "command 3: thumb_swing -1 is outside 0..1, used 0",
                        "command 3: unknown hand motor 'wrist_twist', ignored"]


def test_wrist_ranges_are_the_shadow_ctrlranges_and_every_setting_fits():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "shadow_hand" / "right_hand.xml"))
    low, high = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    for motor in WRIST_MOTORS:
        assert motor.low_rad == pytest.approx(low[motor.actuator], abs=1e-6)
        assert motor.high_rad == pytest.approx(high[motor.actuator], abs=1e-6)
        assert motor.to_radians(-1.0) == pytest.approx(motor.low_rad) and motor.to_radians(1.0) == motor.high_rad
        assert motor.to_radians(0.0) == 0.0 and motor.to_radians(-0.5) == pytest.approx(0.5 * motor.low_rad)
    rng = np.random.default_rng(1)
    hand = FullHand()
    for _ in range(200):
        hand.values = rng.uniform([m.low for m in hand_motors()], [m.high for m in hand_motors()])
        targets = hand.joint_targets()
        assert np.all(targets >= low - 1e-4) and np.all(targets <= high + 1e-4)


def hand_motors():
    from llm_agent.hand_full import ALL_MOTORS

    return ALL_MOTORS


def test_top_speeds_every_motor_end_to_end_in_05_s_and_1a_unchanged():
    assert FULL_RANGE_S == 0.5 and FULL_BEND_S == 0.4  # direction 2: Shadow 1.0 Hz full range; 1A / 1B keep 0.4 s
    hand = FullHand()
    assert hand.apply({"index_base_bend": 1.0, "index_spread": -1.0, "wrist_side": -1.0, "wrist_flex": 1.0},
                      None) == []
    for _ in range(4):  # 0.2 s: 40% of every range
        hand.step(DT)
    state = hand.state()
    assert state["index_base_bend"] == pytest.approx(0.4) and state["index_spread"] == pytest.approx(-0.8)
    assert state["wrist_side"] == pytest.approx(-0.8) and state["wrist_flex"] == pytest.approx(0.8)
    for _ in range(6):  # 0.5 s in all: every motor at its end
        hand.step(DT)
    assert hand.state() == {**state, "index_base_bend": 1.0, "index_spread": -1.0, "wrist_side": -1.0,
                                 "wrist_flex": 1.0} and not hand.moving
    assert hand.apply({"wrist_side": 1.0, "thumb_swing": 1.0}, 0.2) == [
        "wrist_side needs 0.50 s at the top speed", "thumb_swing needs 0.50 s at the top speed"]
    for _ in range(10):
        hand.step(DT)
    assert hand.state()["wrist_side"] == 1.0 and hand.state()["thumb_swing"] == 1.0 and not hand.pending()
    one_a = FingerMotors()  # 1A: straight to fully bent still in 0.4 s
    one_a.apply({"index_base_bend": 1.0}, None)
    for _ in range(4):
        one_a.step(DT)
    assert one_a.state()["index_base_bend"] == pytest.approx(0.2 / FULL_BEND_S)
    described = FullHand().describe()
    assert described["interface"].startswith("2:") and described["full_range_s"] == 0.5
    assert described["max_units_per_s"]["index_base_bend"] == 2.0 and described["max_units_per_s"]["wrist_flex"] == 4.0


# ------------------------------------------------------------------ commands
def test_parse_reads_move_turn_hand_and_done():
    reply = parse_reply('{"plan": "go", "commands": [{"move": [5, 0, -8], "turn": [0, 0, 20], "duration": 1.2, '
                        '"hand": {"index_base_bend": 0.6, "wrist_flex": 0.2}}, {"hand": {"thumb_swing": 1}, '
                        '"duration": 0.4}, {"turn": [0, 10, 0], "duration": 0.33}, {"done": true}, '
                        '{"move": [1, 0, 0], "duration": 1}]}')
    assert reply.problems == [] and reply.plan == "go" and reply.done
    first, second, third, done = reply.commands
    assert first.move == (5.0, 0.0, -8.0) and first.turn == (0.0, 0.0, 20.0) and first.duration_s == 1.2
    assert first.hand == {"index_base_bend": 0.6, "wrist_flex": 0.2} and first.ticks == 24
    assert second.move == second.turn == (0.0, 0.0, 0.0) and second.hand == {"thumb_swing": 1.0}
    assert third.duration_s == 0.35 and done.kind == "done"
    assert first.text() == "move [5, 0, -8] cm/s turn [0, 0, 20] deg/s 1.20 s hand {index_base_bend 0.6, wrist_flex 0.2}"
    assert second.text() == "wait 0.40 s hand {thumb_swing 1}"
    assert first.as_dict() == {"move": [5.0, 0.0, -8.0], "turn": [0.0, 0.0, 20.0], "duration": 1.2,
                               "hand": {"index_base_bend": 0.6, "wrist_flex": 0.2}}


def test_parse_scales_fast_commands_down_and_says_so():
    assert MAX_MOVE_CM_S == 170.0 and MAX_TURN_DEG_S == 143.2  # Franka Panda: 1.7 m/s, 2.5 rad/s
    reply = parse_reply('{"plan": "", "commands": [{"move": [240, 0, -180], "duration": 1}, '
                        '{"turn": [0, 0, -300], "duration": 0.5}, {"move": [170, 0, 0], "turn": [143.2, 0, 0], '
                        '"duration": 3}]}')
    fast, spin, edge = reply.commands
    assert math.hypot(*fast.move) == pytest.approx(MAX_MOVE_CM_S) and fast.move[0] == pytest.approx(136.0)
    assert spin.turn == pytest.approx((0.0, 0.0, -MAX_TURN_DEG_S)) and edge.move == (170.0, 0.0, 0.0)
    assert edge.turn == (143.2, 0.0, 0.0) and edge.duration_s == 2.0
    assert reply.problems == [
        "command 1: move speed 300.0 cm/s is over the limit 170 cm/s, scaled down to [136, 0, -102]",
        "command 2: turn speed 300.0 deg/s is over the limit 143.2 deg/s, scaled down to [0, 0, -143.2]",
        "command 3: duration 3 is outside 0.2..2, used 2"]


def test_parse_refuses_the_1a_controls_and_bad_commands():
    reply = parse_reply('{"plan": "", "commands": [{"spacemouse": [0, 0, 1, 0, 0, 0], "duration": 1}, {"key": 2}, '
                        '{"move": [1, 2], "duration": 1}, {"move": [1, 0, 0]}, {"duration": 1}, '
                        '{"done": true, "hand": {"index_base_bend": 0}}, "x"]}')
    assert reply.commands == []
    assert reply.problems == [
        "command 1: there is no spacemouse in this setup (use move / turn / hand), skipped",
        "command 2: there is no key in this setup (use move / turn / hand), skipped",
        "command 3: move needs three numbers (cm/s), skipped",
        "command 4: needs a duration, skipped",
        "command 5: needs move, turn, hand or done, skipped",
        "command 6: done cannot be combined with hand, skipped",
        "command 7: not a JSON object, skipped"]
    assert parse_reply("no json").problems == ["your reply had no JSON object; reply with exactly one JSON object"]
    assert commands_1a.MAX_COMMANDS == 20  # the same limits as 1A
    many = parse_reply('{"commands": [' + ", ".join(['{"move": [1, 0, 0], "duration": 0.2}'] * 25) + "]}")
    assert len(many.commands) == 20 and many.problems == ["only the first 20 commands were run"]


# ------------------------------------------------------------------ the runner
class FakeComposer:
    def __init__(self):
        self.deltas = []

    def hold_here(self):
        pass

    def compose(self, wrist, hand):
        self.deltas.append(np.asarray(wrist, dtype=np.float64).copy())
        return np.concatenate([np.asarray(wrist, dtype=np.float64), np.asarray(hand, dtype=np.float64)])

    def ee_pose(self):
        return np.zeros(3), np.eye(3)


def run(command, runner, limit=100):
    runner.begin(command, 1)
    ticks = []
    while runner.busy and len(ticks) < limit:
        ticks.append(runner.control())
        runner.after_step()
    return ticks


def test_runner_sends_speed_times_dt_straight_to_the_composer():
    composer, hand = FakeComposer(), FullHand()
    runner = VelocityRunner(composer, VelocityArm(), NoKeys(), hand, DT)
    command = parse_reply('{"commands": [{"move": [10, -20, 5], "turn": [0, 0, 40], "duration": 0.5, '
                          '"hand": {"wrist_flex": 1}}]}').commands[0]
    ticks = run(command, runner)
    assert len(ticks) == 10 and runner.result.status == "ok" and runner.result.notes == []
    expected = np.array([0.10 * DT, -0.20 * DT, 0.05 * DT, 0.0, 0.0, math.radians(40.0) * DT])
    for tick in ticks:  # the first tick already at full speed: no ramp, no dead zone, no smoothing
        assert np.allclose(tick.wrist, expected) and tick.owner == "agent" and not np.any(tick.raw_axes)
    assert hand.state()["wrist_flex"] == 1.0 and ticks[-1].hand_targets[1] == pytest.approx(0.488692)
    after = runner.control()  # the command has ended: speed 0 at once
    assert not np.any(after.wrist)


def test_runner_clamps_again_and_waits_for_the_loops_success_check():
    arm = VelocityArm()
    assert np.linalg.norm(arm.delta([300, 0, 0], [0, 0, 0], DT)[:3]) == pytest.approx(1.70 * DT)
    assert np.linalg.norm(arm.delta([0, 0, 0], [0, 400, 0], DT)[3:]) == pytest.approx(math.radians(143.2) * DT)
    composer = FakeComposer()
    runner = VelocityRunner(composer, arm, NoKeys(), FullHand(), DT)
    ticks = run(Command("spacemouse", duration_s=0.6), runner)  # what the loop builds after "done"
    assert len(ticks) == 12 and not any(np.any(t.wrist) for t in ticks) and runner.result.command == "wait 0.60 s"
    runner.begin(parse_reply('{"commands": [{"move": [1, 0, 0], "duration": 2}]}').commands[0], 2)
    runner.control()
    runner.after_step()
    runner.stop("time limit")
    assert runner.result.status == "stopped" and runner.result.stops_reply and runner.result.ticks == 1
    keys = NoKeys("ompl", 0.3, 0.02, None)
    assert not keys.active and keys.tick(DT, None, None) is None and keys.cancel("x") is False
    assert keys.drain_events() == [] and keys.describe()["backend"] == "none"


# ------------------------------------------------------------------ texts
def make_snapshot():
    ketchup = ObjectBox("ketchup_1", "object", np.array([0.10, -0.05, 0.0]), np.array([0.14, -0.01, 0.12]), key=1)
    basket = ObjectBox("basket_1", "object", np.array([0.0, 0.15, 0.0]), np.array([0.2, 0.30, 0.08]), key=2)
    table = ObjectBox("floor_1", "fixture", np.array([-0.5, -0.5, -0.02]), np.array([0.5, 0.5, 0.0]))
    tips = {"th": np.array([0.0, 0.03, 0.30]), "ff": np.array([0.08, 0.02, 0.31]), "mf": np.array([0.08, 0.0, 0.31]),
            "rf": np.array([0.08, -0.02, 0.31]), "lf": np.array([0.07, -0.04, 0.31])}
    return Snapshot(objects=[ketchup, basket, table], palm=np.array([-0.02, 0.0, 0.32]), rotation=np.eye(3),
                    fingers_dir=np.array([1.0, 0.0, 0.0]), palm_dir=np.array([0.0, 0.0, -1.0]), tips=tips,
                    motors=FullHand().state(), goal_states=[["In", "ketchup_1", "basket_1_contain_region"]],
                    goal_status=[False], surface_z=0.0, base=np.array([-0.6, 0.0, 0.0]),
                    pending={"wrist_flex": 0.5}, control_rotation=np.eye(3))


def test_system_prompt_differs_from_1a_only_in_the_controls():
    one_a, two = prompt_1a.system_prompt(20.0), prompt_2.system_prompt(20.0)
    assert prompt_2.PROMPT_VERSION == "agent-2-v2-2026-11-28" and prompt_2.prompt_sha1(20.0) != prompt_1a.prompt_sha1(20.0)
    assert "__" not in two
    for gone in ("SpaceMouse", "spacemouse", "approach planner", "after a number key", "wrist is fixed", '"key"'):
        assert gone not in two, gone
    assert two.count("planner") == 1 and two.count("number key") == 1  # only "no number keys, no planner"
    assert "Nothing sits in between: no 3D mouse, no number keys, no planner." in two
    for name in ALL_NAMES:
        assert "\n- {} (".format(name) in two, name
    assert "- wrist_side (-1..1, -1 = -30 deg, +1 = +10 deg; 0 straight)" in two
    assert "- wrist_flex (-1..1, -1 = -40 deg, +1 = +28 deg; 0 straight)" in two
    assert "The 20 motors:" in two and "the five fingertips and the 20 hand motors." in two
    assert '"move": [vx, vy, vz]' in two
    # the measured top speeds and lag (not the 1.7 m/s limit), and the 0.5 s hand
    assert "the palm point moves at most about 44 cm/s (you may ask for more, but it does not go faster)" in two
    assert "turns follow up to 143.2 deg/s, and a faster turn vector is scaled down to 143.2 deg/s" in two
    assert ("one second at 30 cm/s covers about 28 cm, one second at the top move speed about 43 cm, one second at "
            "143.2 deg/s about 133 deg.") in two
    assert "170" not in two and "1.7 m/s" not in two
    assert "every motor, the wrist included, goes from one end of its range to the other in 0.5 s" in two
    assert "wrist straight (all motors 0)" in two and "[badge N]" in two
    # the 1A finger motor lines word for word
    for line in prompt_1a._motor_lines().split("\n"):
        assert line in two
    # GRASPING, COMMANDS and REPLY are 1A's word for word
    assert one_a.split("\n\nGRASPING (")[1] == two.split("\n\nGRASPING (")[1]
    # VIEWS and the start of FRAME are 1A's apart from the badge sentence
    views_a = one_a.split("VIEWS")[1].split("FRAME")[0]
    views_2 = two.split("VIEWS")[1].split("FRAME")[0]
    assert views_a.replace("Yellow round badges with numbers mark the objects that have a number key.", "") == \
        views_2.replace("Yellow round badges with numbers mark objects; a number is only that object's name "
                        "([badge N] in the object list), not a key.", "")
    assert "the limit is 15 s" in prompt_2.system_prompt(15.0)


def test_messages_show_20_hand_motors_and_badges():
    snap = make_snapshot()
    first = prompt_2.first_message("put the ketchup in the basket", snap, 30, 20.0)
    assert first.startswith("TASK: put the ketchup in the basket") and first.endswith("Reply 1 of at most 30.")
    assert "- ketchup_1 [badge 1]: x" in first and "[key " not in first
    assert "\nhand motors: thumb_rotate 0.00" in first and "wrist_side 0.00, wrist_flex 0.00" in first
    assert "still moving: wrist_flex -> 0.50" in first and "finger motors" not in first
    turn = prompt_2.turn_message(["move [1, 0, 0] cm/s 1.00 s: ok"], ["command 2: x"], snap, 2, 30, elapsed_s=1.5,
                                 limit_s=20.0)
    assert turn.replace("hand motors: ", "finger motors: ").replace("[badge ", "[key ") == prompt_1a.turn_message(
        ["move [1, 0, 0] cm/s 1.00 s: ok"], ["command 2: x"], snap, 2, 30, elapsed_s=1.5, limit_s=20.0)


# ------------------------------------------------------------------ the entry and the stand-in
def _imported_from(path, modules):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[-1] in modules for alias in node.names}


def test_the_entry_swaps_every_control_name_and_puts_them_back():
    import run_agent_2_collect as entry_2
    import run_agent_collect as entry_1a
    from llm_agent import episode

    imported = _imported_from(AGENT_DIR / "llm_agent" / "episode.py",
                              {"hand", "prompt", "commands", "executor", "spacemouse", "planner_keys"})
    assert imported - {"MAX_COMMANDS"} | {"DIRECTION", "SceneReader"} == set(entry_2.EPISODE_SWAPS)
    assert _imported_from(AGENT_DIR / "run_agent_collect.py", {"prompt", "scripted"}) <= set(entry_2.ENTRY_SWAPS)
    before = {name: getattr(episode, name) for name in entry_2.EPISODE_SWAPS}
    before_entry = {name: getattr(entry_1a, name) for name in entry_2.ENTRY_SWAPS}
    swapped = entry_2.use_2()
    try:
        assert episode.DIRECTION == "2" and episode.FingerMotors is FullHand and episode.KeyPlanner is NoKeys
        parsed = episode.parse_reply('{"commands": [{"move": [0, 0, 5], "duration": 0.4}]}')
        assert not parsed.problems and parsed.commands[0].move == (0.0, 0.0, 5.0)
        assert episode.Command("spacemouse", duration_s=0.6).text() == "wait 0.60 s"
        parser = entry_1a.build_parser()
        assert entry_1a.DATA_ROOT.as_posix().endswith("data/agent_vs_human/agent_2")
        assert parser.get_default("log_root").as_posix().endswith("outputs/libero_agent/agent_2")
        assert "direction 2" in parser.description
    finally:
        for module, name, value in reversed(swapped):
            setattr(module, name, value)
    assert {name: getattr(episode, name) for name in entry_2.EPISODE_SWAPS} == before
    assert {name: getattr(entry_1a, name) for name in entry_2.ENTRY_SWAPS} == before_entry
    assert episode.DIRECTION == "1A" and entry_1a.PROMPT_VERSION == prompt_1a.PROMPT_VERSION


def test_scripted_stand_in_sends_direction_2_commands():
    from llm_agent.scripted_2 import ScriptedFullAgent, move_commands

    reply = parse_reply(ScriptedFullAgent((1, -1, -1, 1, -1, -1)).ask("", make_snapshot()).text)
    assert not reply.problems and reply.commands[0].hand and reply.commands[0].move == (0.0, 0.0, 0.0)
    assert all(c.kind == "move" for c in reply.commands)
    pieces = move_commands([0.5, 0.0, 0.0], 0.2)  # 2.57 s at 20 cm/s: two commands, each 0.2-2 s
    assert len(pieces) == 2 and all(0.2 <= p["duration"] <= 2.0 for p in pieces)
    covered = sum(p["move"][0] / 100.0 * p["duration"] for p in pieces)
    assert covered == pytest.approx(0.5 + 0.2 * 0.07, abs=0.01)
