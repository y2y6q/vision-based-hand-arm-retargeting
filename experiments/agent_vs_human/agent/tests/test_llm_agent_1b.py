"""Offline tests of the direction-1B pieces (no simulator window, no Claude).

The 7 finger knobs (names, ranges, proportions, every setting inside the Shadow ranges), knob motion at the 1A top
speed, parsing, the 20 Shadow targets, the same interface as the 1A hand (and the command runner driving it), and
the 1B texts: only the hand differs from 1A v2.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

AGENT_DIR = Path(__file__).resolve().parents[1]
ROOT = AGENT_DIR.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AGENT_DIR))

from llm_agent import prompt as prompt_1a  # noqa: E402
from llm_agent import prompt_1b  # noqa: E402
from llm_agent.commands import parse_reply  # noqa: E402
from llm_agent.executor import CommandRunner  # noqa: E402
from llm_agent.hand import ACTUATORS, FULL_BEND_S, MOTOR_NAMES, FingerMotors  # noqa: E402
from llm_agent.hand_knobs import (  # noqa: E402
    FIXED_MOTORS, KNOB_BY_NAME, KNOB_NAMES, KNOBS, KnobHand, motor_values_for, targets_for)
from llm_agent.scene import ObjectBox, Snapshot  # noqa: E402
from llm_agent.spacemouse import AgentSpaceMouse  # noqa: E402
from wrist_teleop.config import WristConfig  # noqa: E402

CONFIG = ROOT / "configs" / "spacemouse_wrist.json"
DT = 0.05


# ------------------------------------------------------------------ the knobs
def test_knob_table_is_the_decided_one():
    assert KNOB_NAMES == ("thumb_oppose", "thumb_bend", "index_bend", "middle_bend", "ring_bend", "little_bend",
                          "spread")
    assert [knob.signed for knob in KNOBS] == [False] * 6 + [True]
    driven = [motor for knob in KNOBS for motor, _ in knob.drives]
    assert len(driven) == len(set(driven)) and sorted(driven + list(FIXED_MOTORS)) == sorted(MOTOR_NAMES)
    assert FIXED_MOTORS == ("thumb_hub", "middle_spread")
    assert all(0.0 < abs(coef) <= 1.0 for knob in KNOBS for _, coef in knob.drives)  # never faster than 1A
    for finger in ("index", "middle", "ring", "little"):  # 0.5: the root and both outer joints half way
        drives = dict(KNOB_BY_NAME[finger + "_bend"].drives)
        assert drives[finger + "_base_bend"] == drives[finger + "_tip_bend"] == 1.0
    assert dict(KNOB_BY_NAME["little_bend"].drives)["little_cup"] == 0.5
    assert dict(KNOB_BY_NAME["thumb_oppose"].drives) == {"thumb_swing": 1.0, "thumb_rotate": 0.5}
    assert dict(KNOB_BY_NAME["thumb_bend"].drives) == {"thumb_mid_bend": 1.0, "thumb_tip_bend": 1.0}
    assert dict(KNOB_BY_NAME["spread"].drives) == {"index_spread": 1.0, "ring_spread": -0.5, "little_spread": -1.0}


def test_every_knob_setting_stays_inside_the_shadow_ranges():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "shadow_hand" / "right_hand.xml"))
    low, high = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    lows, highs = [knob.low for knob in KNOBS], [knob.high for knob in KNOBS]
    rng = np.random.default_rng(0)
    for values in [lows, highs] + [list(rng.uniform(lows, highs)) for _ in range(200)]:
        targets = targets_for(motor_values_for(values))
        assert targets.shape == (ACTUATORS,) and targets[0] == targets[1] == 0.0  # wrist fixed
        assert np.all(targets >= low - 1e-4) and np.all(targets <= high + 1e-4), values


def test_knobs_give_the_1a_motors_in_fixed_proportions():
    hand = KnobHand()
    hand.apply({"index_bend": 0.5, "thumb_oppose": 1.0, "little_bend": 1.0, "spread": 1.0}, None)
    for _ in range(8):
        hand.step(DT)
    assert not hand.moving
    motors = hand.motor_values()
    assert motors["index_base_bend"] == motors["index_tip_bend"] == 0.5 and motors["middle_base_bend"] == 0.0
    assert motors["thumb_swing"] == 1.0 and motors["thumb_rotate"] == pytest.approx(0.5)
    assert motors["little_base_bend"] == 1.0 and motors["little_cup"] == pytest.approx(0.5)
    assert (motors["index_spread"], motors["middle_spread"], motors["ring_spread"], motors["little_spread"]) == \
        (1.0, 0.0, -0.5, -1.0)
    targets = hand.joint_targets()
    assert targets[8] == pytest.approx(0.5 * 1.5708) and targets[9] == pytest.approx(0.5 * 3.1415)  # FFJ3, FFJ0
    assert targets[3] == pytest.approx(1.22173) and targets[2] == pytest.approx(0.5 * 1.0472)  # THJ4, THJ5
    assert targets[7] == pytest.approx(-0.349066)  # index toward the thumb (FFJ4 flipped, as in 1A)
    # the same 20 targets the 1A hand gives for the same motor values
    same = FingerMotors()
    same.values = np.array([motors[name] for name in MOTOR_NAMES])
    assert np.allclose(same.joint_targets(), targets)


def test_knob_motion_is_linear_with_the_1a_top_speed():
    hand = KnobHand()
    assert hand.apply({"index_bend": 0.5}, 1.0) == []
    for _ in range(10):
        hand.step(DT)
    assert hand.state()["index_bend"] == pytest.approx(0.25) and hand.moving and hand.pending() == {"index_bend": 0.5}
    for _ in range(10):
        hand.step(DT)
    assert hand.state()["index_bend"] == 0.5 and not hand.moving and hand.pending() == {}
    assert hand.apply({"middle_bend": 1.0}, 0.2) == ["middle_bend needs {:.2f} s at the top speed".format(FULL_BEND_S)]
    for _ in range(4):
        hand.step(DT)
    assert hand.state()["middle_bend"] == pytest.approx(0.2 / FULL_BEND_S)
    before = hand.motor_values()
    hand.apply({"thumb_oppose": 1.0, "spread": -1.0, "little_bend": 1.0}, None)  # with a key: top speed
    hand.step(DT)
    after = hand.motor_values()
    assert max(abs(after[name] - before[name]) for name in MOTOR_NAMES) == pytest.approx(DT / FULL_BEND_S)
    assert KnobHand().describe()["full_bend_s"] == pytest.approx(FULL_BEND_S)


def test_parse_checks_knob_names_numbers_and_ranges():
    problems = []
    out = KnobHand.parse({"index_bend": 1.4, "spread": -2, "thumb_bend": "x", "index_base_bend": 0.5,
                          " ring_bend ": 0.3}, 2, problems)
    assert out == {"index_bend": 1.0, "spread": -1.0, "ring_bend": 0.3}
    assert problems == ["command 2: index_bend 1.4 is outside 0..1, used 1",
                        "command 2: spread -2 is outside -1..1, used -1",
                        "command 2: thumb_bend needs a number, ignored",
                        "command 2: unknown hand knob 'index_base_bend', ignored"]  # a 1A motor is not a knob
    problems = []
    assert KnobHand.parse([0.5], 1, problems) is None
    assert problems == ['command 1: "hand" must be an object of knob: value, ignored']
    reply = parse_reply('{"plan": "close", "commands": [{"hand": {"index_bend": 0.4}, "duration": 0.5}]}',
                        KnobHand.parse)
    assert not reply.problems and reply.commands[0].kind == "spacemouse"
    assert reply.commands[0].hand == {"index_bend": 0.4}


# ------------------------------------------------------------------ the same interface as the 1A hand
class FakeComposer:
    def hold_here(self):
        pass

    def set_goal(self, pos, rot):
        raise AssertionError("no planner in these tests")

    def compose(self, wrist, hand):
        return np.concatenate([np.asarray(wrist, dtype=np.float64), np.asarray(hand, dtype=np.float64)])

    def ee_pose(self):
        return np.zeros(3), np.eye(3)


class IdleKeys:
    active = False

    def tick(self, dt, pos, rot):
        return None

    def cancel(self, reason):
        return False

    def drain_events(self):
        return []


def test_knob_hand_has_the_1a_hand_interface():
    for name in ("kind", "parse", "apply", "step", "moving", "joint_targets", "state", "pending", "describe"):
        assert hasattr(FingerMotors, name) and hasattr(KnobHand, name), name
    motors, knobs = FingerMotors().describe(), KnobHand().describe()
    assert set(motors) - {"motors"} <= set(knobs) and knobs["interface"] == "1B: 7 finger knobs"
    assert knobs["motors_fixed_at_0"] == ["thumb_hub", "middle_spread"]


def test_command_runner_drives_the_knob_hand():
    hand = KnobHand()
    runner = CommandRunner(FakeComposer(), AgentSpaceMouse(WristConfig.load(CONFIG)), IdleKeys(), hand, DT)
    reply = parse_reply('{"plan": "p", "commands": [{"hand": {"index_bend": 0.5, "thumb_oppose": 1}, '
                        '"duration": 0.4}]}', KnobHand.parse)
    runner.begin(reply.commands[0], 1)
    ticks = []
    while runner.busy and len(ticks) < 50:
        ticks.append(runner.control())
        runner.after_step()
    assert len(ticks) == 8 and runner.result.status == "ok" and runner.result.notes == []
    assert hand.state()["index_bend"] == 0.5 and hand.state()["thumb_oppose"] == 1.0  # 0 -> 1 in 0.4 s: top speed
    assert np.allclose(ticks[-1].hand_targets, hand.joint_targets()) and not np.any(ticks[-1].action[:6])
    assert ticks[0].hand_targets[8] == pytest.approx(0.5 * 1.5708 / 8)  # FFJ3 moves a step per tick


# ------------------------------------------------------------------ texts
def make_snapshot():
    ketchup = ObjectBox("ketchup_1", "object", np.array([0.10, -0.05, 0.0]), np.array([0.14, -0.01, 0.12]), key=1)
    basket = ObjectBox("basket_1", "object", np.array([0.0, 0.15, 0.0]), np.array([0.2, 0.30, 0.08]), key=2)
    table = ObjectBox("floor_1", "fixture", np.array([-0.5, -0.5, -0.02]), np.array([0.5, 0.5, 0.0]))
    tips = {"th": np.array([0.0, 0.03, 0.30]), "ff": np.array([0.08, 0.02, 0.31]), "mf": np.array([0.08, 0.0, 0.31]),
            "rf": np.array([0.08, -0.02, 0.31]), "lf": np.array([0.07, -0.04, 0.31])}
    return Snapshot(objects=[ketchup, basket, table], palm=np.array([-0.02, 0.0, 0.32]), rotation=np.eye(3),
                    fingers_dir=np.array([1.0, 0.0, 0.0]), palm_dir=np.array([0.0, 0.0, -1.0]), tips=tips,
                    motors=KnobHand().state(), goal_states=[["In", "ketchup_1", "basket_1_contain_region"]],
                    goal_status=[False], surface_z=0.0, base=np.array([-0.6, 0.0, 0.0]),
                    pending={"index_bend": 0.5}, control_rotation=np.eye(3))


def _between(text, start, end):
    return text.split(start)[1].split(end)[0]


def test_1b_system_prompt_differs_from_1a_only_in_the_hand():
    one_a, one_b = prompt_1a.system_prompt(20.0), prompt_1b.system_prompt(20.0)
    assert prompt_1b.PROMPT_VERSION.startswith("agent-1B") and prompt_1b.prompt_sha1(20.0) != prompt_1a.prompt_sha1(20.0)
    assert "__" not in one_b and "motor" not in one_b.lower()
    for name in KNOB_NAMES:
        assert "\n- {} (".format(name) in one_b, name
    assert "The 7 knobs:" in one_b and "(all knobs 0)" in one_b and "the five fingertips and the 7 finger knobs" in one_b
    assert "a knob goes from 0 to 1 (straight to fully bent) in {:g} s".format(FULL_BEND_S) in one_b
    assert "they touch at about -0.3" in one_b
    assert "(1: swung 70 deg, turned 30 deg)" in one_b and "(1: 90 deg at the root, 90 deg at each outer joint)" in one_b
    # everything but the hand is the 1A v2 text
    swaps = (("18 finger motors", "7 finger knobs"), ("finger motors.", "finger knobs."), ("all motors 0", "all knobs 0"))
    head_a, head_b = one_a.split("\n\nHAND: ")[0], one_b.split("\n\nHAND: ")[0]
    for old, new in swaps:
        head_a = head_a.replace(old, new)
    assert head_a == head_b
    tail_a, tail_b = one_a.split("\n\nGRASPING (")[1], one_b.split("\n\nGRASPING (")[1]
    assert tail_a.replace("motor values", "knob values") == tail_b
    assert not any(ch.isdigit() for ch in _between(one_b, "GRASPING", "COMMANDS run"))  # still words only
    assert "the limit is 15 s" in prompt_1b.system_prompt(15.0)


def test_1b_messages_show_knobs_not_motors():
    snap = make_snapshot()
    first = prompt_1b.first_message("put the ketchup in the basket", snap, 30, 20.0)
    assert first.startswith("TASK: put the ketchup in the basket") and first.endswith("Reply 1 of at most 30.")
    assert "\nfinger knobs: thumb_oppose 0.00, thumb_bend 0.00, index_bend 0.00" in first
    assert "still moving: index_bend -> 0.50" in first and "finger motors" not in first
    turn = prompt_1b.turn_message(["hand only: ok"], ["command 1: unknown hand knob 'x', ignored"], snap, 2, 30,
                                  elapsed_s=1.5, limit_s=20.0)
    assert "\nfinger knobs: " in turn and "finger motors" not in turn and "Robot time used: 1.5 of 20 s." in turn
    # apart from the label, the same text as 1A
    assert turn.replace("finger knobs: ", "finger motors: ") == prompt_1a.turn_message(
        ["hand only: ok"], ["command 1: unknown hand knob 'x', ignored"], snap, 2, 30, elapsed_s=1.5, limit_s=20.0)


# ------------------------------------------------------------------ the 1B entry and stand-in
def _imported_from(path, modules):
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[-1] in modules for alias in node.names}


def test_the_1b_entry_swaps_every_1a_name_and_puts_them_back():
    import run_agent_1b_collect as entry_1b
    import run_agent_collect as entry_1a
    from llm_agent import episode

    # every name the loop and the 1A entry take from the 1A hand / texts / stand-in is swapped
    assert _imported_from(AGENT_DIR / "llm_agent" / "episode.py", {"hand", "prompt"}) | {"DIRECTION", "parse_reply"} \
        == set(entry_1b.EPISODE_SWAPS)
    assert _imported_from(AGENT_DIR / "run_agent_collect.py", {"prompt", "scripted"}) <= set(entry_1b.ENTRY_SWAPS)
    before = (episode.FingerMotors, episode.first_message, episode.parse_reply, entry_1a.DATA_ROOT,
              entry_1a.ScriptedAgent, entry_1a.__doc__)
    swapped = entry_1b.use_1b()
    try:
        assert episode.FingerMotors is KnobHand and episode.DIRECTION == "1B"
        assert episode.PROMPT_VERSION == prompt_1b.PROMPT_VERSION and episode.turn_message is prompt_1b.turn_message
        parsed = episode.parse_reply('{"plan": "p", "commands": [{"hand": {"spread": 0.5}, "duration": 0.4}]}')
        assert not parsed.problems and parsed.commands[0].hand == {"spread": 0.5}
        parser = entry_1a.build_parser()
        assert entry_1a.DATA_ROOT.as_posix().endswith("data/agent_vs_human/agent_1b")
        assert parser.get_default("log_root").as_posix().endswith("outputs/libero_agent/agent_1b")
        assert "direction 1B" in parser.description
    finally:
        for module, name, value in reversed(swapped):
            setattr(module, name, value)
    assert (episode.FingerMotors, episode.first_message, episode.parse_reply, entry_1a.DATA_ROOT,
            entry_1a.ScriptedAgent, entry_1a.__doc__) == before
    assert episode.DIRECTION == "1A" and entry_1a.PROMPT_VERSION == prompt_1a.PROMPT_VERSION


def test_scripted_1b_stand_in_sends_knob_values():
    from llm_agent.scripted_1b import KNOB_PINCH_READY, ScriptedKnobAgent

    reply = parse_reply(ScriptedKnobAgent().ask("", make_snapshot()).text, KnobHand.parse)
    assert not reply.problems and reply.commands[0].hand == KNOB_PINCH_READY and reply.commands[1].key == 1
