"""Offline tests of the human collection wrapper (no simulator, no SpaceMouse): modes, settings, bookkeeping."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

HUMAN_DIR = Path(__file__).resolve().parents[1]
ROOT = HUMAN_DIR.parents[2]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("run_human_collect", HUMAN_DIR / "run_human_collect.py")
human = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = human  # dataclasses look the module up while the class is made
assert _spec.loader is not None
_spec.loader.exec_module(human)

import wrist_teleop.libero_collect_teleop as entry  # noqa: E402
from wrist_teleop.libero_collection import ATTEMPTS_CSV, AttemptTable  # noqa: E402

PANEL_KW = dict(task_id=4, language="put the ketchup in the basket", labels=["In ketchup basket"], status=[False],
                started=True, met_before_start=False, hold_count=0, hold_steps=10, elapsed_s=1.0, disturbed=[],
                saved=3, target=100, rate_text="3/4", recording=None, limit_s=20.0)


def test_the_four_tasks():
    assert human.TASKS == {"ketchup": ("libero_object", 4), "tomato_sauce": ("libero_object", 5),
                           "butter": ("libero_object", 6), "bowl": ("libero_spatial", 2)}
    settings = human.HumanSettings(task="bowl")
    assert (settings.suite, settings.task_id) == ("libero_spatial", 2)
    assert (human.BASE_SEED, human.PRACTICE_SEED, human.MAX_ROBOT_S, human.DEMOS_PER_TASK) == (2026, 2027, 20.0, 50)
    assert human.DATA_ROOT == ROOT / "data" / "agent_vs_human" / "human"
    assert ROOT / "data" not in human.PRACTICE_ROOT.parents  # practice never goes into data/


def test_panels_say_the_mode_and_the_limit():
    lines = human.banner_panel(entry.collection_panel, "practice")(**PANEL_KW)
    texts = [text for text, _ in lines]
    assert texts[0] == human.PRACTICE_BANNER and "Q" in texts[0]
    assert not any(text.startswith("successes ") for text in texts)
    assert "practice successes 3 - nothing is saved" in texts
    assert "running   1.0 / 20 s" in texts
    assert not any("S:" in text for text in texts)  # no recording line (recording=None)
    assert "1-9: approach a target   0: cancel   L: rays" in texts  # M is off
    real = human.banner_panel(entry.collection_panel, "real")(**PANEL_KW)
    plain = entry.collection_panel(**PANEL_KW)
    assert real[0][0] == human.REAL_BANNER and len(real[1:]) == len(plain)
    assert [text for text, _ in real[1:]] == [text.replace("   M: hand mount", "") for text, _ in plain]


def test_panel_without_a_limit_is_unchanged():
    kw = dict(PANEL_KW, recording=False)
    kw.pop("limit_s")
    texts = [text for text, _ in entry.collection_panel(**kw)]
    assert "running   1.0 s" in texts and "not recording   S: record this attempt from now" in texts
    waiting = [text for text, _ in entry.collection_panel(**dict(kw, started=False))]
    assert "waiting for the SpaceMouse / 1-9 - the timer starts on the first move" in waiting


def test_entry_mode_patches_and_restores():
    panel = entry.collection_panel
    with human.entry_mode("practice"):
        assert entry.collection_panel is not panel
    assert entry.collection_panel is panel


class FakeEntry:
    """Stands in for run_libero_collect: writes attempt rows and ends as a script says."""

    def __init__(self, script):
        self.script = list(script)  # per call: (successes, failures, reason)
        self.calls = []

    def __call__(self, config, **kwargs):
        successes, failures, reason = self.script.pop(0)
        self.calls.append(kwargs)
        table = AttemptTable(Path(kwargs["output_root"]) / kwargs["suite"] / ATTEMPTS_CSV)
        for result in ["success"] * successes + ["failed"] * failures:
            table.append({"attempt": table.next_attempt_number(), "task_id": kwargs["tasks"][0], "result": result,
                          "time_s": 12.5})
        return SimpleNamespace(exit_code=0, reason=reason)


def settings_for(tmp_path, **kw):
    base = dict(task="tomato_sauce", demos_per_task=2, operator="t", data_root=tmp_path / "data",
                practice_root=tmp_path / "practice")
    base.update(kw)
    return human.HumanSettings(**base)


def test_practice_writes_nothing_into_the_data(tmp_path):
    fake = FakeEntry([(1, 2, "views:Q")])
    result = human.run_human_collect(None, settings_for(tmp_path, mode="practice"), runner=fake, language="sauce")
    call = fake.calls[0]
    assert (call["suite"], call["tasks"], call["seed"], call["save_demos"]) == ("libero_object", [5], 2027, False)
    assert call["demos_per_task"] == human.PRACTICE_MAX_SUCCESSES and call["max_robot_s"] == 20.0
    assert (call["hand_mount"], call["mount_switch"], call["record_every_attempt"]) == ("forward", False, False)
    assert Path(call["output_root"]).parent == tmp_path / "practice" and "demo_root" not in call
    assert not (tmp_path / "data").exists()
    assert result.reason == "practice ended (Q: quit)" and result.exit_code == 0
    rows = human.read_practice_rows(tmp_path / "practice" / human.PRACTICE_CSV)
    assert [(r["suite"], r["task_id"], r["task"], r["practice_attempts"], r["practice_successes"], r["ended_by"])
            for r in rows] == [("libero_object", "5", "sauce", "3", "1", "Q: quit")]
    assert rows[0]["practice_time_s"] == "37.5" and rows[0]["operator"] == "t"
    with (tmp_path / "practice" / human.PRACTICE_CSV).open("rb") as stream:
        assert stream.read(3) == b"\xef\xbb\xbf"  # Excel opens it as UTF-8


def test_real_collection_settings_and_stop_reasons(tmp_path):
    fake = FakeEntry([(1, 1, "views:Q"), (1, 0, "all tasks done")])
    settings = settings_for(tmp_path, mode="real")
    first = human.run_human_collect(None, settings, runner=fake)
    call = fake.calls[0]
    assert (call["suite"], call["tasks"], call["seed"], call["save_demos"]) == ("libero_object", [5], 2026, True)
    assert Path(call["output_root"]) == Path(call["demo_root"]) == tmp_path / "data"
    assert (call["demos_per_task"], call["max_robot_s"], call["record_every_attempt"]) == (2, 20.0, True)
    assert (call["hand_mount"], call["mount_switch"]) == ("forward", False)
    assert first.reason == "stopped (Q: quit); the same command resumes"
    second = human.run_human_collect(None, settings, runner=fake)  # the same command again
    assert second.reason == "2 successes reached"
    third = human.run_human_collect(None, settings, runner=fake)  # full: the entry is not started
    assert third.reason == "already 2 successes" and len(fake.calls) == 2
    assert not (tmp_path / "practice").exists()


def test_command_line():
    args = human.parse_args(["--task", "butter", "--mode", "real"])
    assert (args.task, args.mode, args.demos_per_task, args.data_root) == ("butter", "real", 50, human.DATA_ROOT)
    assert human.parse_args(["--list"]).list
    for bad in (["--task", "butter"], ["--mode", "real"], ["--task", "soup", "--mode", "real"],
                ["--task", "bowl", "--mode", "test"]):
        with pytest.raises(SystemExit):
            human.parse_args(bad)


def test_list_progress(tmp_path):
    table = AttemptTable(tmp_path / "data" / "libero_spatial" / ATTEMPTS_CSV)
    for result in ("success", "failed", "success"):
        table.append({"attempt": table.next_attempt_number(), "task_id": 2, "result": result, "time_s": 9})
    human.append_practice_row(tmp_path / "practice" / human.PRACTICE_CSV,
                              {"suite": "libero_spatial", "task_id": 2, "practice_attempts": 4})
    lines = human.list_progress(tmp_path / "data", tmp_path / "practice")
    assert [line.split()[0] for line in lines] == ["ketchup", "tomato_sauce", "butter", "bowl"]
    assert "2/50 successes, 3 attempts" in lines[3] and "practice: 1 session(s), 4 attempts" in lines[3]
    assert "0/50 successes, 0 attempts" in lines[0]


def test_written_csv_has_the_documented_columns(tmp_path):
    path = tmp_path / "p.csv"
    human.append_practice_row(path, {"task_id": 4, "unknown": "x"})
    human.append_practice_row(path, {"task_id": 5})
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == human.PRACTICE_FIELDS
        assert [row["task_id"] for row in reader] == ["4", "5"]
