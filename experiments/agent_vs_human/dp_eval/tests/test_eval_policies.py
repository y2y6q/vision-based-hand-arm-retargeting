"""Tests of the batch evaluation's torch-free parts (run in .venv-libero or .venv-dp).

    .venv-dp/Scripts/python.exe -m pytest experiments/agent_vs_human/dp_eval/tests -q -p no:faulthandler
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval_policies as ev  # noqa: E402
import preview_core as pc  # noqa: E402


def make_entries(tmp_path):
    for name in ("agent_ketchup", "human_ketchup", "agent_butter", "agent_1b_butter", "human_butter"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "policy.pt").write_bytes(b"")
    return pc.find_policies(tmp_path)


def row(policy, layout, result, robot_s="10.00", source="human", task="butter", infer="120", clipped="0"):
    return {"policy": policy, "layout": str(layout), "result": result, "robot_s": robot_s, "source": source,
            "task": task, "mean_infer_ms": infer, "clipped_steps": clipped}


def test_wilson_interval_known_values():
    low, high = ev.wilson_interval(0, 50)
    assert low == 0.0 and high == pytest.approx(0.0713, abs=1e-4)
    low, high = ev.wilson_interval(50, 50)
    assert low == pytest.approx(0.9287, abs=1e-4) and high == 1.0
    low, high = ev.wilson_interval(25, 50)
    assert low == pytest.approx(0.3664, abs=1e-4) and high == pytest.approx(0.6336, abs=1e-4)
    low, high = ev.wilson_interval(0, 0)
    assert low != low and high != high  # nan: no attempts
    with pytest.raises(ValueError):
        ev.wilson_interval(3, 2)


def test_choose_policies(tmp_path):
    entries = make_entries(tmp_path)
    names = [e.name for e in entries]
    assert names == ["agent_ketchup", "human_ketchup", "agent_butter", "agent_1b_butter", "human_butter"]
    assert ev.choose_policies(entries, "all") == entries
    chosen = ev.choose_policies(entries, "human_butter, 2,human_butter")
    assert [e.name for e in chosen] == ["human_ketchup", "human_butter"]  # list order, no duplicates
    for bad in ("6", "0", "human_cake", " , "):
        with pytest.raises(ValueError):
            ev.choose_policies(entries, bad)


def test_rows_round_trip_and_resume_keys(tmp_path):
    path = tmp_path / "out" / ev.ATTEMPTS_CSV
    ev.append_row(path, row("human_butter", 0, "success"))
    ev.append_row(path, row("human_butter", 1, "timeout", robot_s="30.00"))
    ev.append_row(path, {"policy": "human_butter", "layout": "2", "result": ""})  # unfinished: not skipped
    rows = ev.read_rows(path)
    assert [r["result"] for r in rows] == ["success", "timeout", ""]
    assert list(rows[0]) == list(ev.ATTEMPT_FIELDS)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")  # Excel reads the Chinese-free header either way
    assert path.read_bytes().count(b"\xef\xbb\xbf") == 1
    assert ev.finished_keys(rows) == {("human_butter", 0), ("human_butter", 1)}


def test_summary_counts_rates_and_times(tmp_path):
    entries = make_entries(tmp_path)
    rows = [row("human_butter", i, "success", robot_s=str(10.0 + i)) for i in range(3)]
    rows += [row("human_butter", 3, "timeout", robot_s="30.00"), row("human_butter", 4, "error", robot_s="2.00")]
    rows += [row("agent_ketchup", 0, "timeout", source="agent", task="ketchup"),
             row("agent_ketchup", 0, "success", robot_s="9.00", source="agent", task="ketchup")]  # last one counts
    summary = ev.summarize(rows, entries)
    assert [s["policy"] for s in summary] == ["agent_ketchup", "human_butter"]  # --list order
    ketchup, butter = summary
    assert (ketchup["number"], ketchup["attempts"], ketchup["successes"]) == (1, 1, 1)
    assert (butter["number"], butter["attempts"], butter["successes"]) == (5, 5, 3)
    assert butter["success_rate"] == "0.600" and (butter["timeouts"], butter["errors"]) == (1, 1)
    low, high = ev.wilson_interval(3, 5)
    assert butter["ci95_low"] == "{:.3f}".format(low) and butter["ci95_high"] == "{:.3f}".format(high)
    assert butter["success_s_mean"] == "11.00" and butter["success_s_median"] == "11.00"
    assert (butter["success_s_trimmed_mean"], butter["success_s_max"], butter["success_s_min"]) == (
        "11.00", "12.00", "10.00")
    assert butter["trimmed_rule"] == ev.TRIMMED_RULE and ketchup["trimmed_rule"] == ev.PLAIN_RULE
    assert ketchup["success_s_trimmed_mean"] == "9.00" and (butter["disturbed"], ketchup["disturbed"]) == (0, 0)
    text = ev.format_summary(summary)
    assert "human_butter" in text and "60%" in text and "9.00*" in text and ev.PLAIN_RULE in text
    out = tmp_path / ev.SUMMARY_CSV
    ev.write_summary(out, summary)
    assert [r["policy"] for r in ev.read_rows(out)] == ["agent_ketchup", "human_butter"]


def test_trimmed_mean_and_disturbed_count(tmp_path):
    assert ev.trimmed_mean([]) == (None, "")
    assert ev.trimmed_mean([8.0, 12.0]) == (10.0, ev.PLAIN_RULE)
    assert ev.trimmed_mean([30.0, 7.0, 9.0, 11.0]) == (10.0, ev.TRIMMED_RULE)  # 7 and 30 left out
    assert ev.trimmed_mean([7.0, 7.0, 9.0]) == (7.0, ev.TRIMMED_RULE)  # only one of the two 7 s goes
    entries = make_entries(tmp_path)
    rows = [dict(row("human_butter", i, "success" if i < 4 else "timeout"), disturbed=str(int(i % 2 == 0)))
            for i in range(6)]
    butter = ev.summarize(rows, entries)[0]
    assert (butter["successes"], butter["disturbed"], butter["attempts"]) == (4, 3, 6)
    assert butter["success_s_min"] == butter["success_s_max"] == "10.00"


def test_pick_one_attempt_per_policy():
    rows = [row("human_butter", i, "success", robot_s=t) for i, t in enumerate(("12.0", "8.0", "10.5", "9.5"))]
    rows += [row("human_butter", 4, "timeout", robot_s="30.0"), row("agent_butter", 3, "timeout", robot_s="30.0"),
             row("agent_butter", 1, "error", robot_s="2.0")]
    picked = ev.pick_attempts(rows)
    # median of 8, 9.5, 10.5, 12 is 10: layouts 2 (10.5 s) and 3 (9.5 s) are as near; the lower layout wins
    assert picked["human_butter"] == (2, "success")
    assert picked["agent_butter"] == (1, "error")  # no success: the failure on the lowest layout


def test_per_policy_folders_and_picked_copy(tmp_path):
    entry = pc.PolicyEntry("human_butter", "human", "butter", tmp_path / "policy.pt")
    sub = tmp_path / "human_butter"
    for layout, result, t in ((0, "success", "9.00"), (1, "timeout", "30.00"), (2, "success", "11.00")):
        ev.append_row(sub / ev.ATTEMPTS_CSV, row("human_butter", layout, result, robot_s=t))
        steps = int(float(t) * 20)
        rec = pc.AttemptRecord(entry=entry, layout=layout, placement_seed=2030060000 + layout, try_no=1,
                               model_xml="<mujoco/>", started="2026-12-01 15:00:00",
                               states=[np.zeros(3)] * (steps + 1), holds=[0] * (steps + 1), result=result)
        ev.save_attempt_states(sub / ev.STATE_DIR / ev.attempt_file_name("human_butter", layout, result, ".npz"),
                               rec, 20.0, 30.0, [{"object": "milk_1", "moved_m": 0.05, "tilt_deg": 3.0}])
    assert ev.attempt_csvs(tmp_path) == [sub / ev.ATTEMPTS_CSV]
    assert len(ev.read_tree_rows(tmp_path)) == 3
    assert [p.name for p in ev.saved_state_files(tmp_path)] == [
        "human_butter_layout000_success.npz", "human_butter_layout001_timeout.npz", "human_butter_layout002_success.npz"]
    assert ev.copy_picked_states(tmp_path) == ["human_butter_layout000_success.npz"]  # 9 and 11: tie, lower layout
    assert (tmp_path / ev.PICKED_DIR / "human_butter_layout000_success.npz").is_file()
    assert len(ev.saved_state_files(tmp_path)) == 3  # the copy has the same name: listed once
    meta = ev.load_attempt_states(tmp_path / ev.PICKED_DIR / "human_butter_layout000_success.npz")["meta"]
    assert meta["disturbed_objects"][0]["object"] == "milk_1"
    (sub / ev.STATE_DIR / "human_butter_layout000_success.npz").unlink()
    (tmp_path / ev.PICKED_DIR / "human_butter_layout000_success.npz").unlink()
    with pytest.raises(FileNotFoundError):
        ev.copy_picked_states(tmp_path)


def test_run_info_guards_mixed_settings(tmp_path):
    path = tmp_path / ev.RUN_INFO
    wanted = ev.settings(30.0)
    assert wanted["layout_seed"] == 2030 and wanted["hold_steps"] == pc.HOLD_STEPS == 10
    assert ev.settings_conflict(path, wanted) is None
    ev.write_run_info(path, wanted, 3, ["human_butter"], "failures")
    ev.write_run_info(path, wanted, 50, ["agent_butter"], "failures")
    info = json.loads(path.read_text(encoding="utf-8"))
    assert info["layouts"] == 50 and info["policies"] == ["agent_butter", "human_butter"]
    assert ev.settings_conflict(path, wanted) is None
    assert "max_robot_s" in ev.settings_conflict(path, ev.settings(20.0))


def test_which_attempts_get_files():
    assert ev.wanted_for("failures", "timeout") and ev.wanted_for("failures", "error")
    assert not ev.wanted_for("failures", "success") and not ev.wanted_for("none", "timeout")
    assert ev.wanted_for("all", "success")
    assert ev.attempt_file_name("human_butter", 7, "timeout", ".npz") == "human_butter_layout007_timeout.npz"


def test_saved_states_round_trip_and_video_column(tmp_path):
    entry = pc.PolicyEntry("human_butter", "human", "butter", tmp_path / "policy.pt")
    states = [np.full(5, float(i)) for i in range(41)]
    rec = pc.AttemptRecord(entry=entry, layout=7, placement_seed=2030060007, try_no=1, model_xml="<mujoco>中</mujoco>",
                           started="2026-12-01 15:00:00", states=states, holds=[0] * 40 + [1], result="timeout")
    path = tmp_path / ev.STATE_DIR / ev.attempt_file_name("human_butter", 7, "timeout", ".npz")
    ev.save_attempt_states(path, rec, 20.0, 30.0)
    assert path.is_file() and not list(path.parent.glob("*.part"))
    saved = ev.load_attempt_states(path)
    assert saved["model_xml"] == rec.model_xml
    np.testing.assert_array_equal(saved["states"], np.asarray(states))
    assert saved["holds"].tolist() == rec.holds
    meta = saved["meta"]
    assert (meta["policy"], meta["layout"], meta["result"], meta["steps"]) == ("human_butter", 7, "timeout", 40)
    assert (meta["control_hz"], meta["max_robot_s"], meta["hold_steps"]) == (20.0, 30.0, pc.HOLD_STEPS)

    csv_path = tmp_path / ev.ATTEMPTS_CSV
    ev.append_row(csv_path, row("human_butter", 7, "timeout", robot_s="30.00"))
    ev.append_row(csv_path, row("human_butter", 8, "success"))
    name = ev.attempt_file_name("human_butter", 7, "timeout", ".mp4")
    assert ev.fill_video_column(csv_path, {("human_butter", 7, "timeout"): name}) == 1
    rows = ev.read_rows(csv_path)
    assert [r["video"] for r in rows] == [name, ""] and rows[0]["robot_s"] == "30.00"
    assert csv_path.read_bytes().count(b"\xef\xbb\xbf") == 1
    assert ev.fill_video_column(csv_path, {("human_butter", 7, "timeout"): "other.mp4"}) == 0  # filled cells stay


def test_default_folder_and_eval_seed():
    assert ev.EVAL_SEED == 2030 == pc.PREVIEW_SEED
    assert ev.default_out(50).name == "seed2030_50layouts"
    assert ev.default_out(50).parent == pc.ROOT / "outputs" / "agent_vs_human" / "policy_eval"
    assert ev.eta_text(3725) == "1:02:05"
