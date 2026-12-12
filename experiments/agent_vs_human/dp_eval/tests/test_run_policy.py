"""Tests of run_policy.py's small helpers (needs .venv-dp: the module imports the policy code).

    .venv-dp/Scripts/python.exe -m pytest experiments/agent_vs_human/dp_eval/tests/test_run_policy.py -q -p no:faulthandler

(-p no:faulthandler: a borrowed .venv-libero package, charset_normalizer, fails to load its compiled part under
.venv-dp and falls back to plain Python; pytest's crash printer would show that harmless failure as a long dump.)
"""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

pytest.importorskip("diffusers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import preview_core as pc  # noqa: E402
import run_policy as rw  # noqa: E402


def _entries():
    return [pc.PolicyEntry(name, *pc.parse_run_name(name), Path("."))
            for name in ("agent_tomato_sauce", "agent_butter", "agent_1b_tomato_sauce")]


def test_pick_policy_by_number_and_name():
    entries = _entries()
    assert rw.pick_policy(entries, "1").name == "agent_tomato_sauce"
    assert rw.pick_policy(entries, " 3 ").name == "agent_1b_tomato_sauce"
    assert rw.pick_policy(entries, "agent_butter").name == "agent_butter"
    for bad in ("0", "4", "agent_cake"):
        with pytest.raises(ValueError):
            rw.pick_policy(entries, bad)


def test_labels_are_ascii():
    for entry in _entries():
        label = rw.ascii_label(entry)
        assert label.isascii() and "_" not in label
    assert rw.ascii_label(_entries()[0]) == "1A tomato sauce"


@pytest.mark.parametrize("screen, window", [((2544, 1334), (1920, 1006)), ((1600, 900), (1600, 900)),
                                            ((3840, 2160), (1920, 1080))])
def test_default_window_fits_the_cap(monkeypatch, screen, window):
    import wrist_teleop.libero_views as views

    monkeypatch.setattr(views, "default_view_size", lambda: screen)
    assert rw.default_window_size() == window
