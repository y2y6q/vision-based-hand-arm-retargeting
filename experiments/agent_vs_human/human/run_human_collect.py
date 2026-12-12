"""Human demos for the agent-vs-human comparison: one task per command, practice or real collection.

Wraps the collection entry (``scripts/run_libero_collect.py`` ->
``run_libero_collect``: SpaceMouse + camera hand + number-key planner, R / Q /
0-9 / L as always) with this experiment's settings: forward hand mount (M is
off), 20 s of robot time per attempt (the agent's limit), success = the goal
held 0.5 s.

    --task ketchup | tomato_sauce | butter | bowl
    --mode practice | real

PRACTICE: practice layouts (seed 2027, never the real ones), the same window,
keys and time limit; nothing goes into ``data/``. Q ends it. One summary row
per practice goes to ``outputs/agent_vs_human/practice/practice.csv``
(attempts, successes, time), the attempts themselves to that folder's
``<session>/<suite>/attempts.csv``.

REAL: the real layouts (seed 2026, the agent's), into
``data/agent_vs_human/human/<suite>/``: every attempt an ``attempts.csv`` row
and a video (``videos/``, the window as shown, webcam inset included), every
success its raw demo (``taskNN_<task>/demo_NNN.hdf5``). It stops by itself at
50 successes; after Q the same command resumes on the next layout.

The time limit counts robot time from the arm's first move (control steps /
20 Hz), as for the agent; the agent's simulation waits while it thinks, the
human's does not, so the human's thinking time is inside the 20 s.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

HUMAN_DIR = Path(__file__).resolve().parent
ROOT = HUMAN_DIR.parents[2]


def _load_collect_cli():
    """The collection entry's own CLI module: importing it first applies its stderr fix before robosuite loads."""
    spec = importlib.util.spec_from_file_location("run_libero_collect_cli", ROOT / "scripts" / "run_libero_collect.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


COLLECT_CLI = _load_collect_cli()  # before the imports below (see reopen_stderr_after_sounddevice there)
sys.path.insert(0, str(ROOT / "src"))

import argparse  # noqa: E402
from contextlib import contextmanager  # noqa: E402
import csv  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from datetime import datetime  # noqa: E402
import time  # noqa: E402
from typing import Any, Callable, Iterator, Optional, Sequence  # noqa: E402

from wrist_teleop.libero_collection import AMBER, ATTEMPTS_CSV, GREEN, AttemptTable, ended_by_text  # noqa: E402

TASKS = {  # the comparison's four tasks: name -> (suite, task id)
    "ketchup": ("libero_object", 4),
    "tomato_sauce": ("libero_object", 5),
    "butter": ("libero_object", 6),
    "bowl": ("libero_spatial", 2),
}
MODES = ("practice", "real")
DEMOS_PER_TASK = 50
BASE_SEED = 2026  # the real layouts: the same seed as the agent side
PRACTICE_SEED = 2027  # practice layouts: never the real ones
PRACTICE_MAX_SUCCESSES = 100  # practice ends with Q (or, at the latest, here)
MAX_ROBOT_S = 20.0  # robot time per attempt from the arm's first move, the agent's limit; over it = failed
HAND_MOUNT = "forward"
DATA_ROOT = ROOT / "data" / "agent_vs_human" / "human"
PRACTICE_ROOT = ROOT / "outputs" / "agent_vs_human" / "practice"  # practice only, never data
PRACTICE_CSV = "practice.csv"
PRACTICE_FIELDS = ("session", "suite", "task_id", "task", "practice_attempts", "practice_successes",
                   "practice_time_s", "phase_wall_s", "ended_by", "operator", "started_at")
PRACTICE_BANNER = "PRACTICE - nothing is saved   Q: end the practice"
REAL_BANNER = "REAL COLLECTION - every attempt counted and recorded"


@dataclass
class HumanSettings:
    task: str = "ketchup"
    mode: str = "practice"
    demos_per_task: int = DEMOS_PER_TASK
    seed: int = BASE_SEED
    practice_seed: int = PRACTICE_SEED
    max_robot_s: float = MAX_ROBOT_S
    operator: str = ""
    data_root: Path = DATA_ROOT
    practice_root: Path = PRACTICE_ROOT
    log_root: Optional[Path] = None  # None: the entry's default (outputs/libero)
    entry_kwargs: dict[str, Any] = field(default_factory=dict)  # camera, planner, view size, ...

    @property
    def suite(self) -> str:
        return TASKS[self.task][0]

    @property
    def task_id(self) -> int:
        return TASKS[self.task][1]


# ------------------------------------------------------------------ the two modes
def banner_panel(original: Callable[..., list], mode: str) -> Callable[..., list]:
    """The entry's panel with this mode's top line (and, in practice, its success line reworded)."""

    def panel(**kwargs: Any) -> list:
        lines = [(str(text).replace("   M: hand mount", ""), colour)  # M is off here
                 for text, colour in original(**kwargs)]
        if mode == "practice":
            lines = [("practice successes {} - nothing is saved".format(kwargs.get("saved")), colour)
                     if str(text).startswith("successes ") else (text, colour) for text, colour in lines]
            return [(PRACTICE_BANNER, AMBER)] + lines
        return [(REAL_BANNER, GREEN)] + lines

    return panel


@contextmanager
def entry_mode(mode: str) -> Iterator[None]:
    """Run the entry with this mode's panel banner (restored afterwards)."""

    import wrist_teleop.libero_collect_teleop as entry

    panel = entry.collection_panel
    entry.collection_panel = banner_panel(panel, mode)
    try:
        yield
    finally:
        entry.collection_panel = panel


# ------------------------------------------------------------------ bookkeeping
def practice_summary(table_path: Path, task_id: int) -> dict[str, Any]:
    rows = [row for row in AttemptTable(table_path).rows if str(row.get("task_id")) == str(task_id)]
    times = []
    for row in rows:
        try:
            times.append(float(row.get("time_s") or ""))
        except ValueError:
            pass
    return {"practice_attempts": len(rows), "practice_successes": sum(1 for row in rows if row.get("result") == "success"),
            "practice_time_s": round(sum(times), 2)}


def read_practice_rows(path: Path) -> list[dict[str, str]]:
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def append_practice_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PRACTICE_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in PRACTICE_FIELDS})


def stop_text(reason: str) -> str:
    """Why a run ended, in words (the entry's "completed" is the end of --duration, not the attempt limit)."""
    return "--duration reached" if reason == "completed" else ended_by_text(reason)


@dataclass
class HumanResult:
    exit_code: int = 0
    reason: str = ""
    practice: Optional[dict[str, Any]] = None  # the practice summary row
    run: Any = None  # the entry's result


def run_human_collect(config: Any, settings: HumanSettings, *, runner: Optional[Callable[..., Any]] = None,
                      language: str = "", hook: Optional[Callable[..., Any]] = None) -> HumanResult:
    """One practice or one real-collection run of ``settings.task``; returns why it stopped.

    ``runner`` replaces ``run_libero_collect`` and ``hook`` is the entry's step hook (tests).
    """

    if runner is None:
        from wrist_teleop.libero_collect_teleop import run_libero_collect as runner  # noqa: N806
    suite, task = settings.suite, settings.task_id
    common = dict(settings.entry_kwargs, suite=suite, tasks=[task], hand_mount=HAND_MOUNT, operator=settings.operator,
                  max_robot_s=settings.max_robot_s, mount_switch=False, step_hook=hook)
    if settings.log_root is not None:
        common["log_root"] = settings.log_root
    if settings.mode == "practice":
        session = datetime.now().strftime("%Y%m%dT%H%M%S")
        practice_root = Path(settings.practice_root) / session
        print("PRACTICE {} (task {} of {}) on practice layouts - nothing is saved. Q ends the practice.".format(
            settings.task, task, suite))
        started, clock = datetime.now().strftime("%Y-%m-%d %H:%M:%S"), time.perf_counter()
        with entry_mode("practice"):
            run = runner(config, demos_per_task=PRACTICE_MAX_SUCCESSES, seed=settings.practice_seed,
                         output_root=practice_root, save_demos=False, record_every_attempt=False, **common)
        row = dict(practice_summary(practice_root / suite / ATTEMPTS_CSV, task), session=session, suite=suite,
                   task_id=task, task=language, operator=settings.operator, started_at=started,
                   phase_wall_s=round(time.perf_counter() - clock, 1), ended_by=stop_text(run.reason))
        append_practice_row(Path(settings.practice_root) / PRACTICE_CSV, row)
        return HumanResult(run.exit_code, "practice ended ({})".format(row["ended_by"]), practice=row, run=run)
    if settings.mode != "real":
        raise ValueError("mode must be practice or real")
    table = AttemptTable(Path(settings.data_root) / suite / ATTEMPTS_CSV)
    if table.success_count(task) >= settings.demos_per_task:
        return HumanResult(0, "already {} successes".format(table.success_count(task)))
    print("REAL COLLECTION {} (task {} of {}): {} of {} successes so far - every attempt counted and recorded, every "
          "success saved to {}".format(settings.task, task, suite, table.success_count(task), settings.demos_per_task,
                                       Path(settings.data_root) / suite))
    with entry_mode("real"):
        run = runner(config, demos_per_task=settings.demos_per_task, seed=settings.seed,
                     output_root=settings.data_root, save_demos=True, demo_root=settings.data_root,
                     record_every_attempt=True, **common)
    reason = "{} successes reached".format(settings.demos_per_task) if run.reason == "all tasks done" else (
        "stopped ({}); the same command resumes".format(stop_text(run.reason)))
    return HumanResult(run.exit_code, reason, run=run)


def list_progress(data_root: Path, practice_root: Path, demos_per_task: int = DEMOS_PER_TASK) -> list[str]:
    """One line per task: real successes, attempts, success rate; practice sessions and attempts."""
    practice = read_practice_rows(Path(practice_root) / PRACTICE_CSV)
    lines = []
    for name, (suite, task) in TASKS.items():
        table = AttemptTable(Path(data_root) / suite / ATTEMPTS_CSV)
        done = [row for row in practice if row.get("suite") == suite and str(row.get("task_id")) == str(task)]
        lines.append("{:<13} {} {}: {}/{} successes, {} attempts, success rate {} | practice: {} session(s), "
                     "{} attempts".format(name, suite, task, table.success_count(task), demos_per_task,
                                          sum(1 for row in table.rows if str(row.get("task_id")) == str(task)),
                                          table.stats(task).describe(), len(done),
                                          sum(int(row.get("practice_attempts") or 0) for row in done)))
    return lines


# ------------------------------------------------------------------ command line
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=tuple(TASKS), help="which of the four tasks")
    parser.add_argument("--mode", choices=MODES, help="practice (nothing saved) or real (the data)")
    parser.add_argument("--list", action="store_true", help="print the successes so far per task, then exit")
    parser.add_argument("--operator", default="", help="name written in every CSV row (optional)")
    parser.add_argument("--demos-per-task", type=int, default=DEMOS_PER_TASK)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "spacemouse_wrist.json")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--view-size", type=COLLECT_CLI.parse_view_size, default=None, metavar="WxH")
    parser.add_argument("--planner", choices=("ompl", "straight"), default="ompl")
    parser.add_argument("--planner-python", default=None)
    test = parser.add_argument_group("testing (no SpaceMouse / camera)")
    test.add_argument("--smoke", action="store_true", help="headless, synthetic SpaceMouse, no camera hand")
    test.add_argument("--smoke-keys", default="", metavar="T:KEY,...", help="keys pressed during the run, e.g. 5:q")
    test.add_argument("--duration", type=float, default=None, help="seconds per run (testing)")
    test.add_argument("--practice-root", type=Path, default=PRACTICE_ROOT, help="practice records (testing)")
    test.add_argument("--log-root", type=Path, default=None, help="run logs (default: outputs/libero)")
    args = parser.parse_args(argv)
    if not args.list and (args.task is None or args.mode is None):
        parser.error("--task and --mode are needed (or --list)")
    if args.demos_per_task < 1:
        parser.error("--demos-per-task must be at least 1")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.list:
        for line in list_progress(args.data_root, args.practice_root, args.demos_per_task):
            print(line)
        print("data: {}\npractice: {}".format(args.data_root, Path(args.practice_root) / PRACTICE_CSV))
        return 0
    from wrist_teleop.config import WristConfig
    from wrist_teleop.libero_collect_teleop import suite_task_table

    suite, task = TASKS[args.task]
    language = {row["task_id"]: row["language"] for row in suite_task_table(suite)}[task]
    entry_kwargs: dict[str, Any] = {"camera_index": args.camera_index, "view_size": args.view_size,
                                    "planner_backend": args.planner, "planner_python": args.planner_python}
    hook = None
    if args.smoke:
        entry_kwargs.update(headless=True, synthetic_input=True, hand_control="off",
                            duration_s=args.duration if args.duration is not None else 8.0)
        keys = COLLECT_CLI.parse_smoke_keys(args.smoke_keys) if args.smoke_keys else []
        hook = COLLECT_CLI.smoke_key_hook(keys) if keys else None
    elif args.duration is not None:
        entry_kwargs["duration_s"] = args.duration
    settings = HumanSettings(task=args.task, mode=args.mode, demos_per_task=args.demos_per_task, operator=args.operator,
                             data_root=Path(args.data_root), practice_root=Path(args.practice_root),
                             log_root=args.log_root, entry_kwargs=entry_kwargs)
    print("=== {} | {} | {}: {} ===".format(args.mode.upper(), args.task, suite, language))
    result = run_human_collect(WristConfig.load(args.config), settings, language=language, hook=hook)
    print("\n{} {}: {}".format(args.task, args.mode, result.reason))
    for line in list_progress(args.data_root, args.practice_root, args.demos_per_task):
        if line.startswith(args.task + " "):
            print(line)
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
