"""Agent data collection (direction 1A): Claude takes the human operator's place on the same controls.

Same robot, hand (Shadow, forward mount: palm parallel to the table), tasks,
random layouts (base seed 2026), success rule, demo format, window and
planner as the human collection; only the operator differs. Per attempt:

  1. a new random layout loads and the objects settle;
  2. Claude gets the task's language instruction, three views (the human
     window's main view, plus a top view and a side view around the hand drawn
     to scale with a 1 cm grid) and the scene in numbers (object boxes, the
     hand, its 18 finger motors, where the fingertips are against the object
     under the hand, the goal status; no contact information) and replies
     with commands: six SpaceMouse numbers
     held for a duration (they go through the human's mapping program),
     number keys 1-9 (the same approach planner), finger motor values, done;
  3. the commands run, recorded at 20 Hz; the simulation waits while Claude
     thinks (not recorded, not in the video, not in the robot time);
  4. Claude gets a report, new views and numbers and replies again, until
     the task's own success check holds for 10 steps (success: the demo is
     saved), it runs out of replies (30) or robot time (20 s), or you press
     R (skip) or Q (quit).

Claude runs through the Claude Code CLI on your own login (log in once, see
--check-login), with no tools, no files and our own system prompt.

Data (every success, same format as the human demos) in
data/agent_vs_human/agent/<suite>/: attempts.csv, attempts.jsonl,
taskNN_<name>/demo_NNN.hdf5, videos/. Run log with every conversation in
outputs/libero_agent/. ``--llm scripted`` replaces Claude with a fixed rule
(for tests; its data goes to outputs/libero_agent/scripted/).

Keys in the simulator window: R skip this layout (a failure once the arm
moved) | Q quit. Run only with .venv-libero.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Tuple

AGENT_DIR = Path(__file__).resolve().parent
ROOT = AGENT_DIR.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AGENT_DIR))

from llm_agent.claude_cli import (  # noqa: E402
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    EFFORTS,
    ClaudeSession,
    cli_version,
    find_claude_cli,
    login_status,
)
from llm_agent.commands import MAX_COMMANDS  # noqa: E402
from llm_agent.episode import MAX_SIM_S, MAX_TURNS, AgentAttemptTable, AgentSettings, run_agent_collect  # noqa: E402
from llm_agent.prompt import PROMPT_VERSION, prompt_sha1, system_prompt  # noqa: E402
from llm_agent.scripted import ScriptedAgent  # noqa: E402
from llm_agent.views import DEFAULT_IMAGE_PX  # noqa: E402
from wrist_teleop.config import WristConfig  # noqa: E402
from wrist_teleop.libero_collection import ATTEMPTS_CSV, describe_predicate, parse_task_list  # noqa: E402
from wrist_teleop.libero_motion_planning import (  # noqa: E402
    PLANNER_BACKENDS,
    PLANNER_MAX_SPEED_M_S,
    PREGRASP_CLEARANCE_M,
)
from wrist_teleop.libero_planner_teleop import PLANNER_SUITES  # noqa: E402
from wrist_teleop.libero_spatial_teleop import (  # noqa: E402
    OBJECT_MASS_RANGE_G,
    OBJECT_MASS_SCALE_RANGE,
    parse_object_mass_overrides,
)
from wrist_teleop.libero_views import parse_view_size  # noqa: E402

DATA_ROOT = ROOT / "data" / "agent_vs_human" / "agent"
SCRIPTED_ROOT = ROOT / "outputs" / "libero_agent" / "scripted"
LOG_ROOT = ROOT / "outputs" / "libero_agent"
DEFAULT_TASKS = {"libero_object": "4,5,6", "libero_spatial": "2"}  # the comparison's tasks (as the human entry)
DEFAULT_DEMOS = 50
BASE_SEED = 2026  # the experiment's base seed (human and agent)
IMAGE_PX_RANGE = (128, 1024)
LOGIN_COMMAND = '& "{}" auth login --claudeai'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=PLANNER_SUITES, default="libero_object")
    parser.add_argument("--tasks", default=None,
                        help="e.g. 5, 4-6, 4,5,6 or all (default: libero_object 4,5,6 / libero_spatial 2)")
    parser.add_argument("--demos-per-task", type=int, default=DEFAULT_DEMOS,
                        help="successes to collect per task; running again continues (default %(default)s)")
    parser.add_argument("--attempts", type=int, default=None, help="stop after this many attempts (this run)")
    parser.add_argument("--seed", type=int, default=BASE_SEED, help="base seed of the random layouts")
    parser.add_argument("--llm", choices=("claude", "scripted"), default="claude",
                        help="claude (default) or a fixed scripted rule (tests)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="CLI model name (default %(default)s)")
    parser.add_argument("--effort", choices=EFFORTS, default=DEFAULT_EFFORT, help="thinking effort")
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS, help="replies per attempt (default %(default)s)")
    parser.add_argument("--max-sim-s", type=float, default=MAX_SIM_S,
                        help="robot time per attempt, s; the clock stops while Claude thinks (default %(default)s)")
    parser.add_argument("--image-px", type=int, default=DEFAULT_IMAGE_PX,
                        help="longer side of each view image sent to Claude, px ({}-{}, default %(default)s)".format(
                            *IMAGE_PX_RANGE))
    parser.add_argument("--claude-cli", default=None, help="path to claude(.exe); default: found automatically")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="default data/agent_vs_human/agent (scripted: outputs/libero_agent/scripted)")
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT)
    parser.add_argument("--headless", action="store_true", help="no window on screen (images and videos still made)")
    parser.add_argument("--fast", action="store_true", help="do not wait for real time between steps")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--view-size", type=parse_view_size, default=None, metavar="WxH")
    parser.add_argument("--object-mass-scale", type=float, default=1.0,
                        help="multiply every object's mass ({:g}-{:g})".format(*OBJECT_MASS_SCALE_RANGE))
    parser.add_argument("--object-mass", nargs="+", action="extend", default=[], metavar="NAME=GRAMS",
                        help="set objects' masses ({:g}-{:g} g)".format(*OBJECT_MASS_RANGE_G))
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "spacemouse_wrist.json")
    planner = parser.add_argument_group("approach planner (number keys; as the human collection entry)")
    planner.add_argument("--planner", choices=PLANNER_BACKENDS, default="ompl",
                         help="ompl: checked straight routes, then OMPL RRT-Connect; straight: lift / traverse / "
                              "descend, no collision check")
    planner.add_argument("--planner-python", default=None,
                         help="python.exe of the ompl_planner Conda env (default: found next to panda_retarget)")
    parser.add_argument("--check-login", action="store_true", help="show the Claude CLI and its login, then exit")
    parser.add_argument("--list-tasks", action="store_true", help="the suite's tasks, goals and agent successes")
    return parser


def check_cli(explicit: Optional[str]) -> Tuple[Optional[Path], dict]:
    cli = find_claude_cli(explicit)
    if cli is None:
        print("Claude CLI not found. Install Claude Code or pass --claude-cli PATH (or set CLAUDE_CLI).")
        return None, {}
    status = login_status(cli)
    print("Claude CLI: {} ({})".format(cli, cli_version(cli)))
    if status.get("loggedIn"):
        print("logged in ({}{})".format(status.get("authMethod", "?"), ", " + str(status["subscriptionType"])
                                       if status.get("subscriptionType") else ""))
    else:
        print("NOT logged in. Run this once in PowerShell (a browser window opens; sign in with your Claude account):")
        print("  " + LOGIN_COMMAND.format(cli))
    return cli, status


def list_tasks(suite: str, data_root: Path, demos: int) -> None:
    from wrist_teleop.libero_collect_teleop import suite_task_table

    table = AgentAttemptTable(data_root / suite / ATTEMPTS_CSV)
    for row in suite_task_table(suite):
        goal = "; ".join(describe_predicate(state) for state in row["goal"])
        print("{:2d}  {}/{}  {}  [{}]".format(row["task_id"], table.success_count(row["task_id"]), demos,
                                             row["language"], goal))


def main() -> int:
    args = build_parser().parse_args()
    if args.demos_per_task < 1 or args.max_turns < 1 or (args.attempts is not None and args.attempts < 1):
        print("--demos-per-task, --max-turns and --attempts must be at least 1", file=sys.stderr)
        return 2
    if not 5.0 <= args.max_sim_s <= 600.0:
        print("--max-sim-s must be within 5-600", file=sys.stderr)
        return 2
    if not IMAGE_PX_RANGE[0] <= args.image_px <= IMAGE_PX_RANGE[1]:
        print("--image-px must be within {}-{}".format(*IMAGE_PX_RANGE), file=sys.stderr)
        return 2
    data_root = args.data_root or (SCRIPTED_ROOT if args.llm == "scripted" else DATA_ROOT)
    if args.check_login:
        cli, status = check_cli(args.claude_cli)
        return 0 if cli is not None and status.get("loggedIn") else 3
    if args.list_tasks:
        list_tasks(args.suite, data_root, args.demos_per_task)
        return 0
    from wrist_teleop.libero_collect_teleop import suite_task_table

    try:
        tasks = parse_task_list(args.tasks or DEFAULT_TASKS[args.suite], len(suite_task_table(args.suite)))
        masses = parse_object_mass_overrides(args.object_mass) if args.object_mass else None
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    config = WristConfig.load(args.config)
    if args.llm == "claude":
        cli, status = check_cli(args.claude_cli)
        if cli is None or not status.get("loggedIn"):
            return 3
        version = cli_version(cli)
        model, effort = args.model, args.effort
        prompt = system_prompt(args.max_sim_s)

        def make_agent():
            return ClaudeSession(cli, model=model, system_prompt=prompt, effort=effort)

        agent_info = {"backend": "claude-cli", "cli_version": version, "model_requested": model, "effort": effort,
                      "subscription": status.get("subscriptionType"), "operator": "agent:" + model,
                      "tools": "none", "max_commands_per_reply": MAX_COMMANDS, "images": "png"}
    else:
        inversion = tuple(config.axis_inversion)

        def make_agent():
            return ScriptedAgent(inversion)

        agent_info = {"backend": "scripted", "model": "scripted", "operator": "scripted",
                      "max_commands_per_reply": MAX_COMMANDS, "images": "none (reads the snapshot)"}
    agent_info.update(prompt_version=PROMPT_VERSION, prompt_sha1=prompt_sha1(args.max_sim_s))
    settings = AgentSettings(
        suite=args.suite, tasks=tasks, demos_per_task=args.demos_per_task, seed=args.seed, data_root=data_root,
        log_root=args.log_root, max_turns=args.max_turns, max_sim_s=args.max_sim_s, max_attempts=args.attempts,
        headless=args.headless, realtime=not args.fast, video=not args.no_video, view_size=args.view_size,
        image_px=args.image_px, planner_backend=args.planner, planner_speed_m_s=PLANNER_MAX_SPEED_M_S,
        clearance_m=PREGRASP_CLEARANCE_M, planner_python=args.planner_python,
        object_mass_scale=args.object_mass_scale, object_masses_kg=masses,
    )
    result = run_agent_collect(config, settings, make_agent, agent_info)
    return int(result.exit_code)


if __name__ == "__main__":
    sys.exit(main())
