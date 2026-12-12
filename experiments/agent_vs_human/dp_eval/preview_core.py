"""Torch-free parts of the local policy preview (tested in .venv-libero, used in .venv-dp).

Rollout rule (preview spec of 2026-11-28, the official Diffusion Policy eval loop):
- the policy sees the last 2 observations; at the start of an attempt the first one is
  repeated, as the training samples were padded;
- it predicts 16 actions and the first 8 run, then it predicts again (DDIM, 10 steps, from
  the exported config); the simulation waits while it thinks (not in the robot time);
- each 29-D policy action (position, rotation 6D, hand 20) -> desired pose + hand targets
  (``core.policy_to_abs_actions``) -> the controller's delta from the end-effector site pose
  read from the simulator at that step (``build_dataset.delta_from_abs``) -> clipped to the
  environment's action limits;
- success = ``env._check_success()`` true for 10 steps in a row; limit 30 s of robot time.

Layouts: LIBERO's seeded random placement with base seed 2030 (collection 2026, practice 2027;
the formal evaluation will get its own).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
ROOT = EXP_DIR.parents[1]
for _path in (ROOT / "src", EXP_DIR, EXP_DIR / "dp_training"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from avh_dp.core import SOURCES, TASK_FILES, policy_to_abs_actions  # noqa: E402
from build_dataset import IMAGE_SIZE as IMAGE_PX  # noqa: E402  (128: the training images)
from build_dataset import delta_from_abs  # noqa: E402

PREVIEW_SEED = 2030  # layouts of this preview only
MAX_ROBOT_S = 30.0
HOLD_STEPS = 10
SLOW_FACTOR = 0.25
POLICY_ROOT = ROOT / "data" / "agent_vs_human" / "policies"
OUT_DIR = ROOT / "outputs" / "agent_vs_human" / "policy_preview"
CSV_NAME = "preview_attempts.csv"
VIDEO_DIR = "videos"
CSV_FIELDS = ("time", "policy", "source", "task", "suite", "task_id", "layout", "placement_seed", "try", "result",
              "robot_s", "steps", "policy_calls", "mean_infer_ms", "clipped_steps", "device", "video")
RESULTS = ("success", "timeout", "aborted")
SOURCE_LABELS = {"agent": "1A", "agent_1b": "1B", "agent_2": "2", "human": "human"}
SOURCE_NOTES = {"agent": "18 finger motors", "agent_1b": "7 finger knobs", "agent_2": "full control",
                "human": "human demos"}


def task_location(task_key: str) -> Tuple[str, int]:
    """``tomato_sauce`` -> (``libero_object``, 5), from the training task files."""
    suite, name = TASK_FILES[task_key].split("/")
    return suite, int(name[4:6])


@dataclass(frozen=True)
class PolicyEntry:
    name: str  # folder name = training run name, e.g. agent_1b_butter
    source: str
    task_key: str
    path: Path

    @property
    def suite(self) -> str:
        return task_location(self.task_key)[0]

    @property
    def task_id(self) -> int:
        return task_location(self.task_key)[1]

    @property
    def label(self) -> str:
        return "{} · {}".format(SOURCE_LABELS.get(self.source, self.source), self.task_key.replace("_", " "))


def parse_run_name(name: str) -> Optional[Tuple[str, str]]:
    """``agent_1b_tomato_sauce`` -> (``agent_1b``, ``tomato_sauce``); None if it is not a training run name."""
    for source in sorted(SOURCES, key=len, reverse=True):
        prefix = source + "_"
        if name.startswith(prefix) and name[len(prefix):] in TASK_FILES:
            return source, name[len(prefix):]
    return None


def find_policies(root: Path = POLICY_ROOT) -> List[PolicyEntry]:
    """Every exported policy under ``root``, ordered by task (training order), then source (1A, 1B, 2)."""
    entries = []
    for folder in sorted(Path(root).iterdir()) if Path(root).is_dir() else []:
        parsed = parse_run_name(folder.name)
        if parsed is not None and (folder / "policy.pt").is_file():
            entries.append(PolicyEntry(folder.name, parsed[0], parsed[1], folder / "policy.pt"))
    tasks, sources = list(TASK_FILES), list(SOURCES)
    return sorted(entries, key=lambda e: (tasks.index(e.task_key), sources.index(e.source)))


# ---------------------------------------------------------------- observations
def obs_frame(agent_upright: np.ndarray, wrist_upright: np.ndarray, robot: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """One observation as in training: images in LIBERO's rows (upside down), CHW float 0..1; low-dim float32."""

    def chw(image: np.ndarray) -> np.ndarray:
        if np.shape(image) != (IMAGE_PX, IMAGE_PX, 3):
            raise ValueError("policy images must be {0}x{0}x3, got {1}".format(IMAGE_PX, np.shape(image)))
        flipped = np.ascontiguousarray(np.asarray(image, dtype=np.uint8)[::-1])  # the datasets' "opengl" rows
        return np.moveaxis(flipped, -1, 0).astype(np.float32) / 255.0

    return {
        "agentview_rgb": chw(agent_upright),
        "eye_in_hand_rgb": chw(wrist_upright),
        "joint_states": np.asarray(robot["joint_states"], dtype=np.float32),
        "gripper_states": np.asarray(robot["gripper_states"], dtype=np.float32),
        "ee_pos": np.asarray(robot["ee_pos"], dtype=np.float32),
    }


class ObsHistory:
    """The last ``n`` observations; the first one fills every slot (training padded the same way)."""

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError("n must be at least 1")
        self.n = int(n)
        self.frames: List[Dict[str, np.ndarray]] = []

    def clear(self) -> None:
        self.frames = []

    def push(self, frame: Dict[str, np.ndarray]) -> None:
        self.frames = [frame] * self.n if not self.frames else (self.frames + [frame])[-self.n:]

    def stacked(self) -> Dict[str, np.ndarray]:
        if not self.frames:
            raise RuntimeError("no observation yet")
        return {key: np.stack([f[key] for f in self.frames]) for key in self.frames[0]}


# ---------------------------------------------------------------- actions
def env_action(policy_action: Sequence[float], site_pos: Sequence[float], site_rot: np.ndarray,
               low: np.ndarray, high: np.ndarray) -> Tuple[np.ndarray, bool]:
    """One 29-D policy action -> the 26-D environment action at this step; True if clipping changed it."""
    abs_action = policy_to_abs_actions(np.asarray(policy_action, dtype=np.float64))
    delta = delta_from_abs(abs_action, site_pos, site_rot)
    clipped = np.clip(delta, low, high)
    if not np.all(np.isfinite(clipped)):
        raise ValueError("non-finite action from the policy")
    return clipped, bool(np.any(np.abs(clipped - delta) > 1e-9))


# ---------------------------------------------------------------- attempts
@dataclass
class AttemptRecord:
    """One attempt, enough to replay it exactly (simulator states) and to write its CSV row."""

    entry: PolicyEntry
    layout: int
    placement_seed: int
    try_no: int
    model_xml: str
    started: str
    states: List[np.ndarray] = field(default_factory=list)  # state before step 0, then after every step
    holds: List[int] = field(default_factory=list)  # success-hold count, per state
    infer_ms: List[float] = field(default_factory=list)
    clipped_steps: int = 0
    result: str = ""
    video: str = ""

    @property
    def steps(self) -> int:
        return max(0, len(self.states) - 1)


def robot_seconds(steps: int, control_hz: float = 20.0) -> float:
    return steps / float(control_hz)


def attempt_video_name(stamp: str, record: AttemptRecord) -> str:
    return "{}_{}_layout{:03d}_try{}_{}.mp4".format(stamp, record.entry.name, record.layout, record.try_no,
                                                    record.result or "running")


class PreviewTable:
    """``preview_attempts.csv``: one row per attempt that ran at least one step (appended, Excel-readable)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, row: Dict[str, Any]) -> Dict[str, str]:
        clean = {key: "" if row.get(key) is None else str(row.get(key)) for key in CSV_FIELDS}
        new = not self.path.is_file()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(CSV_FIELDS))
            if new:
                writer.writeheader()
            writer.writerow(clean)
        return clean

    def next_try(self, policy: str, layout: int) -> int:
        """1 + the tries of this policy on this layout already in the table."""
        if not self.path.is_file():
            return 1
        with self.path.open("r", encoding="utf-8-sig", newline="") as stream:
            tries = [int(r["try"]) for r in csv.DictReader(stream)
                     if r.get("policy") == policy and r.get("layout") == str(layout) and r.get("try", "").isdigit()]
        return max(tries, default=0) + 1


def csv_row(record: AttemptRecord, *, time_text: str, device: str, control_hz: float = 20.0) -> Dict[str, Any]:
    return {
        "time": time_text, "policy": record.entry.name, "source": record.entry.source, "task": record.entry.task_key,
        "suite": record.entry.suite, "task_id": record.entry.task_id, "layout": record.layout,
        "placement_seed": record.placement_seed, "try": record.try_no, "result": record.result,
        "robot_s": "{:.2f}".format(robot_seconds(record.steps, control_hz)), "steps": record.steps,
        "policy_calls": len(record.infer_ms),
        "mean_infer_ms": "{:.0f}".format(float(np.mean(record.infer_ms))) if record.infer_ms else "",
        "clipped_steps": record.clipped_steps, "device": device, "video": record.video,
    }
