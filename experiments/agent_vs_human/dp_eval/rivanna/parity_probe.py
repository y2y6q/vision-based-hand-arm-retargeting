"""Does this computer render and simulate like the laptop that made the training data? (check before the
Rivanna evaluation)

    (laptop)   .venv-dp\\Scripts\\python.exe experiments\\agent_vs_human\\dp_eval\\rivanna\\parity_probe.py make
    (Rivanna)  python experiments/agent_vs_human/dp_eval/rivanna/parity_probe.py check \\
                   --datasets /scratch/$USER/avh_dp/datasets

1. Pictures: the policy's two 128 px images of 3 states per task (human training set, demo_0: first, middle,
   last), rendered here as build_dataset.py renders them, against the training images stored in that set
   (rendered on the laptop).
2. Physics: each task's evaluation layout 0 (seeded placement + settling, as eval_policies.py), then the first
   60 recorded actions of that demo; every state here against the laptop's (``make`` saves them).
Only reads the datasets and the simulator; ``make`` writes the reference file next to this script.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import preview_core as pc  # noqa: E402  (puts src/, the experiment and dp_training on sys.path)

TASKS = ("ketchup", "tomato_sauce", "butter", "bowl")
SOURCE = "human"
LAYOUT = 0
ACTION_STEPS = 60
REF = HERE / "parity_ref.npz"
DEFAULT_DATASETS = pc.ROOT / "data" / "agent_vs_human" / "datasets"
BIG_DIFF = 8  # a pixel value that moved by more than this (of 255) counts as visibly different


def dataset_file(root: Path, task: str) -> Path:
    suite, task_id = pc.task_location(task)
    found = sorted((Path(root) / SOURCE / suite).glob("task{:02d}_*.hdf5".format(task_id)))
    if not found:
        raise FileNotFoundError("no {} training set of {} task {} in {}".format(SOURCE, suite, task_id, root))
    return found[0]


def read_demo(path: Path) -> Dict[str, Any]:
    import h5py

    with h5py.File(str(path), "r") as f:
        demo = f["data/demo_0"]
        xml = demo.attrs["model_file"]
        states = np.array(demo["states"], np.float64)
        n = len(states)
        frames = [0, n // 2, n - 1]
        return {"xml": xml.decode() if isinstance(xml, bytes) else str(xml), "states": states, "frames": frames,
                "images": {key: np.array(demo["obs"][key][frames]) for key in ("agentview_rgb", "eye_in_hand_rgb")},
                "actions": np.array(demo["actions"][:ACTION_STEPS], np.float64)}


def picture_check(demo: Dict[str, Any]) -> Dict[str, float]:
    """Render the demo's frames here and compare with its stored training images."""
    from build_dataset import CAMERAS, IMAGE_SIZE
    from model_paths import localize_model_xml
    from wrist_teleop.libero_dataset_build import SceneRenderer

    scene = SceneRenderer(localize_model_xml(demo["xml"]), IMAGE_SIZE)  # the laptop's asset paths -> here
    diffs: List[np.ndarray] = []
    try:
        for k, index in enumerate(demo["frames"]):
            scene.set_state(demo["states"][index])
            for camera, key in CAMERAS:
                got = scene.render(camera)[::-1]  # LIBERO "opengl" rows, as build_dataset.py stores them
                diffs.append(np.abs(got.astype(np.int16) - demo["images"][key][k].astype(np.int16)))
    finally:
        scene.close()
    d = np.stack(diffs)
    return {"mean": float(d.mean()), "max": float(d.max()), "share_big": float((d > BIG_DIFF).mean()),
            "share_changed": float((d > 0).mean())}


def physics_run(sim: Any, task: str, actions: np.ndarray) -> np.ndarray:
    """Layout 0 of the evaluation, then the recorded actions; the state before and after every step."""
    suite, task_id = pc.task_location(task)
    sim.open_task(suite, task_id)
    sim.load_layout(LAYOUT)
    states = [sim.state()]
    for action in actions:
        sim.step(np.clip(action, sim.low, sim.high))
        states.append(sim.state())
    return np.stack(states)


def environment() -> Dict[str, str]:
    import mujoco
    import robosuite

    return {"python": platform.python_version(), "system": platform.platform(), "mujoco": mujoco.__version__,
            "robosuite": robosuite.__version__, "numpy": np.__version__, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "")}


def run(datasets: Path) -> Dict[str, Any]:
    from preview_sim import PreviewSim

    out: Dict[str, Any] = {"env": environment(), "pictures": {}, "physics": {}}
    sim = PreviewSim()
    try:
        for task in TASKS:
            demo = read_demo(dataset_file(datasets, task))
            out["pictures"][task] = picture_check(demo)
            out["physics"][task] = physics_run(sim, task, demo["actions"])
            print("{}: pictures {} | physics {} states".format(task, out["pictures"][task],
                                                              len(out["physics"][task])), flush=True)
    finally:
        sim.close()
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("make", "check"))
    parser.add_argument("--datasets", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--ref", type=Path, default=REF)
    args = parser.parse_args(argv)

    from wrist_teleop.libero_spatial_teleop import configure_local_libero_paths

    configure_local_libero_paths()  # before anything imports libero
    result = run(args.datasets)
    print("environment:", json.dumps(result["env"]))
    if args.mode == "make":
        np.savez_compressed(str(args.ref), env=np.array(json.dumps(result["env"])),
                            pictures=np.array(json.dumps(result["pictures"])),
                            **{"physics_" + task: states for task, states in result["physics"].items()})
        print("reference written:", args.ref)
        return 0

    with np.load(str(args.ref), allow_pickle=False) as ref:
        ref_env = json.loads(str(ref["env"]))
        ref_physics = {task: np.array(ref["physics_" + task]) for task in TASKS}
    print("laptop environment:", json.dumps(ref_env))
    print("\n1. pictures here vs the training images (0-255 per pixel value; {} = changed by more than {}):".format(
        "share_big", BIG_DIFF))
    for task in TASKS:
        print("   {:<13} {}".format(task, json.dumps({k: round(v, 5) for k, v in result["pictures"][task].items()})))
    print("\n2. physics here vs the laptop (layout {}, settled, then {} recorded actions):".format(LAYOUT, ACTION_STEPS))
    for task in TASKS:
        here, there = result["physics"][task], ref_physics[task]
        if here.shape != there.shape:
            print("   {:<13} state shapes differ: {} vs {}".format(task, here.shape, there.shape))
            continue
        diff = np.abs(here - there)
        print("   {:<13} after settling max {:.3g} | after {} actions max {:.3g} | worst step {:.3g}".format(
            task, diff[0].max(), ACTION_STEPS, diff[-1].max(), diff.max()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
