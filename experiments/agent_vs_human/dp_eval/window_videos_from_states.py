"""Videos of saved attempts as run_policy.py's window shows them, drawn from the saved states.

    .venv-dp\\Scripts\\python.exe experiments\\agent_vs_human\\dp_eval\\window_videos_from_states.py ^
        --out outputs\\agent_vs_human\\policy_eval\\seed2030_50layouts

For the slides: the same window code as run_policy.py (the collection window: main view, close-up, side
view, the policy's two 128 px images lower left, the English status line and panel) and the same video
writer (header with the task, the clock, SUCCESS / FAILED at the end), one picture per control step
(20 per second, as run_policy.py records). Nothing is simulated and no policy runs: every picture is a
saved state of the evaluation (``<out>/picked_states/*.npz``, e.g. Rivanna's), so the video is exactly
that attempt. Written to ``<out>/window_videos/<policy>_layoutNNN_<result>.mp4``; existing files are kept.

Two panel lines of the live window are left out, because they only exist while a policy runs live:
"policy calls N, last X ms" and "window X s behind the simulation".
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_policy as rp  # noqa: E402  (sets up paths and LIBERO like run_policy.py itself)
import preview_core as pc  # noqa: E402
from eval_policies import PICKED_DIR, load_attempt_states  # noqa: E402
from model_paths import localize_model_xml  # noqa: E402

OUT_SUBDIR = "window_videos"
FRAME_TIMEOUT_S = 10.0  # one window picture; far more than it takes


def policy_step(entry: pc.PolicyEntry) -> Any:
    """The training step stored in the exported policy (what run_policy.py's header shows)."""
    import torch

    return torch.load(str(entry.path), map_location="cpu").get("global_step")


def wait_for_frame(window: Any, before: int) -> None:
    deadline = time.perf_counter() + FRAME_TIMEOUT_S
    while window.display_stats()["frames"] <= before:
        if time.perf_counter() > deadline:
            raise RuntimeError("the window drew no picture in {:g} s".format(FRAME_TIMEOUT_S))
        time.sleep(0.002)


def draw_one(sim: Any, path: Path, entries: List[pc.PolicyEntry], folder: Path, view_size: Any) -> Optional[Path]:
    saved = load_attempt_states(path)
    meta = saved["meta"]
    by_name = {e.name: e for e in entries}
    entry = by_name[meta["policy"]]
    number = entries.index(entry) + 1
    layout, result = int(meta["layout"]), str(meta["result"])
    name = "{}_layout{:03d}_{}.mp4".format(entry.name, layout, result)
    if (folder / name).is_file():
        print("{} is there already".format(name), flush=True)
        return folder / name
    if abs(float(meta["control_hz"]) - sim.control_hz) > 1e-9:
        raise ValueError("{}: saved at {} Hz, this config runs {} Hz".format(path.name, meta["control_hz"],
                                                                             sim.control_hz))

    sim.open_task(entry.suite, entry.task_id)
    info = sim.load_layout(layout)  # this laptop's env: robot base, controller site, task text
    if int(info["placement_seed"]) != int(meta["placement_seed"]):
        raise ValueError("{}: layout {} has seed {} here, {} in the file".format(
            path.name, layout, info["placement_seed"], meta["placement_seed"]))
    xml = localize_model_xml(saved["model_xml"])
    display = rp.DisplaySim(xml)
    width = 1 + display.model._model.nq + display.model._model.nv
    if saved["states"].shape[1] < width:
        raise ValueError("{}: states have {} numbers, the model needs {}".format(
            path.name, saved["states"].shape[1], width))
    display_env = SimpleNamespace(sim=display, control_timestep=sim.env.control_timestep)
    scene = rp.SceneRenderer(xml, rp.IMAGE_SIZE)
    scene.check_state_size(saved["states"].shape[1])
    inset: Dict[str, Any] = {"image": None}
    tri = rp.follow_robot_base(rp._shadow_tri_view_config(sim.config), sim.env)
    tri = replace(tri, window_name="Policy {} - {}".format(number, rp.ascii_label(entry)))
    window = rp.collection_view_window(
        tri, display_env, sim.composer, headless=True, view_size=view_size,
        key_handler=lambda key: None, on_close=lambda: None, preview=lambda: inset["image"],
        scene_extras=lambda: [], badge_points=lambda: [])
    # run_policy.PolicyRun.status_text, with this attempt's numbers (try 1: the evaluation runs each layout once)
    owner = SimpleNamespace(number=number, count=len(entries), entry=entry, layout=layout,
                            placement_seed=int(meta["placement_seed"]), max_robot_s=float(meta["max_robot_s"]),
                            speed=1.0)
    dt = 1.0 / sim.control_hz
    video = rp.AttemptVideo(
        folder, fps=float(sim.control_hz),
        title="POLICY {}: {}".format(rp.ascii_label(entry), info["language"]),
        subtitle="{} | layout {} (seed {}) | try {} | policy step {}".format(
            entry.name, layout, meta["placement_seed"], 1, policy_step(entry)),
        stale_frame=None, work_dir=folder)
    try:
        for index, (state, hold) in enumerate(zip(saved["states"], saved["holds"])):
            robot_s = index * dt
            display.set_state(state)
            scene.set_state(state)
            agent, wrist = (scene.render(camera) for camera in rp.CAMERAS)
            inset["image"] = rp.inset_image(agent, wrist)
            window.panel_lines = (("RUNNING", rp.WHITE),
                                  ("success check held {}/{} steps".format(int(hold), pc.HOLD_STEPS), rp.WHITE),
                                  (rp.HELP, rp.GREY))
            before = window.display_stats()["frames"]
            window.update(display_env, status_text=rp.PolicyRun.status_text(owner, robot_s, 1))
            wait_for_frame(window, before)
            while video._queue.full():  # never drop a frame (live, push drops rather than block)
                time.sleep(0.002)
            video.push(window.last_frame, robot_s)
        seconds = int(meta["steps"]) * dt
        if result == "success":
            video.finish("success", seconds, "check held {} steps".format(pc.HOLD_STEPS), name)
        else:
            video.finish("failed", seconds, "time limit {:g} s".format(float(meta["max_robot_s"])), name)
        written = video.wait()
        if written is None or video.error or video.dropped:
            raise RuntimeError("{}: video not written (error {}, dropped {})".format(name, video.error, video.dropped))
        print("{}: {} frames, {} s robot time".format(name, video.frames, round(seconds, 2)), flush=True)
        return written
    finally:
        window.close()
        scene.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="the evaluation folder (with picked_states/)")
    parser.add_argument("--policy-root", type=Path, default=pc.POLICY_ROOT)
    parser.add_argument("--only", default="", help="comma-separated state file names (default: all picked)")
    args = parser.parse_args()
    files = sorted((args.out / PICKED_DIR).glob("*.npz"))
    if args.only:
        wanted = {n.strip() for n in args.only.split(",") if n.strip()}
        files = [f for f in files if f.name in wanted or f.stem in wanted]
    if not files:
        print("no saved states in {}".format(args.out / PICKED_DIR), file=sys.stderr)
        return 1
    entries = pc.find_policies(args.policy_root)
    folder = args.out / OUT_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    rp.enable_dpi_awareness()  # as run_policy.py: the window size in real pixels
    view_size = rp.default_window_size()
    print("{} attempts, window {}x{} -> {}".format(len(files), view_size[0], view_size[1], folder), flush=True)
    sim = rp.PreviewSim()
    try:
        for index, path in enumerate(files, 1):
            t0 = time.perf_counter()
            draw_one(sim, path, entries, folder, view_size)
            print("[{}/{}] {:.1f} s".format(index, len(files), time.perf_counter() - t0), flush=True)
    finally:
        sim.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
