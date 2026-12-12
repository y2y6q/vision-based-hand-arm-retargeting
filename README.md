# Vision-Based Hand-Arm Retargeting

**Low-cost dexterous teleoperation with a SpaceMouse and a webcam, and a controlled comparison of human and AI-agent demonstrations for imitation learning.**

<p align="center">
  <a href="docs/media/libero_spatial_bowl_on_plate.mp4"><img src="docs/media/libero_spatial_bowl_on_plate.gif" width="100%" alt="Franka Panda with a Shadow Hand placing a black bowl on a plate in a LIBERO scene, teleoperated with a SpaceMouse and a webcam"></a>
  <br>
  <sub>A human-teleoperated demonstration of the LIBERO-Spatial task "pick up the black bowl from table center and place it on the plate". A number key sends the approach planner to the bowl, the operator completes the grasp with the SpaceMouse and the webcam-tracked hand (inset, face pixelated), and LIBERO's success check fires at 7.7 s. GIF at 2× speed; click for three consecutive attempts at real speed.</sub>
</p>

This repository contains two connected pieces of work, developed in Prof. Yen-Ling Kuo's LIVE Robotics Lab at the University of Virginia:

1. **A teleoperation system** that drives a simulated Franka Panda arm and a five-fingered Shadow Hand (20 actuators) with commodity hardware only: a 3Dconnexion SpaceMouse moves the arm and a laptop webcam tracks the operator's fingers. No data glove, motion capture or VR headset is required.
2. **A study of demonstration sources.** Because the system exposes a well-defined command interface, a large language model agent (Claude Sonnet 5.5) can operate the same simulation. We collected 800 successful demonstrations on four LIBERO tasks from a human operator and from the agent acting through three different interfaces, trained 16 Diffusion Policies, and analyzed which data the policies could learn from.

All experiments run in simulation (robosuite + MuJoCo, with LIBERO scenes and success checks) on a Windows laptop; policies were trained on UVA's Rivanna cluster.

## Highlights

- **System.** SpaceMouse arm control through `OSC_POSE`, webcam finger control through MediaPipe and a DexPilot-style retargeting adapted to the Shadow Hand, a number-key approach planner, and a fixed 20 Hz control loop. A human operator succeeded in 80% of collection attempts on the four study tasks.
- **Study.** Four demonstration sources (Agent-Teleop, Agent-Knobs, Agent-Direct, Human) × four tasks × 50 successful demonstrations, 16 Diffusion Policies, each evaluated on the same 50 unseen layouts.
- **Findings.**
  - The interface given to the agent can decide whether its data is learnable at all. On the butter task, policies trained on data from two agent interfaces succeed 0% of the time, although the agent completed the task in 60–67% of collection attempts.
  - A successful demonstration does not guarantee a good policy. Agent-Teleop had the highest ketchup collection success (98%) but its ketchup policy reached only 38%.
  - The agent grasps more consistently than the human, yet neither grasp consistency nor established data-quality metrics shows a detectable association with policy success. Collection difficulty is the strongest correlate.

## Demos

### Human teleoperation

<p align="center">
  <a href="docs/media/libero_object_soup_collect.mp4"><img src="docs/media/libero_object_soup_collect.gif" width="49%" alt="Panda + Shadow Hand putting an alphabet soup can into a basket in LIBERO, recorded by the collection tool"></a>
  <a href="docs/media/libero_object_tomato_sauce_x3.mp4"><img src="docs/media/libero_object_tomato_sauce_x3.gif" width="49%" alt="Panda + Shadow Hand putting a tomato sauce can into a basket three times in a row in LIBERO"></a>
</p>

<sub>Left: a recording made by the collection tool itself, with the robot-time clock on top and the result banner at the end (GIF 2×). Right: three consecutive tomato-sauce attempts of 8.7, 8.6 and 8.4 s (GIF 4×). Red lines are rays cast straight down from each fingertip; they help judge height above an object.</sub>

### AI agent as the demonstrator

<p align="center">
  <a href="docs/media/agent_teleop_bowl.mp4"><img src="docs/media/agent_teleop_bowl.gif" width="32%" alt="Claude operating the robot through the Agent-Teleop interface on the bowl task"></a>
  <a href="docs/media/agent_knobs_bowl.mp4"><img src="docs/media/agent_knobs_bowl.gif" width="32%" alt="Claude operating the robot through the Agent-Knobs interface on the bowl task"></a>
  <a href="docs/media/agent_direct_bowl.mp4"><img src="docs/media/agent_direct_bowl.gif" width="32%" alt="Claude operating the robot through the Agent-Direct interface on the bowl task"></a>
</p>

<sub>Claude Sonnet 5.5 completing the bowl task on the same layout through the three interfaces: Agent-Teleop (8.0 s), Agent-Knobs (11.6 s) and Agent-Direct (9.8 s of robot time). The simulation pauses while the model reasons, so the clips show robot time only. The on-screen labels use the internal names 1A, 1B and 2. GIFs at 4×; click for MP4.</sub>

### Policy rollouts

<p align="center">
  <a href="docs/media/policy_butter_agent_teleop.mp4"><img src="docs/media/policy_butter_agent_teleop.gif" width="24%" alt="Diffusion Policy trained on Agent-Teleop butter data timing out"></a>
  <a href="docs/media/policy_butter_agent_knobs.mp4"><img src="docs/media/policy_butter_agent_knobs.gif" width="24%" alt="Diffusion Policy trained on Agent-Knobs butter data timing out"></a>
  <a href="docs/media/policy_butter_agent_direct.mp4"><img src="docs/media/policy_butter_agent_direct.gif" width="24%" alt="Diffusion Policy trained on Agent-Direct butter data succeeding"></a>
  <a href="docs/media/policy_butter_human.mp4"><img src="docs/media/policy_butter_human.gif" width="24%" alt="Diffusion Policy trained on human butter data succeeding"></a>
</p>

<sub>Diffusion Policies trained on each source's butter demonstrations, on layouts never seen in training. From left to right: Agent-Teleop and Agent-Knobs (0% success over 50 layouts; both time out at 30 s), Agent-Direct (76%) and Human (74%). The two small images in the lower left are the policy's own camera inputs. GIFs at 4×; click for MP4.</sub>

<details>
<summary>Earlier prototypes (Allegro Hand, grippers, Jaco)</summary>

<p align="center">
  <a href="docs/media/libero_shadow_pick_place.mp4"><img src="docs/media/libero_shadow_pick_place.gif" width="24%" alt="Panda + Shadow Hand picking up a bowl in LIBERO"></a>
  <a href="docs/media/allegro_cube_grasp.mp4"><img src="docs/media/allegro_cube_grasp.gif" width="24%" alt="Panda + Allegro Hand grasping a cube"></a>
  <a href="docs/media/libero_robotiq3_pick_place.mp4"><img src="docs/media/libero_robotiq3_pick_place.gif" width="24%" alt="Panda + Robotiq three-finger gripper in LIBERO"></a>
  <a href="docs/media/jaco3_cube_lift.mp4"><img src="docs/media/jaco3_cube_lift.gif" width="24%" alt="Jaco + three-finger gripper lifting a cube"></a>
</p>

Panda + Shadow Hand in LIBERO before the approach planner existed, Panda + Allegro Hand on a cube, Panda + Robotiq three-finger gripper, and Jaco + three-finger gripper. LIBERO's success check did not fire in these early runs; they show the control pipeline, not task completions.

</details>

## Teleoperation system

<p align="center">
  <img src="experiments/agent_vs_human/figures/teleop_system_simple_en.svg" width="70%" alt="Data flow: the operator drives a SpaceMouse, number keys and a webcam; fixed code turns these into a 26-D action every 0.05 s, which the controller and MuJoCo execute; every step is recorded">
</p>

**Arm (SpaceMouse).** The six axes pass through a deadzone, smoothing and a speed limit, and incrementally move a *target pose*. The action sent to robosuite's operational-space controller (`OSC_POSE`) is the difference between this target and the current end-effector pose. Motion is mapped relative to the viewing camera, so pushing the cap forward always moves the hand into the screen. Releasing the cap freezes the target, so the arm does not drift.

**Hand (webcam).** MediaPipe detects 21 landmarks of the operator's right hand. For the Shadow Hand, a DexPilot-style objective converts them into joint angles and then into 20 actuator targets, with three changes motivated by real-hand tests: each finger is scaled to the Shadow Hand's segment lengths every frame, thumb elevation out of the palm plane is amplified to compensate for the webcam's depth underestimation, and the discrete pinch snap is replaced by a continuous mapping. The Allegro Hand uses [dex-retargeting](https://github.com/dexsuite/dex-retargeting) in a side process.

**Approach planner.** Number keys 1–9 send the hand to a pre-grasp point above the corresponding object (lowest fingertip 2 cm above its top). The planner tries straight-line routes first and falls back to OMPL's RRT-Connect, keeping 1.5 cm of clearance around the whole robot. It never commands the fingers, and any SpaceMouse input cancels it immediately. Every recorded step stores whether the operator or the planner drove the arm.

**No shared control.** The robot never assists the operator: no automatic grasping, no snapping to objects, no correction of the operator's motion. Safety code may slow down or reject a command but never moves the robot on its own. The planner is the single, explicit exception: it runs only on a key press, never blends with operator input, and hands control back on the first SpaceMouse input.

**Data-collection tool.** For LIBERO tasks, the tool samples a random layout, waits for objects to settle, and counts an attempt as successful when LIBERO's own success predicate holds for 0.5 s. Each attempt produces one CSV row (outcome, duration, layout, termination cause), a video of exactly what the operator saw, and, for successes, a demonstration file with the full simulator state and the 26-D action at every step.

**Webcam-only mode (experimental).** A separate entry drives both arm and fingers from a single webcam by estimating the 3-D wrist position from the palm's apparent size, with a left-hand clutch and top/side orthographic views. It has had one real-hand session; later latency fixes are verified in simulation only.

### Engineering fixes

Most of the engineering effort went into finding and removing root causes of unexpected behavior. The fixes with the clearest measurements:

| Problem | Cause and fix | Before → after |
| --- | --- | --- |
| Hand drifts with no arm input | robosuite's OSC re-anchored its goal to the current pose every step, and the control point sat behind compliant wrist joints. The system now keeps its own desired pose (5 cm leash) and controls a rigid mount point. Test: 6 s of finger motion, no arm input. | 109 mm → 0.26 mm |
| Slow LIBERO loop | An unused camera was rendered every step, Python's `sleep` overshot by ~14 ms on Windows, and the display was rescaled. | 8 Hz → 21 Hz (free-running) |
| Uneven step timing | The loop was paced by Windows' 15.6 ms clock; it now runs on a fixed 20 Hz grid with a 1 ms timer. | 18.5–19.6 Hz → 20.00 Hz |
| Rotation pushes the hand sideways | robosuite's default `uncouple_pos_ori` treats position and rotation separately; disabled. | 28 mm → 1.7 mm (median) |
| Allegro fingers barely follow | Mirrored webcam image labeled as the wrong hand, an extra scaling step, and relative mode; all corrected. | correlation 0.15 → 0.88 |
| SpaceMouse ignored after a new layout | A reset discarded the device's learned zero point, which the wireless device never re-sends while idle; the zero point now survives resets. | 3.2 s → 0.34 s (median) |

Numbers come from replaying logged inputs or from real session logs.

## Study: human vs. AI-agent demonstrations

**Question.** How does the *interface* given to an AI demonstrator change the data it collects, and do policies learn from that data as well as from human data?

**Setup.** Identical for all sources:

- Robot: LIBERO's mounted Panda with a Shadow right hand, palm parallel to the table, fully open at the start.
- Tasks: three LIBERO-Object tasks (put the ketchup, tomato sauce or butter in the basket) and one LIBERO-Spatial task (put the black bowl from the table center on the plate). The objects are a tall bottle, a short can, a thin flat box and a bowl.
- Layouts: one seeded sequence of random layouts, so attempt *k* of every source starts from the same scene.
- Control: 20 Hz, 26-D actions (6 arm + 20 hand), 2 ms physics step, 20 s of robot time per attempt.
- Success: the task's own predicate holding for 0.5 s. Each source collects until it has 50 successes per task.

**Sources.** The agent receives the task instruction, three rendered views (main, scaled top and side views around the hand), object bounding boxes, fingertip positions and the results of its previous commands, and replies with up to 20 JSON commands per turn (at most 30 turns). The simulation is paused while it reasons.

| Source (internal name) | Arm | Hand |
| --- | --- | --- |
| Agent-Teleop (1A) | Same as the human: six SpaceMouse values through the same mapping, plus number keys for the planner | 18 finger motors set individually; wrist fixed |
| Agent-Knobs (1B) | Same as Agent-Teleop | 7 knobs, each moving a fixed group of joints |
| Agent-Direct (2) | World-frame velocities (cm/s, deg/s); no mapping, no planner | 20 motors, including the 2 wrist motors |
| Human | Physical SpaceMouse and number keys | Webcam retargeting to 20 motors |

Agent-Teleop vs. Agent-Knobs changes only the hand interface; Agent-Teleop vs. Agent-Direct changes arm and hand together. The human source serves as a reference.

### Collection

Successes / attempts until 50 successes per task. Nearly all failures were the 20 s limit expiring.

| Task | Agent-Teleop | Agent-Knobs | Agent-Direct | Human |
| --- | --- | --- | --- | --- |
| Ketchup | 50/51 (98%) | 50/59 (85%) | 50/62 (81%) | 50/58 (86%) |
| Tomato sauce | 50/52 (96%) | 50/53 (94%) | 50/50 (100%) | 50/53 (94%) |
| Butter | 50/75 (67%) | 50/83 (60%) | 50/56 (89%) | 50/82 (61%) |
| Bowl | 50/56 (89%) | 50/57 (88%) | 50/60 (83%) | 50/58 (86%) |
| **Total** | 200/234 (85%) | 200/252 (79%) | 200/228 (88%) | 200/251 (80%) |

- Mean robot time per successful demonstration was 8.9–16.5 s across cells. The human's time includes decision time; the agent's excludes it.
- The three agent sources needed 4.1, 4.6 and 4.4 hours of model reasoning for 200 demonstrations each (about $36–40 at API prices). The 200 human demonstrations took one session of about 3.5 hours including breaks.
- The approach planner drove 39% of the human's arm steps and 34–35% of the teleoperation-style agent sources' steps.
- On ketchup, all 12 Agent-Direct failures were side grasps; all 23 of its top-down pinch grasps succeeded.

### Policies

Each (source, task) pair trains one Diffusion Policy (CNN variant, [official implementation](https://github.com/real-stanford/diffusion_policy)): two 128 px cameras (front and wrist) plus arm joints, hand joints and end-effector position as observations; absolute end-effector pose (6D rotation) plus 20 hand targets as actions; observation horizon 2, prediction horizon 16, 8 executed steps. Static frames are removed before training. All 16 policies share identical hyperparameters: 100k steps, batch size 64, a single seed, final checkpoint, about 2.7 h each on one RTX 3090.

Evaluation uses 50 layouts per task that no source saw during collection or practice, with the diffusion noise seeded per layout so every policy faces identical conditions; 30 s limit, success = task predicate true for 10 consecutive steps.

| Task | Agent-Teleop | Agent-Knobs | Agent-Direct | Human |
| --- | --- | --- | --- | --- |
| Ketchup | **38** | 86 | 72 | 74 |
| Tomato sauce | 100 | 92 | 100 | 100 |
| Butter | **0** | **0** | 76 | 74 |
| Bowl | 84 | 92 | 86 | **26** |
| Mean | 55.5 | 67.5 | 83.5 | 68.5 |

Policy success rate (%) over 50 unseen layouts. With 50 trials, a 74% success rate has a 95% Wilson interval of roughly 60–84%, so two cells near 75% must differ by about 17 points to be distinguishable.

### Findings

1. **The source ranking is task-dependent.** Agent-Direct has the best mean, but the lead rests on two cells: butter, where it is the only agent source whose policy succeeds, and the human bowl policy (26%). Without butter, Agent-Knobs (90%) and Agent-Direct (86%) are within evaluation noise of each other.
2. **Both teleoperation-style agent sources yield 0% on butter**, although the agent completed the task in 60–67% of collection attempts. The Agent-Knobs butter policy disturbed another object in every trial, and about 85% of its actions exceeded the controller's per-step bounds and were clipped. Human data collected with the same arm interface, at an even lower collection success (61%), trained a 74% policy, so the failure appears to be a property of the agent's butter data; with a single training seed, an optimization or pipeline failure is not yet ruled out.
3. **High collection success does not guarantee a good policy.** Agent-Teleop had the highest ketchup collection success (98%) and the weakest ketchup policy (38%).
4. **Human data does not dominate.** The human bowl policy reached 26%, while the other three human policies are within 12 points of the best agent source.

**What makes the data learnable?** Replaying all 800 demonstrations and reading simulator contacts at lift-off:

- The agent is more consistent in *finger use* than the human on every task, mostly with the thumb, index and middle fingers (on butter, 96–100% of each agent source's demonstrations share the most common finger set, against 54% for the human). The human is more consistent in *hand orientation* on the three LIBERO-Object tasks (yaw spread at lift-off 1–14° vs. 13–121° for the agent sources). The human's finger commands are also about an order of magnitude jerkier.
- Finger consistency is **not** associated with policy success (Spearman ρ = −0.26, p = 0.33 over the 16 cells), and neither are the action-variance, state-variance and jerk metrics from prior work on demonstration quality (Li et al., ICRA 2025; Belkhale et al., NeurIPS 2023).
- Collection difficulty is the strongest correlate: policy success correlates with collection success (ρ = 0.64, p = 0.008) and inversely with demonstration duration (ρ = −0.58, p = 0.017), with the human butter cell as a clear exception. Among 48 per-demonstration measures, contact-to-lift time is the strongest (ρ = −0.58), but it does not survive correction for multiple comparisons and is itself correlated with duration. It is a hypothesis for future tests, not a result.

### Limitations

- Simulation only; several real-hand retests of mapping changes are still pending.
- One training seed and 50 evaluation trials per policy; the 16 cells share sources and tasks and are not independent.
- One human operator (who also built the system) and one agent model; four tasks.
- Agent and human conditions are not fully equal: the agent's reasoning time is excluded from the time limit, it receives object boxes and fingertip positions as numbers, its prompt contains grasping guidance, and its prompts were developed on the same four tasks.
- Agent-Teleop vs. Agent-Direct changes arm and hand interfaces together and cannot attribute the difference to either.

### Next steps

- Audit the pipeline for the 0% butter cells (action labels, conversion back to controller deltas, clipping).
- Train every cell with at least three seeds and evaluate on 100 layouts.
- A factorial comparison of arm interface, hand interface and planner availability, with matched information and time budgets for agent and human.
- Object-relative data-quality measures fixed in advance and tested by intervention (filtering, subsampling, mixing sources).
- More objects, several human operators, more than one agent model, a second policy class, and an operator study of the teleoperation system itself.

## Getting started

Windows only for now. Three Python environments, because LIBERO needs an older robosuite:

| Environment | Contents | Used for |
| --- | --- | --- |
| `.venv-robosuite` | Python 3.10, robosuite 1.5.2, MuJoCo 3.3.7 (`requirements-robosuite-wrist.lock`) | Panda + Allegro teleoperation |
| `.venv-libero` | Python 3.8, robosuite 1.4.0, MuJoCo 3.2.3, LIBERO from a clone at commit `8f1084e` in `third_party/LIBERO` (not included; see `docs/libero_windows.md`) | LIBERO teleoperation, data collection, the study |
| `.venv-dp` | Python 3.8 with a CUDA build of PyTorch; reuses `.venv-libero`'s packages | Running trained policies locally |

dex-retargeting 0.4.6 runs in its own Conda environment (`third_party/dex_retargeting_0_4_6/PROVENANCE.md`), and the approach planner's OMPL worker in an `ompl_planner` Conda environment. Policy training uses the official Diffusion Policy code at commit `5ba07ac`, cloned into `third_party/diffusion_policy` (not included). The full walkthrough with diagnostics is in [`Run Instructions.txt`](Run%20Instructions.txt); [`RUN_COMMANDS.md`](RUN_COMMANDS.md) documents the daily commands and every option (in Chinese).

### Teleoperation

```powershell
# SpaceMouse arm + webcam fingers, Panda + Allegro
.\.venv-robosuite\Scripts\python.exe .\scripts\run_spacemouse_panda_wrist_teleop.py integrated
# LIBERO scene, Panda + Shadow
.\.venv-libero\Scripts\python.exe .\scripts\run_libero_spatial_panda_shadow_teleop.py
# Same, plus the approach planner (1-9 picks an object, M swaps the hand mount)
.\.venv-libero\Scripts\python.exe .\scripts\run_libero_panda_shadow_planner_teleop.py --suite libero_object
# Data collection on top of the planner entry (CSV per attempt, S records a video)
.\.venv-libero\Scripts\python.exe .\scripts\run_libero_collect.py --suite libero_object
# Webcam only (C pause, -/= gain, R reset, Q quit)
.\.venv-libero\Scripts\python.exe .\scripts\run_libero_spatial_panda_shadow_camera_teleop.py
```

Without a SpaceMouse or webcam, most entries accept `--headless --headless-smoke` or `--viewer-smoke` and feed synthetic input. This checks start-up, not teleoperation quality.

### Reproducing the study

Collected data, training sets and trained policies are not part of the repository.

```powershell
# Human collection: one task per command, practice (separate layouts, nothing saved) or real
.\.venv-libero\Scripts\python.exe experiments\agent_vs_human\human\run_human_collect.py --task ketchup --mode practice
# Agent collection; the three entries are Agent-Teleop, Agent-Knobs and Agent-Direct
.\.venv-libero\Scripts\python.exe experiments\agent_vs_human\agent\run_agent_collect.py --suite libero_object
.\.venv-libero\Scripts\python.exe experiments\agent_vs_human\agent\run_agent_1b_collect.py --suite libero_object
.\.venv-libero\Scripts\python.exe experiments\agent_vs_human\agent\run_agent_2_collect.py --suite libero_object
# Demonstrations -> training sets (same processing for all four sources)
.\.venv-libero\Scripts\python.exe experiments\agent_vs_human\build_dataset.py
# Formal evaluation (50 unseen layouts per policy) and a single policy in the collection window
.venv-dp\Scripts\python.exe experiments\agent_vs_human\dp_eval\eval_policies.py
.venv-dp\Scripts\python.exe experiments\agent_vs_human\dp_eval\run_policy.py --policy 1
```

- `--task` takes `ketchup`, `tomato_sauce`, `butter` or `bowl`. For the agent entries, use `--suite libero_object --tasks 4|5|6` for ketchup, tomato sauce and butter, and `--suite libero_spatial --tasks 2` for the bowl.
- The agent calls Claude through the Claude Code CLI (`claude -p`, stream-JSON, no tools) under the CLI's logged-in account; `--check-login` checks it. `--llm scripted` replaces the model with a fixed rule for testing at no cost.
- The full prompts are in `experiments/agent_vs_human/agent/llm_agent/prompt*.py`.
- Training runs on a Slurm cluster: `experiments/agent_vs_human/dp_training/rivanna/` has the environment setup and job scripts; `check_pipeline.py` runs one training step as a smoke test.
- `run_policy.py --list` shows the 16 policy numbers.

### Tests

```powershell
.\.venv-robosuite\Scripts\python.exe -m pytest -q .\tests
.\.venv-libero\Scripts\python.exe -m pytest -q .\tests\test_libero_spatial_teleop.py .\tests\test_libero_camera_teleop.py .\tests\test_camera_arm_control.py .\tests\test_libero_views_and_options.py .\tests\test_libero_planner_teleop.py .\tests\test_libero_collection.py .\tests\test_libero_collect_device.py .\tests\test_reset_feedback.py
.\.venv-libero\Scripts\python.exe -m pytest -q experiments\agent_vs_human\agent\tests experiments\agent_vs_human\human\tests experiments\agent_vs_human\tests experiments\agent_vs_human\dp_training\tests
.venv-dp\Scripts\python.exe -m pytest -q experiments\agent_vs_human\dp_eval\tests
```

The planner worker tests need the `ompl_planner` Conda environment and are skipped without it. Two checks in `dp_training/tests` compare the training configs with the built training sets under `data/` and fail when those sets are absent.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/wrist_teleop/mapper.py`, `device.py`, `axis_calibration.py` | SpaceMouse input, deadzones, axis calibration |
| `src/wrist_teleop/osc.py`, `loop_timing.py` | `OSC_POSE` actions and goal freezing; the fixed 20 Hz loop |
| `src/wrist_teleop/hand_input.py`, `shadow_hand_input.py`, `allegro_hand_input.py`, `shadow_dex.py`, `dex_retargeting.py` | Webcam + MediaPipe, finger mappings, the dex-retargeting side process |
| `src/wrist_teleop/libero_spatial_teleop.py`, `libero_views.py` | LIBERO sessions and the threaded operator window |
| `src/wrist_teleop/libero_planner_teleop.py`, `libero_motion_planning.py`, `scripts/ompl_planner_worker.py` | Approach planner and the OMPL + MuJoCo collision-check worker |
| `src/wrist_teleop/libero_collect_teleop.py`, `libero_collection.py`, `libero_attempt_video.py`, `libero_collect_device.py` | Data-collection tool: success checks, attempt log, operator video, demonstration files |
| `src/wrist_teleop/camera_arm_control.py`, `libero_camera_teleop.py`, `operator_views.py` | Webcam-only mode |
| `experiments/agent_vs_human/human/` | Human collection entry for the study |
| `experiments/agent_vs_human/agent/` | The three agent interfaces: Claude CLI client, prompts, views, command parsing and execution |
| `experiments/agent_vs_human/build_dataset.py` | Demonstrations → training sets |
| `experiments/agent_vs_human/dp_training/` | Diffusion Policy training on top of the official code, Slurm scripts |
| `experiments/agent_vs_human/dp_eval/` | Batch evaluation, policy viewer, rendering videos from saved states |
| `configs/`, `assets/`, `templates/` | Control, camera and retargeting settings; robot models; SpaceMouse driver profile |
| `docs/` | Setup notes and the detailed development log (`docs/progress_log_zh.md`, in Chinese) |

An earlier PyBullet / panda-gym prototype (Panda + Allegro) is kept frozen in `third_party/panda-gym` as a behavioral reference; `scripts/verify_frozen_baseline_hash.py` checks that it is unchanged.

## Changelog

- **December 2026.** 16 Diffusion Policies evaluated on 50 unseen layouts each; replay-based analysis of grasp consistency and data-quality metrics across all 800 demonstrations.
- **November 2026 (late).** The four-source study: agent interfaces Agent-Teleop, Agent-Knobs and Agent-Direct, human collection entry with a 20 s limit, 4 × 200 demonstrations, training-set builder, Diffusion Policy training on Rivanna.
- **November 2026 (early).** Approach planner (straight routes, OMPL fallback, clearance), data-collection tool with live success checks and operator videos, fixed 20 Hz timing, rotation-coupling and SpaceMouse-reset fixes.
- **October 2026.** LIBERO with Shadow Hand and grippers, drift fix (109 mm → 0.26 mm), 8 → 21 Hz, DexPilot for Shadow, camera-relative SpaceMouse mapping, webcam-only mode.
- **September 2026.** robosuite version: Panda + Allegro with dex-retargeting, Panda / Jaco grippers, three-view display.

## Acknowledgments

Built on [robosuite](https://github.com/ARISE-Initiative/robosuite), [MuJoCo](https://github.com/google-deepmind/mujoco), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [MediaPipe](https://github.com/google-ai-edge/mediapipe), [dex-retargeting](https://github.com/dexsuite/dex-retargeting), [OMPL](https://ompl.kavrakilab.org/) and [Diffusion Policy](https://github.com/real-stanford/diffusion_policy). panda-gym (MIT), dex-retargeting 0.4.6 (MIT), the dex-urdf Shadow Hand (Apache-2.0) and the MuJoCo Menagerie Shadow Hand assets keep their own licenses; see `THIRD_PARTY_NOTICES.md`. LIBERO (MIT) and Diffusion Policy (MIT) are used from outside clones and are not redistributed here.
