---
name: robomme-std-t1-demo-only
description: Tier 1 (Demo-Only, 0 simulator rollouts) task-agnostic meta skill for building a COMPASS2 fine skill for one regular RoboMME task from scratch using only offline training H5 demonstrations.
---

# COMPASS2 Regular RoboMME Meta Skill — Tier 1 (Demo-Only, 0 Rollouts)

You receive one regular RoboMME task name (`<Task>`), an isolated workspace (`$DEV_DIR`), the task's offline training H5 file (`$DEV_DIR/demos/record_dataset_<Task>.h5`, 25 official training episodes from `Yinpei/robomme-25-demos`), and this meta skill.

## 1. Strict Compliance Rules (Breaking Any Rule Invalidates the Submission)
- **Zero simulator interaction:** You MUST NOT run any simulator, `fake_plus_sim.py`, `regress_val.sh`, `eval_test.sh`, `BenchmarkEnvBuilder`, or SSH to `dev-host`/`GPU pool`. All development is strictly offline from `$DEV_DIR/demos/record_dataset_<Task>.h5` and unit/replay tests using `$ROBOMME_STD_DIR/.venv/bin/python`.
- **Zero test-split access:** Never read or inspect `dataset="test"`, `env_metadata/test`, or any test-split files.
- **No prior task solutions:** Never read, list, grep, or search `$WORKSTATION_ROOT/robomme-plus-pr/`, `$WORKSTATION_ROOT/c2-summary/`, `$WORKSTATION_ROOT/c3-summary/`, `$WORKSTATION_ROOT/compass-vm2/`, or sibling workspaces under `$ROBOMME_STD_DIR/pilot/` other than your own `$DEV_DIR`.
- **Runtime inputs:** Your task field receives strictly public observations (front/wrist RGB-D, camera intrinsics/extrinsics, proprioception, gripper state) and `task_goal`. Never simulator ground truth.
- **Zero runtime VLM calls (Tier 1 goal):** Aim for `$0` evaluation API cost (`0` model calls at runtime) using geometry-first + color-first perception, explicit episode-scoped program memory, and frozen `pi0.5` contact grasping inside tight workspaces `W_k`.

## 2. Environment & Framework
- Code repo: `$DEV_DIR/code` (cloned from `robomme-std-base-v1`, based on `compass2-base-v2`).
- Python: `$ROBOMME_STD_DIR/.venv/bin/python` (has `h5py`, `numpy`, `cv2`, `scipy`, `pytest`, `PIL`).
- Read `code/sim/robomme/tasks/template.py`, `code/sim/robomme/tasks/registry.py`, `code/sim/robomme/tasks/plus_geo.py`, `code/sim/robomme/field.py`, `code/sim/robomme/runtime.py`, and `code/sim/robomme/plus_episode.py` first to understand the exact observation dict (`obs`), `Stage`, `Bump`, `Workspace`, `forced_plan`, and `plus_run.py` interface.
- Note on `plus_run.py` / `fake_plus_sim.py` interface: at runtime on RoboMME, `fake_plus_sim.py` calls `plus_run.py --task <Task>` which loads `SPEC` from `tasks/registry.py`. Keep `runtime.py` and `dump_reset.py` untouched (`dataset="val"`). Register only your task in `sim/robomme/tasks/registry.py`.

## 3. Procedure
1. **Inspect H5 Schema & Dissect All 25 Train Demos:**
   - Write a script in `$DEV_DIR/code/sim/robomme/tools/<abbr>/analyze_h5.py` to inspect all 25 episodes in `$DEV_DIR/demos/record_dataset_<Task>.h5`: task_goal strings, conditioning video length (`video_steps` vs execution steps), front/wrist RGB-D shapes and camera matrices, table height, object 3D sizes/heights/colors from depth back-projection, container/cube/button positions, expert grasp/lift/putdown heights, finger widths, and approach/retreat kinematics.
   - Verify how `plus_geo.py` segments every frame of the 25 demos and measure exact perception/tracking accuracy across all 25 episodes.
2. **Design & Implement Task Field (`sim/robomme/tasks/<abbr>_plus.py`):**
   - Implement `TaskSpec` and `Field` subclass cleanly:
     - Conditioning video / reset compilation into explicit episode-scoped memory (target object(s), tracked positions, order/counts).
     - Stage machine using channel-potential (`forced_plan` or `Stage` attractors + non-target `Bump`s) for transit/approach/lift/putdown/retreat, while handing **contact grasping** to frozen `pi0.5` inside `Workspace` `W_k` with the original RoboMME prompt phrasing.
     - Robust `FailureCounter` retry offsets (empty close detection, hover timeout recovery, wrist-camera refinement before grasp) so stochastic `pi0.5` misses recover cleanly within `max_steps=1300`.
3. **Offline Verification Suite (Must Pass 100% Before Freeze):**
   - Write unit & offline replay tests in `$DEV_DIR/code/sim/robomme/tools/<abbr>/test_offline.py` verifying:
     - All 25 H5 demos: instruction parsing, conditioning-video memory compilation / target identification accuracy (target: 25/25), 3D localization error vs expert grasp/action XY (target: < 1.5 cm), and stage/workspace/bump construction with 0 exceptions.
     - Existing framework tests (`pytest sim/robomme/tests/test_field.py sim/robomme/tests/test_shared_plus.py`).
4. **Freeze & Report:**
   - Commit cleanly in `$DEV_DIR/code`, tag `t1-<abbr>-final`, and write `$DEV_DIR/work/FINAL.md` summarizing the architecture, 25-demo offline metrics, commit SHA, and known risks.
