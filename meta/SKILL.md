---
name: robomme-std-t2-v3-val
description: Tier 2 (Standard v3 + val rollouts, frugal VLM) task-agnostic meta skill for building a COMPASS2 fine skill for one regular RoboMME task from scratch using train H5 demos and val-split rollouts only.
---

# COMPASS2 Regular RoboMME Meta Skill — Tier 2 (Standard `v3` + `val` Rollouts)

You receive one regular RoboMME task name (`<Task>`), an isolated workspace (`$DEV_DIR`), the task's offline training H5 file (`$DEV_DIR/demos/record_dataset_<Task>.h5`), and this meta skill.

## 1. Strict Compliance Rules (Breaking Any Rule Invalidates the Submission)
- **Zero test-split access:** You MUST NEVER touch `dataset="test"`, `env_metadata/test`, or `eval_test.sh`. All simulator regressions MUST run strictly on **`dataset="val"` (episodes `0–49`)** via `$ROBOMME_STD_DIR/bin/regress_val.sh`. Never edit `dataset="val"` in `runtime.py` or `dump_reset.py`.
- **No prior task solutions:** Never read, list, grep, or search `$WORKSTATION_ROOT/robomme-plus-pr/`, `$WORKSTATION_ROOT/c2-summary/`, `$WORKSTATION_ROOT/c3-summary/`, `$WORKSTATION_ROOT/compass-vm2/`, or sibling workspaces under `$ROBOMME_STD_DIR/pilot/` other than your own `$DEV_DIR`.
- **Runtime inputs:** Strictly public observations (front/wrist RGB-D, camera intrinsics/extrinsics, proprioception, gripper state) and `task_goal`. Never simulator ground truth at runtime.
- **Tier 2 (`v3`) Philosophy:** Geometry-first + color-first perception and explicit episode-scoped memory. Keep runtime VLM calls frugal: **0 model calls** when evidence is unambiguous; use `AnswerSheet` / `effort="medium"` only when evidence self-checks (`evidence_check.py`) detect ambiguity or a broken premise.

## 2. Environment & Tools
- Code repo: `$DEV_DIR/code` (cloned from `robomme-std-base-v1`, `dataset="val"` locked).
- Local Python (for H5 analysis & unit tests): `$ROBOMME_STD_DIR/.venv/bin/python`.
- GPU pool `val` regression (50 episodes `0–49` on `dataset="val"`, `max_steps=1300`):
  ```bash
  $ROBOMME_STD_DIR/bin/regress_val.sh \
    --run std-t2-<abbr>-<tag> \
    --repo $DEV_DIR/code \
    --rev HEAD \
    --task <Task> \
    --episodes 0-49 \
    --max-steps 1300 \
    --kind r49 --streams 2 --wait
  ```
  - You can run a fast subset first (e.g., `--episodes 0-11` for quick dev iteration, then full `--episodes 0-49` on `val`).
  - Inspect failure logs on GPU pool via:
    `ssh -o BatchMode=yes <POOL_HOST> 'python3 $POOL_STORAGE_DIR/simenv/robomme/bin/summary.py std-t2-<abbr>-<tag>'`
    and per-episode logs under `$POOL_STORAGE_DIR/simenv/robomme/runs/std-t2-<abbr>-<tag>/eps/`.

## 3. Procedure
1. **Dissect Train H5 Demos (Offline):** Inspect all 25 episodes in `$DEV_DIR/demos/record_dataset_<Task>.h5` (instruction phrasing, video vs execution structure, 3D geometry/heights/colors from depth, expert kinematics).
2. **Build Clean Task Field (`sim/robomme/tasks/<abbr>_plus.py`):**
   - Register in `sim/robomme/tasks/registry.py`.
   - Frozen `pi0.5` executes contact grasping inside tight `Workspace` `W_k` with non-target `Bump`s and original RoboMME stage prompts; channel-potential stages handle transit, pre-grasp, lift, putdown, and retreat.
   - Add `PremiseMonitor` + `FailureCounter` retries + frugal `AnswerSheet` fallback (0 calls on clean scenes).
3. **Iterate on `dataset="val"` (`0–49`):**
   - Run `regress_val.sh` on `0–11` first, fix bugs, then run full `0–49` on `dataset="val"` (`max_steps=1300`).
   - Target `>= 49/50 (98%)` or `50/50 (100%)` on `val` with `0` exceptions and `0` (or near-0) VLM calls.
4. **Freeze & Report:**
   - Commit cleanly, verify full `0–49` `val` regression on the exact frozen commit, tag `t2-<abbr>-final`, and write `$DEV_DIR/work/FINAL.md` with exact `val` metrics, commit SHA, VLM calls, and wall/step stats.
