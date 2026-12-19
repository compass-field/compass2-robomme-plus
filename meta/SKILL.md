---
name: robomme-std-t3-v4-high-val
description: Tier 3 (High-Exploration v4-high + val rollouts + proactive high-effort VLM) task-agnostic meta skill for building a maximum-reliability COMPASS2 fine skill for one regular RoboMME task from scratch using train H5 demos and val-split rollouts only.
---

# COMPASS2 Regular RoboMME Meta Skill — Tier 3 (High-Exploration `v4-high` + `val` Rollouts)

You receive one regular RoboMME task name (`<Task>`), an isolated workspace (`$DEV_DIR`), the task's offline training H5 file (`$DEV_DIR/demos/record_dataset_<Task>.h5`), and this meta skill.

## 1. Strict Compliance Rules (Breaking Any Rule Invalidates the Submission)
- **Zero test-split access:** You MUST NEVER touch `dataset="test"`, `env_metadata/test`, or `eval_test.sh`. All simulator regressions MUST run strictly on **`dataset="val"` (episodes `0–49`)** via `$ROBOMME_STD_DIR/bin/regress_val.sh`. Never edit `dataset="val"` in `runtime.py` or `dump_reset.py`.
- **No prior task solutions:** Never read, list, grep, or search `$WORKSTATION_ROOT/robomme-plus-pr/`, `$WORKSTATION_ROOT/c2-summary/`, `$WORKSTATION_ROOT/c3-summary/`, `$WORKSTATION_ROOT/compass-vm2/`, or sibling workspaces under `$ROBOMME_STD_DIR/pilot/` other than your own `$DEV_DIR`.
- **Runtime inputs:** Strictly public observations (front/wrist RGB-D, camera intrinsics/extrinsics, proprioception, gripper state) and `task_goal`. Never simulator ground truth at runtime.
- **Tier 3 (`v4-high`) Philosophy:** Prioritize held-out generalization and maximum success rate (`100%` target) over token frugality:
  - Deep quantitative dissection of all 25 train H5 demos.
  - Frame-by-frame post-mortems on every `val` failure, timeout, or slow/high-retry episode (even passing ones with high step counts!).
  - **Proactive `effort="high"` VLM verification (`gpt-6.1-sol`)** via `AnswerSheet` / `ctx.compile` / `ctx.rebuild` whenever visual/spatial evidence has low margin, occlusion, close-pass ambiguity, or repeated grasp failure (bounded timeout `<= 100s`, `max_calls=4..6`).
  - Closed-loop physical action confirmation (verified lift/grasp height & finger width, wrist-camera refinement before grasp, non-target collision bumps, premise monitors).

## 2. Environment & Tools
- Code repo: `$DEV_DIR/code` (cloned from `robomme-std-base-v1`, `dataset="val"` locked).
- Local Python (for H5 analysis & unit tests): `$ROBOMME_STD_DIR/.venv/bin/python`.
- GPU pool `val` regression (50 episodes `0–49` on `dataset="val"`, `max_steps=1300`):
  ```bash
  $ROBOMME_STD_DIR/bin/regress_val.sh \
    --run std-t3-<abbr>-<tag> \
    --repo $DEV_DIR/code \
    --rev HEAD \
    --task <Task> \
    --episodes 0-49 \
    --max-steps 1300 \
    --kind r49 --streams 2 --wait
  ```
  - Inspect GPU pool summaries & logs via:
    `ssh -o BatchMode=yes <POOL_HOST> 'python3 $POOL_STORAGE_DIR/simenv/robomme/bin/summary.py std-t3-<abbr>-<tag>'`

## 3. Procedure
1. **Deep Quantitative H5 Dissection:** Analyze all 25 train H5 episodes in `$DEV_DIR/demos/record_dataset_<Task>.h5` (exact 3D object/container/cube/button geometry, lighting/color margins, occlusion patterns, expert approach/grasp/lift/putdown kinematics).
2. **Build High-Reliability Task Field (`sim/robomme/tasks/<abbr>_plus.py`):**
   - Register in `sim/robomme/tasks/registry.py`.
   - Dual-view (front + wrist) geometry-first perception + explicit episode-scoped memory.
   - Proactive `effort="high"` VLM disambiguation when perception margin is low or after repeated grasp failures (safe fallback if broker unavailable).
   - Tight `Workspace` `W_k` for frozen `pi0.5` contact grasping, fresh per-stage non-target `Bump`s, wrist XY refinement, and structured `FailureCounter` retry offsets.
3. **Iterate & Harden on `dataset="val"` (`0–49`):**
   - Run `regress_val.sh` on `0–11`, then full `0–49` (`dataset="val"`, `max_steps=1300`).
   - Diagnose EVERY failure, timeout, and slow (>500 step) episode; harden margins and recovery branches until `50/50 (100%)` on `val` with `0` exceptions and strong step margin.
4. **Freeze & Report:**
   - Commit cleanly, confirm full `0–49` `val` regression on the exact frozen commit, tag `t3-<abbr>-final`, and write `$DEV_DIR/work/FINAL.md` with exact `val` metrics, commit SHA, VLM call stats, and open risks.
