# PatternLock fine skill

## Entry point
- Command: `python sim/robomme/plus_run.py --task PatternLock ...`
- Registry entry: `tasks/patternlock_plus.py:SPEC` (registered as `"tasks.patternlock_plus"` in `sim/robomme/tasks/registry.py`, handling `"PatternLock"`).
- Skill assets: `skills/sim/robomme/patternlock/` (`opts.json`, `compile.json`, `compile_prompt.md`, `compiled.schema.json`, `rebuild/`).

## Official instruction and Plus change patterns
- Official instruction: *"watch the video carefully, then use the stick attached to the robot to retrace the same pattern"*.
- Plus variation patterns observed across conditioning demos (treated as general structural patterns, not fixed constants):
  1. **Grid geometry transforms between demo and execution**: Grid size (e.g., 3x3 up to 5x5), spacing (scale), translation, and in-plane yaw rotation can differ between the demonstration video and execution; the grid can also be disturbed or shifted mid-episode.
  2. **End-effector stick geometry variation**: The drawing stick attached at the hand pivot (`[0, 0, -0.0534]` in `panda_hand_tcp` frame) can be bent at an arbitrary angle and have a different length during execution compared to the nominal straight stick in original RoboMME, while the drawing tip must still approach and dwell vertically above each target dot at `z_tip ≈ 0.068 m`.
  3. **Execution start pose and registration dwell**: Execution can start from home pose (`z ≈ 0.47 m`) rather than already over node 0; multi-cell straight segments pass over intermediate dots at constant drawing height, and registering a vertex stop requires dwelling steadily over the target dot (~8–12 steps) until it highlights red.
  4. **Appearance, lighting, distractor, and camera/video perturbations**: Table material (wood/steel/white/grey), lighting, color casts/tints, desaturated highlights, depth noise, static/non-lattice distractors, arm occlusion of dots, wrist view occlusion, and downsampled conditioning videos (`<= 512` frames).

## Architecture and control design
### 1. Perception and calibration
- **Geometry-first multi-frame lattice detection (`detect_grid_multi`, `fit_lattice`)**: Masks the robot arm from forward kinematics (`tasks/plus_geo.py`), extracts low flat tabletop blobs from depth across multiple frames (12 evenly spaced drawing-phase frames for `demo_grid`, omitting any trailing `exec_t0` frame appended by `PlusSim.frames()`), and fits the maximal regular rectangular lattice `(rows, cols, origin, ux, uy)`. Drops non-lattice distractors and recovers occluded dots via lattice completion. For `exec_grid`, evaluates front + wrist depth and reuses `demo_grid` when >=80% of visible dots agree within 15 mm (handling front-row arm occlusion in original RoboMME).
- **3D stick calibration (`fit_stick_from_depth`, `_calibrate_stick_live`)**: Fits a cylinder anchored at the hand pivot on `wrist_depth` (largest 2D connected component + contiguous 3 mm axial histogram for depth-noise immunity) to recover stick axis `axis_h` and length `L`. If wrist depth is blind or unreliable, performs a brief active calibration motion using front depth before drawing.
- **Minimal geodesic vertical orientation + yaw fallback (`minimal_vertical_orientation`)**: Computes the minimal rotation from `R_home` aligning `axis_h` with `[0, 0, -1]`, and searches world-Z yaw offsets (`rot_z(psi) @ R_vert`) whenever a workspace corner fails IK while preserving 100% stick verticality.
- **Dual-channel pattern extraction**: Combines (a) visual red-highlight event ordering (`extract_visual_pattern`, using per-dot baseline capped by spatial median) and (b) kinematic vertex extraction (`extract_kinematic_pattern`, filtering pass-throughs and grazing trajectories by requiring low speed + close radial distance).

### 2. Evidence self-checks and look-and-answer model calls
- **Evidence checks (`tasks/evidence_check.py`)**:
  - `demo_grid` and `exec_grid`: lattice fit validity, residual RMS, expected `(rows, cols)` consistency.
  - `stick`: sufficient depth inliers, low radial residual, plausible radius/length.
  - `pattern`: visual vs. kinematic sequence agreement, non-muted visual signal, minimum vertex count.
- **Model-call triggers (`tasks/answer_sheet.py`)**: Triggered only when evidence self-checks mark the pattern uncertain (e.g., visual/kinematic disagreement, muted/greyscale highlights, or dropped video frames). Sends raw numbered grid overlay + up to 16 evenly distributed/key video frames (`demo_sheet.png`) with the derived sequence only as a hint.
- **Model-call budget**: Hard cap `max_model_calls = 4` per episode (default in `opts.json`), single attempt per call with 100 s timeout so calls never stall past runtime limits.
- **Memory-preserving fallback ladder (`tasks/plus_retry.py`)**: `verified_vis_kin` -> `vlm_answer_sheet` -> `kinematic_fallback` -> `visual_fallback`. Never discards remembered pattern order or falls back to the bare memoryless policy.

### 3. Stages and channel-potential execution
- Uses `field.py` channel-potential stages (`Workspace(goal, 0.0, 0.0)` with fresh non-blocking `Bump` lists per stage, `correction_path`, `gripper = -1.0`, `ep.home_quat = q_vertical_stick`):
  - `calib_stick` (conditional): only runs when wrist depth at `t=0` cannot calibrate the stick.
  - `approach_n0` (conditional): if execution starts above drawing height (e.g., home pose), moves above node 0 at `z_approach = 0.145 m` and descends straight to `z_draw = 0.068 m` (`approach_step = 0.013 m`).
  - `draw_n0` .. `draw_n{K-1}`: straight channel strokes at `z_tip = 0.068 m` (`draw_step = 0.010 m`) with live closed-loop dot confirmation (`_dot_is_red` checking both front camera jump and wrist-camera local background-subtracted redness). After arriving within `10 mm`, dwells up to 15 steps before applying small deterministic micro-nudges (12 steps each) if confirmation has not fired yet, preventing premature off-target stops while guaranteeing registration.
  - `hold_final_n{K-1}`: holds steadily over the final vertex (16 steps before gentle micro-nudges) until the episode terminates.
- **Step budgets**: Dynamic per-stage budget proportional to Euclidean stroke distance + dwell/nudge margin, reserving `reserve_steps = 120` within `ep.step_limit`.

### 4. Runtime premises (`PremiseMonitor`)
- `StickVerticalPremise`: checks stick world-Z alignment (`<= 12 deg` error) every step; on break, re-projects target hand orientation onto `rot_z(psi) @ R_vert` and rebuilds the active stroke.
- `GridStationaryPremise`: checks current front depth lattice against `exec_grid` every 2 steps (`quiet=1, quiet_max=8`); on break (e.g., mid-episode grid shift), refits `exec_grid` across recent frames, refreshes `exec_base_red`, and rebuilds the remaining stroke stages from the current pattern index.

## Skill files
- `opts.json`: default runtime hyperparameters (`max_model_calls`, `reserve_steps`, `z_draw`, `z_approach`, `draw_step`, `approach_step`, `chunk_len`).
- `compile.json`, `compile_prompt.md`, `compiled.schema.json`: schema and prompt for the look-and-answer pattern verification call (`demo_sheet.png`).
- `rebuild/`: schema and prompt for premise-break rebuild calls when grid/state verification requires VLM assistance.
