# RouteStick fine skill (Compass2)

## Entry point
- Runner: `plus_run.py --task RouteStick --seed <seed> --revision <rev> --out <dir>`
- Registry: `sim/robomme/tasks/registry.py` -> `tasks.routestick_plus:SPEC` (`robot="tool"`, gripper fixed to `-1.0`).

## Task & Plus patterns
- Official task: watch the conditioning video, then use the drawing stick attached to the robot to reproduce the same drawn path around vertical obstacle boards between circular tabletop targets without prolonged gaps in valid drawing.
- Plus patterns observed across the three released demos (as general patterns):
  1. Execution starts at home pose (`z ~ 0.475 m`) rather than already on the starting target.
  2. Longer routes with repeated backtracking and conditioning videos that may exceed 512 frames (downsampled at runtime).
  3. Execution layout shifts, rotations, and tighter target/board spacing relative to the conditioning video, plus taller obstacle boards.
  4. Varied tool geometry (shortened stick measured from `wrist_depth` at execution reset), requiring lower drawing `z_eef` where `panda_hand` sits below the obstacle board tops and must rotate yaw tangent to each arc with board-clearing lift-and-unwind maneuvers at sharp cusps.
  5. Drawing continuity: avoid long pauses above drawing height.
  6. Target registration dwell variation: some episodes require holding on each target (~15 steps) until the target highlights red, while others register immediately on contact.

## Architecture
- **Geometry-first perception (`tasks/plus_geo.py`)**: multi-frame depth detection of circular targets (`top in [0.004, 0.042]`) and obstacle boards (`top >= 0.048`), union-span 1D alternating lattice fitting (recovers arm-occluded boards/targets), and runtime tool tip offset measurement from `wrist_depth`.
- **Evidence-first route extraction & self-checks (`tasks/evidence_check.py`)**: extracts target visit sequence and CW/CCW lateral cross-products from conditioning-video EEF trajectories (with delta-redness / white-trail visual fallback when EEF is missing). Verifies layout counts, lattice residual, hop adjacency, and lateral excursion margins before acting.
- **Model calls (`tasks/answer_sheet.py`, `ctx.compile`, `ctx.rebuild`)**: zero calls when evidence is clear; triggered on layout mismatch, missing/ambiguous route hops (`compile_prompt.md` + `route_keys.png` + `route_hint.txt`), or unresolved mid-episode premise breaks (`rebuild/compile_prompt.md`). Budgeted (`max_model_calls: 6`), single-attempt per trigger.
- **Channel-potential stages (`field.py`, `runtime.py`)**: empty policy workspace `W_k`, fresh non-target bumps per stage covering every obstacle board and non-target circular disc, elliptical arc waypoints around each board with outward-normal yaw (`{0, pi}` symmetry branch centered at `layout.row_angle` to keep joint 7 centered on both front and back arcs), phase-matched per-segment `rot_step` and orientation-checked arc transitions when `needs_yaw` is active, two-step joint-7-safe lift-and-unwind maneuvers at sharp cusps, adaptive red-highlight target dwell (`>= 3` centered steps on confirmed fresh red flash, else 18 steps), and original-phrasing stage prompts.
- **Premises (`tasks/premises.py`) & retries (`tasks/plus_retry.py`)**:
  - `BoardsStillThere`: occlusion-safe check of unoccluded boards every 4 steps; resolves layout shifts via multi-frame lattice re-fit without a model call, escalating to `ctx.rebuild()` only if re-fit fails.
  - `StrokeProgress`: detects stalls (e.g. obstacle contact) and switches approach (`widen_arc` -> `enable_yaw_and_lift` -> `wide_high_spin`) via `FailureCounter`.
