# PickXtimes Fine Skill (COMPASS2-High)

## Entry Point & Registration
- Runner: `plus_run.py --task PickXtimes ...`
- Registry: `tasks.pickxtimes_plus:SPEC` registered in `sim/robomme/tasks/registry.py`
- Implementation: `sim/robomme/tasks/pickxtimes_plus.py`
- Unit tests: `sim/robomme/tests/test_pickxtimes_plus.py`
- Offline verification tools: `sim/robomme/tools/pickxtimes/` (`test_plus_demos.py`, `inject.py`, `make_gate_b_suite.py`, `dissect_demos.py`, `analyze_target_motion.py`)

## Task & Observed Plus Patterns
- **Official instruction**: Pick up a specified colored cube and place it on the target pad a stated number of times, then press the stop button (`pick up the <color> cube and place it on the target, repeating this [pick-and-place] action <N> times, then press the button to stop`). Zero conditioning video frames.
- **Extra Plus rule**: Release the object and retreat vertically upward after every placement.
- **Observed general patterns across Plus demos**:
  - Higher repetition counts (e.g., 6–8 cycles) and wider object/button workspace placement than original RoboMME.
  - Additional distractor cubes and unseen cube colors (e.g., yellow alongside red/green/blue).
  - Tabletop texture and appearance variations (e.g., marble surface, lighting/color-cast shifts, noisy depth, low-chroma pads).
  - Moving target pads that follow smooth curved trajectories (e.g., ellipses) while the cube is not resting on them, freeze while a cube rests on the pad, and resume moving once the cube is lifted.
  - Severe or complete front-camera occlusion of the target pad by the robot arm during descent and release, requiring continuous dual-view (front + wrist) fusion.
  - Pure top-down end-effector orientation throughout pick, transport, placement, retreat, and closed-gripper button pressing.

## Architecture
### 1. Geometry-First Perception & Dual-View Tracking
- **Initial binding (`plus_geo`)**: Detects all tabletop objects from robot-masked depth (`find_objects` / `group_by_height`) using measured footprint area, height, and shape (cubes ~4 cm tall / ~18–20 cm^2; button ~3.3 cm tall / ~50 cm^2 grey cap; target pad ~0.8 cm tall / ~48 cm^2 round disk). Color is treated strictly as an attribute (dual raw + grey-world white-balanced HSV classification).
- **20 Hz Dual-View `PadTracker`**: Fuses front and wrist RGB-D views with 2×2 subsampled height-band robot capsule masking (~16–23 ms/step), conditional 3×3 depth median filtering when tabletop depth sigma is noisy, split-ring connected-component merging, and angular-span-gated outer-rim circle fitting to avoid cube-shadow centroid bias. Fits circular-arc velocity/angular-rate kinematics with discontinuity/teleport guards.
- **Dual-View `CubeTracker`**: Localizes the target cube from unobstructed high-altitude frames (plus post-retreat verification) and keeps cube coordinates updated if the pad drifts or shifts.

### 2. Stages & Field Ownership
- `pick`: `pi0.5` owns **all** grasp closures inside `Workspace(radius=0.058, z_max=0.145, guard=0.15)` around `cube_xy` (`goal_z=0.085`). Uses repeat-aware prompt (`"... repeating this action five times ..."`) for RGB cubes and color-free primary prompt (`"pick up the cube"`) for unseen non-RGB hues, with bounded open-gripper pre-grasp alignment (`z=0.082`) if `pi0.5` hovers at high altitude (`> 0.072 m`) without descending. Never interrupts `pi0.5` below `z=0.072 m`.
- `lift`: Purely vertical closed-gripper channel-potential lift (`z -> 0.168 m`, `bumps=[]`, `floor_z=0.008`) to avoid tabletop bump deadlocks at low grasp heights; confirms non-empty grasp (`f >= 0.009`) at `z >= 0.145 m`.
- `transport_place`: Stationary targets transit at `z=0.148 m` then descend vertically; moving targets solve earliest feasible **chord-intercept + pre-descent ambush** (`max_step=0.024`) across the orbit interior to measured release height `z_rel = clip(pad_top + 0.5*cube_top + 0.013, 0.036, 0.068)` and release when `min(d_now, d_next) <= 0.022–0.028 m`.
- `release_open` -> `retreat_up` -> `verify_place`: Opens gripper to full width (`f >= 0.036`), retreats strictly upward (`z >= 0.142 m`, `bumps=[]`), and visually verifies placement at unobstructed high altitude before incrementing `cycles_done` (missed placements retry without incrementing).
- `btn_approach` -> `btn_press`: Transits at high altitude (`z=0.155 m`) with full cube-avoidance bumps (`include_target_cube=True`) and closed gripper (`f < 0.012`), then executes a purely vertical closed-gripper press stroke (`bumps=[]`) onto `button_xy` with bounded micro-search if bottom is reached without termination.

### 3. Premises, Evidence Self-Checks & High-Effort VLM Triggers
- **Premises (`tasks/premises.py`)**:
  - `grasp_held`: Detects mid-air cube drops (`z > 0.075 m` and `f < 0.0085`), triggers bounded open-gripper re-localization and returns cleanly to `pick`.
  - `pad_tracked`: Monitors unseen target steps during transport; resolves via high-altitude re-acquisition and VLM pad re-localization (`rebuild/pad_lost_prompt.md`) if still lost.
- **Evidence Self-Checks (`tasks/evidence_check.py`)**: Checks object count plausibility, cube size consistency, `plus_geo` warnings, global/local lighting & color-cast anomalies (`R/B`, `B/R` variance), top-2 color margin, and raw vs white-balanced hue disagreement.
- **High-Effort VLM Calls (`effort="high"`, cap `6` calls/episode, timeout `110 s`)**:
  - **Proactive initial binding** (`init_cube`, `init_pad`): Invoked automatically on cluttered scenes (`>= 4` cubes), non-RGB target colors, extreme brightness/tint/local spotlight casts, noisy depth / missing pad, low top-2 color margin, or raw!=wb disagreement. `init_pad` enforces distinctness from button/cube and rejects `low` confidence.
  - **Reactive recovery** (`reverify_cube`, `pad_lost`): Invoked via `FailureCounter` after 2 consecutive grasp failures (empty close / pick timeout) or unresolved `pad_tracked` breaks.
  - **Memory-preserving fallback**: Never falls back to bare policy on counting/memory stages (`high-effort VLM -> geometry/tracker heuristic -> bounded retry`).

### 4. Skill Files
- `compile_prompt.md`, `compiled.schema.json`, `compile.json`: Structured compile specification.
- `rebuild/`: `pad_lost_prompt.md` and `reverify_cube_prompt.md` look-and-answer prompts.
- `opts.json`: Default runtime options (`effort: high`, `max_vlm_calls: 6`, `vlm_timeout_s: 110`).
