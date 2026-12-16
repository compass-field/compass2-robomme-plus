# SwingXtimes COMPASS2-High Fine Skill

## Entry Point & Registry
- Runner: `plus_run.py --task SwingXtimes ...`
- Registry: `tasks/registry.py` (`"tasks.swingxtimes_plus"`) -> `tasks/swingxtimes_plus.py:SPEC`
- Skill directory: `skills/sim/robomme/swingxtimes/` (`opts.json`, `compile_prompt.md`, `compiled.schema.json`, `compile.json`, `rebuild/`)

## Task Specification & Plus Patterns
- **Official goal**: Pick up the specified cube, swing it back and forth between the right-side target (smaller world `y`, left of front camera image) and left-side target (larger world `y`, right of front camera image) in the order and repetition count stated by the instruction, place the cube down on the table, and press the stop button.
- **Public Plus rule**: More repetitions and variable target motion; visits count after target dodges settle.
- **General patterns observed from released Plus demos**:
  1. Both `right-to-left` and `left-to-right` swing orders occur.
  2. Higher repetition counts (4–6 cycles / 8–12 visits in demos; generalized to 1–20).
  3. Reactive multi-step target dodging (0–4+ slides per visit when the held cube approaches, 6–8.5 cm per slide over ~4–10 ticks).
  4. Visit registration produces a dual physical signature on the visited disk: a `+1.5 mm` depth height rise plus bright pure-red highlight (robust to `light_disco` colored spotlights, which never raise depth and leave G/B high).
  5. Perceptual variations such as `light_disco` (moving colored spotlights + dimmed table), variable button placements (including `x > 0` near front camera), and variable cube/target positions.

## Architecture
- **Reset Perception (`classify_reset_scene`)**:
  - Multi-view geometry-first detection (`plus_geo`, `h_min=0.0025`, front raw + white-balanced + overhead wrist fusion).
  - Stepped cap-over-base 3D profile scoring for the stop button; low flat height slice for target disks; compact tall objects for cubes.
  - Lighting-anomaly detector (`brightness`, `R/B` tint ratio, `chrom_p99` spotlight spread).
  - `evidence_check` self-checks (`count_plausible`, button margin, cube color margin, instruction parse confidence).
- **Proactive High-Effort VLM Verification (`AnswerSheet`, `effort="high"`, `timeout=110s`, `max_calls=6`)**:
  - Triggered whenever instruction parsing is uncertain, object counts or button margin fail checks, or multiple cubes appear under any lighting anomaly, non-RGB color, or close color score margin.
  - Also used in `FailureCounter` target verification (`reperceive_after=2`) and `TargetTrackedPremise` rebuilds if a target is lost after full-table rescan.
- **Fast Per-Step Target Tracker (`TargetDiskTracker`, ~6 ms/tick)**:
  - Plane-calibrated front RGB-D height slice with tight static-obstacle exclusion, partial-occlusion circle-arc center recovery, depth-noise deadband, and dual-signal visit highlight confirmation (`delta_top >= 0.95 mm` OR pure red + mild depth rise), backed by a 12-tick dead-center settled-dwell fallback.
- **Field Stages & Safeguards (`SwingXtimesField`)**:
  - `pick`: `W_pick` (`radius=0.055m`, `goal_z=cube_top+0.085m`) with fresh per-stage bumps; `pi0.5` owns grasp closure; bounded open-gripper hover pre-position after 60 stalled ticks; `FailureCounter` retreats (`pick_retreat`) before re-localizing and never switches onto known `other_cubes`.
  - `lift` -> `swing_high` (visit 0 clears wrong target & obstacles) -> `swing_chase` (closed-loop 4-step `field.correction_path` segments at adaptive `swing_z`, clearing `plan` via `stage_changed()` on any target dodge `> 1.0 cm` or confirmed visit).
  - `putdown_lift` -> `putdown_move` (guaranteed-clear empty table spot `>= 11.5 cm` from both targets and obstacles) -> `putdown_down` -> `putdown_open` -> `putdown_retreat`.
  - `btn_approach` (closed gripper, overhead wrist-depth cap refinement) -> `btn_press` (vertical press with bounded spiral offset retry on stall).
- **Premises (`PremiseMonitor`)**:
  - `CubeHeldPremise`: detects dropped cube (`finger < 0.0045` for 3 ticks during holding phases) -> retreats, re-localizes, re-grasps, and resumes at the exact saved `visit_idx`.
  - `TargetTrackedPremise`: detects lost active target (`unseen >= 14` ticks) -> `full_rescan` -> high-effort VLM rebuild -> last-seen guess.
