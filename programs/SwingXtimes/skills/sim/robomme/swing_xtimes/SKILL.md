# SwingXtimes fine skill (Compass2)

## Entry point
- Runner: `plus_run.py --task SwingXtimes --seed <seed> --revision <commit> --out <dir>`
- Registry entry: `sim/robomme/tasks/swing_xtimes_plus.py:SPEC` (registered in `sim/robomme/tasks/registry.py`)
- Offline original-RoboMME harness & injector: `sim/robomme/tools/swing_xtimes/inject.py:make`

## Task & Observed Plus Patterns
Official task goal: pick up the requested coloured cube, move it repeatedly between the right-side and left-side targets for the requested number of repetitions in the requested order, put down the cube on the table, and press the stop button. Plus rule: visits count only after target dodges settle.

Observed RoboMME-Plus patterns (from released training demos, as patterns):
1. **Higher repetition counts**: 4–6 cycles (vs 1–3 in original RoboMME); parser handles arbitrary 1–20 word or numeric counts.
2. **Variable swing direction**: either `right-to-left` or `left-to-right` (original RoboMME was always `right-to-left`).
3. **Relocated stop button**: button can spawn anywhere on the tabletop rather than only near `(-0.2, 0)`.
4. **Target dodging before visits count**: when approached by the held cube, a target disk can dodge away repeatedly (1–4+ rapid slides of ~6–8.5 cm) before settling; visits count only once dodges settle and are accompanied by a saturated-red highlight.
5. **Lower swing height & clear put-down**: expert swings around `z ≈ 0.074 m` and puts the cube down at a clear table location (initial pickup spot) at `z ≈ 0.050 m` before pressing the button with closed fingers.
6. **Perceptual & object variations**: dim ambient lighting, moving coloured spotlights on the table, and varied cube dimensions/shapes.

## Architecture
- **Compile & evidence checks (`build_plus`)**:
  - Deterministic instruction parser extracts `(target_color, first_side, second_side, num_repeats)` with self-checks; falls back to `ctx.compile()` (`compile_prompt.md` + `compiled.schema.json`) only when parsing is uncertain.
  - Geometry-first perception (`plus_geo`) classifies 2 low round target disks (`top < 0.020 m`, sorted by `y` into right/left), 1 wide stop button (`top ~0.033 m`), and graspable cubes (`top >= 0.018 m`), using both raw and white-balanced (`white_balance=True`) HSV/RGB scoring.
  - `evidence_check` verifies counts and colour-score margin; any uncertain role triggers `AnswerSheet` via `FallbackLadder` (one attempt, 95 s timeout, per-episode cap 4 look-and-answer / 6 total calls).
- **Real-time target tracker (`DiskTracker`, ~5–6 ms/frame)**:
  - Filters low-band depth (`0.0042 <= h <= 0.0175 m`) above the fitted table plane before grid binning (automatically ignoring arm and held cube), masks static button/non-target footprints, and jointly assigns right/left disks (supplementing from wrist depth if front is occluded).
  - Separates saturated-red visit highlights (`R > 72, R - max(G,B) > 55, max(G,B)/R < min(0.20, 0.45 * baseline_gb_ratio)`) from coloured spotlights on grey disks (high G/B).
- **Stages**:
  1. `pick` (+ bounded hover `pick_pregrasp` open-gripper descent, `pick_retry_retreat`, `pick_lift`): policy grasps target cube inside `W_pick` with fresh non-target bumps protecting all other cubes and the stop button.
  2. `swing_{i}` (+ `swing_peek` active unocclusion lift when a target dodges behind the arm for >= 6 steps): channel-potential transport stages on `field.py` carrying the grasped cube at `z = 0.075 m` (`gripper = -1.0`), tracking dodges immediately on every step; visit confirmed on 2 consecutive steps of saturated-red highlight over a stationary disk (or 12 steps pure-geometry stationary dwell fallback).
  3. `putdown_lift` -> `putdown_transit` -> `putdown_place` -> `putdown_release` -> `putdown_retreat`: lift to `z = 0.165 m`, carry to a clear spot away from targets/button/cubes, lower to `z = 0.052 m`, open gripper, and retreat to `z = 0.165 m`.
  4. `press_approach` -> `press_button`: close fingers above the stop button (`z = 0.120 m`, `transit_z = 0.215 m`) and press straight down (`channel_press_contact`) to `z = 0.024 m` with offset retries if needed.
- **Premises (`PremiseMonitor`, reserve 140 steps)**:
  - `ActiveTargetPremise`: opens a window on target dodge (`disp >= 0.020 m`) or stale occlusion (`stale_after = 15`), holding visit confirmation until settled; resolves via `DiskTracker` / `plus_geo` re-acquisition (0 model calls) or side-guarded `AnswerSheet` rebuild.
  - `CubeInHandPremise`: detects accidental mid-swing drop (`finger` outside `[0.0055, 0.0365]` for 4 steps), re-localizes target cube (excluding known non-target cubes), and returns to `pick` while preserving `swing_idx`.

## Files
- `compile_prompt.md`, `compiled.schema.json`, `compile.json`: compile fallback for ambiguous instructions.
- `rebuild/compile_prompt.md`, `rebuild/compiled.schema.json`, `rebuild/compile.json`: rebuild prompt schema.
- `opts.json`: `{"max_model_calls": 6, "reserve_steps": 140}`.
