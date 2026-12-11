# StopCube fine skill (Compass2)

## Entry Point & Registration
- Runner: `plus_run.py --task StopCube` (same interface as every Compass2 task)
- Registry: `sim/robomme/tasks/registry.py` (`_REGISTERED = ["tasks.stopcube_plus"]`)
- Spec: `sim/robomme/tasks/stopcube_plus.py:SPEC` (`TaskSpec(name="StopCube", build_plus="tasks.stopcube_plus:build_plus", skill="stopcube", injector="tools.sc.inject:make", opts={"max_model_calls": 4, "reserve_steps": 60})`)

## Task Goal & Observed Plus Patterns
- **Official task goal**: Press the button to stop the moving cube just as it reaches the flat circular target on the requested visit/pass number `N` (e.g., "fifth time", "ninth time"). There is no conditioning video.
- **Plus patterns observed in demos (expressed as general patterns, not demo constants)**:
  1. **2D curved trajectories with near-misses**: Ellipses with near-miss passes on the far side (must not be counted as visits or trigger false presses), fast circular orbits (passing the target while the robot is still approaching the button), and figure-8 (lemniscate) crossings with variable speed along the curve.
  2. **Higher visit counts**: Counts beyond original RoboMME's 2..5 (seen up to 9th in demos; parser supports arbitrary ordinals/cardinals 1..50 with VLM fallback).
  3. **Target appearance & size variation**: Ring colours and target footprint radius vary (e.g., smaller blue-white bullseye target under `ring_colors` perceptual variation).
  4. **Wider button placement & oblique perspective bias**: Buttons appear further across the workspace; top-face depth slicing (`h >= top - 4mm`) plus overhead wrist-camera refinement during hover eliminates oblique front-camera offset.
  5. **Depth component merging near the target**: Standard `plus_geo` (`h_min = 6mm`) can merge the cube with the target disc on near-misses/crossings or at `t=0`, or merge a nearby button with the target disc. Separate height slices (`h > target_top + 5mm` for the cube; `5..20.5mm` excluding the button base and dilated tall pixels for the target) prevent merging with zero colour dependence.

## Architecture: Stages, Premises, Evidence & Model Calls
### Stages (channel-potential stages on `field.py`, empty policy workspace, gripper closed `-1.0`)
1. `approach_above`: Moves to `(btn_x, btn_y, max(0.125, btn_top + 0.095))` at `0.022 m/step` with a fresh non-target `Bump` over the target zone when separated (`> 0.14 m`). Refines `(btn_x, btn_y, btn_top)` from overhead wrist depth on arrival.
2. `approach_ready`: Descends straight down to `(btn_x, btn_y, btn_top + 0.028)` (`z_ready`, ~2 cm cleanly above button cap). Already armed to trigger press if visit `N` is imminent.
3. `hover_wait`: 1-step channel-potential hold at `z_ready` so `update(o)` evaluates tracking and arrival prediction at every 20 Hz control tick without chunk lag.
4. `press`: Channel-potential descent to `(btn_x, btn_y, max(0.010, btn_top - 0.015))` (`forced_plan` named `"channel-potential button press contact"`). Calibrated lead time `press_lead = 3.2` steps (`+ 0.30` trigger window) lands button depression (`o.p[2] <= btn_top - 0.002`) dead-centre on visit `N`.
5. `retreat`: Lifts straight up to `z_above + 0.02` after full press depression.

### High-Slice Tracker & Curved-Trajectory Arrival Predictor
- `StopCubeTracker` runs every step (~3.5 ms/frame) on world height strictly above the target (`h > target_top + 5mm`) with robot capsule masking and automatic median-filter denoising under noisy depth.
- Multi-track association isolates the moving cube automatically in the presence of static distractors, preserves visit counts across post-occlusion track re-acquisition, and guards against teleport/re-acquisition chords (`jump <= 0.10 m`).
- Visit counter uses continuous segment-to-target distance with hysteresis (`enter_r = clamp(0.88 * target_r, 0.022, 0.032)`, `exit_r = max(enter_r + 0.018, 0.048)`), counting from `t=0` even during approach.
- `predict_arrival` combines a weighted quadratic fit (with sharp V-corner reversal detection and 1.65x physical speed sanity bound), an algebraic circular-arc fit (for tight fast circles), and close-range linear tangent estimation; triggers only when strictly approaching with `d_miss <= min(0.020, max(0.015, 0.65 * target_r))`.

### Premises (`tasks/premises.py`, `quiet=3, quiet_max=6, max_rebuilds=2`)
- `CubeTrackedPremise`: Checks `unseen_steps <= 8` and no unresolved multi-live-moving-cube ambiguity. Resolves single-object re-acquisition from geometry; escalates to `AnswerSheet` (`mark_keys=False`) if ambiguous.
- `TargetPresentPremise`: Periodically verifies target disc position when cube is `> 8.5 cm` away. Resolves unambiguous shifts from geometry (0 model calls); escalates to `AnswerSheet` if ambiguous.
- `ButtonPresentPremise`: Verifies button cap position in front view (approach) or wrist view (hover). Resolves single-button shifts from geometry; escalates to `AnswerSheet` if ambiguous.

### Evidence Self-Checks, Model-Call Triggers & Fallbacks
- `evidence_check` verifies parsed `N`, button count (`expected=1`), target count (`expected=1`), and any colour qualifiers in the instruction.
- Model calls (`AnswerSheet`, `max_calls=4`, `timeout=100s`, `retries=0`) fire ONLY on uncertainty:
  1. `unparsed_target_n` (`ctx.compile`)
  2. `uncertain_button` (e.g. merged cube+target at `t=0` resembling a second large high object)
  3. `flat_target_depth_miss` / `uncertain_target` (flat target invisible to depth, or multiple candidate targets)
  4. `multi_cube_with_colour` / `premise_rebuild` (multiple live moving cubes or unresolved premise break)
- Normal unambiguous episodes make **0 model calls**. `FallbackLadder` degrades `evidence -> model -> heuristic` (never raising out of an episode; `SafeField` wraps the whole field).

## Skill Files
- `compile_prompt.md`, `compiled.schema.json`, `compile.json`: compile call schema/prompt.
- `rebuild/compile_prompt.md`, `rebuild/compiled.schema.json`, `rebuild/compile.json`: premise rebuild prompt/schema.
- `opts.json`: `{"max_model_calls": 4, "reserve_steps": 60}`.
