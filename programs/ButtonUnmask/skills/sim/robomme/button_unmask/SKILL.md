# ButtonUnmask Fine Skill (COMPASS2-High)

## Entry Point & Registration
- Runner: `plus_run.py --task ButtonUnmask ...`
- Registry entry: `tasks.button_unmask_plus:SPEC` (`sim/robomme/tasks/registry.py`)
- Core module: `sim/robomme/tasks/button_unmask_plus.py`
- Offline tools: `sim/robomme/tools/button_unmask/` (`inspect_demos.py`, `inspect_waves_and_wrist.py`, `inspect_complete_m1.py`, `test_plus_demos.py`, `inject.py`)

## Official Task & Observed Plus Patterns
- Instruction: Press the button on the table (within the public deadline: before control step 90, last allowed press step 89), then pick up the opaque container(s) hiding the requested cube color(s) in the specified order (including `"all containers hiding <color> cubes"` quantifiers).
- Observed Plus patterns (generalized beyond the 3 training demos):
  1. **No conditioning video (`video_demo = 0`)**: all cube reveals occur live during execution.
  2. **Staggered reveal waves**: table starts empty except for the button (and optional tall occluder); subsets of cubes appear in 2–3+ staggered waves and are subsequently covered by identical containers.
  3. **Tall moving occluder pillar**: a tall (~30 cm) vertical occluder blocks parts of the front camera view and shifts after button press; target cubes behind the pillar can have 0 front-camera sightings and are visible only from an overhead wrist-camera vantage.
  4. **Rich distractors & multi-target instructions**: distractor cube colors (yellow, orange, purple, white, black), empty containers, dense packing (up to 16+ containers), and `"all"` quantifiers requiring up to 5+ sequential pick-and-putdown cycles.
  5. **Perceptual variations**: button recoloring (`button_colors`), lighting/tint/contrast shifts, and potential unseen container/cube color shifts.
  6. **Irreversible errors**: lifting any wrong container terminates the episode immediately with failure.

## Architecture
- **Geometry-first multi-view perception (`SceneMemory` + `tasks/plus_geo.py`)**:
  - Button localized at `t=0` purely from depth geometry (height 1.5–6.0 cm, largest footprint, wrist preferred) and refined via wrist depth right before pressing.
  - Lighting anomaly detector inspects robot white-link RGB and scene brightness/contrast to enable `white_balance=True` automatically when lighting is dim or tinted.
  - Continuous front + wrist RGB-D fusion across all reveal waves with birth-based wave bucketing (independent best front & wrist keyframes per wave, immune to stray partial-FOV fragments).
  - Calibrated HSV classifier distinguishes red, orange, yellow, green, cyan, blue, purple, pink, white, grey, and black.
- **Active-perception stage machine (`field.py` channel potentials + `pi0.5` inside guarded `W_k`)**:
  1. `watch_w1`: high overhead vantage (`z=0.45 m`) capturing Wave 1 across the full table (adapts up to step 28 if Wave 1 is delayed).
  2. `press_align` -> `press_stroke`: closed-gripper vertical channel press (`press_z = max(0.012, btn_top - 0.015)`), isotropic `sigma = 0.025`, confirmed by measured depth dwell/bottom-stop well before the step-89 deadline (one-shot safe; never double-presses).
  3. `retract_watch`: fast vertical retract (`0.018 m/step`) back to high overhead vantage (`z=0.45 m`), capturing Wave 2, Wave 3, and any Wave 4–5+ behind the tall occluder until settled (`>=18` quiet steps after last cube & bin birth).
  4. Per target `k = 0..K-1`: `approach_k` (transit `z=0.22`, wrist XY refinement) -> `grasp_k` (`pi0.5` owns grasp closure inside guarded `Workspace(radius=0.042, z_max=0.22, guard=0.12)` surrounded by fresh per-stage non-target bumps; open-gripper `pregrasp` on hover; container finger-width check `0.0170–0.0275 m`) -> `lift_k` (strictly vertical over `grasp_xy` + closed-loop front-depth lift verification before advancing!) -> `putdown_lower_k` -> `putdown_release_k` -> `putdown_retreat_k` (for all non-final targets) -> `done` (with lift-termination retry).
- **Premises & Evidence Self-Checks (`tasks/premises.py`, `tasks/evidence_check.py`, `tasks/plus_retry.py`)**:
  - Checks target coverage, front/wrist agreement, hue-boundary margin, lighting anomalies, empty/occluded bins, and target presence.
  - `FailureCounter` cycles XY retry offsets (`center`, `±1 cm X/Y`) and triggers expanded multi-view re-perception (`0.095 m`) after 2 failures on the same target.
- **Proactive High-Effort VLM Verification (`effort="high"`, `timeout=100 s`, `max_calls=6`, `max_seconds=400 s`)**:
  - Invoked proactively before irreversible container pickups whenever tall occluder, multi-wave, clutter (`>=6` bins), `"all"`/count quantifier, non-RGB requested color, lighting anomaly, or any evidence uncertainty is present.
  - Sends aligned numbered `settled_front.png`, `settled_wrist.png`, per-wave side-by-side Front|Wrist `wave<w>.png`, and per-container zoomed `crops.png` with factual depth-only timing metadata (unbiased; no heuristic color anchoring).
  - If VLM and non-empty geometry disagree, triggers 1 focused 5× zoomed tie-breaker VLM call on only the disputed containers.
