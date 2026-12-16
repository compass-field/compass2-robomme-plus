# PickHighlight Fine Skill (COMPASS2-High)

## Entry Point & Registry
- Runner: `plus_run.py --task PickHighlight ...`
- Registry: `tasks/pickhighlight_plus.py:SPEC` (`build_plus="tasks.pickhighlight_plus:build_plus"`, `injector="tools.pickhighlight.inject:make"`, `skill="pickhighlight"`, `robot="gripper"`).

## Task Summary & Plus Patterns
The instruction asks the robot to press the push-button, pick up all cubes highlighted with circular areas on the table one by one (avoiding wrong-object pickups through the final button press), and finally press the button again to stop.

Patterns observed across the released Plus demonstrations:
- **No conditioning video:** all highlights appear live during execution.
- **High density & similar colors:** many cubes (9–17+ in demos) sharing a narrow hue family; color cannot reliably distinguish highlighted targets from distractors.
- **Short highlight cues:** simultaneous (and potentially sequential/short/low-contrast/static-at-t0) highlight disks (~10–12 mm above table) lasting 24–45 steps.
- **Variable button location:** the grey push-button shifts position across episodes.
- **Periodic rearrangement waves:** subsets of cubes smoothly slide and swap places throughout the episode (~every 80–140 steps, lasting ~33–45 steps).
- **Perceptual variations:** table textures, lighting changes, and contrast variations.

## Architecture
1. **Geometry-First Perception (`detect_button_and_init`, `detect_cubes_fast`):**
   - Uses `plus_geo` at `h_min=0.006` (base area + height) refined with front+wrist `h_min=0.018` cap detection to localize the button (`2–7 mm` accuracy).
   - Uses a fixed-plane depth heightmap with `h_min=0.018` (excluding 10 mm highlight disks) and `plus_geo` gap-filling (`binary_closing & ~seen`), automatically invoking `plus_geo.detect(..., split=True, expected_area=0.0019)` whenever cubes touch.
2. **Dual-Modal Highlight Watcher (`CubeTrackerAndHL`):**
   - Combines RGB whiteness/change and depth elevation (`4.5–17.5 mm`, `h_t < 0.019 m`) on unoccluded visible table rings around each tracked cube, with sequential burst capture, static-at-t0 / turn-off-after-t0 fallback, and immutable `hl_locked` target freezing once `WAIT_HIGHLIGHT` finishes.
3. **Continuous Two-Stage Constant-Velocity Tracker:**
   - Stage 1 matches visible tracks (`miss <= 2`) with a tight 2.8 cm gate so occluded tracks never steal visible cubes.
   - Stage 2 re-acquires occluded tracks strictly against leftover unclaimed detections, flagging tight close passes (`< 3.6 cm`, or `< 4.8 cm` with occlusion) and long occlusions (`>= 8 st` with `> 3.5 cm` jump) as ambiguous while storing a dense 180-frame ring buffer.
4. **Proactive High-Effort VLM Verification (`PickHighlightVLM`, `effort="high"`, `timeout=110s`, `max_calls=8`):**
   - **Call Site 1 (Highlight Confirmation):** unbiased identification of all highlighted cube IDs from baseline, peak highlight burst(s), and enhanced difference image(s); proactively invoked on complex/similar-color scenes (`>= 8` cubes) or any uncertain evidence. Multi-modal depth/VLM fusion prevents RGB-only hallucinations on white/dim tables when depth separation is crisp while letting VLM rescue static/uncertain targets and drop RGB-only glare.
   - **Call Site 2 (Dense-Window Identity Disambiguation):** unbiased trajectory tracing over a 6-frame dense local event window before committing to any ambiguous target or after 2 failed grasp attempts, rejecting stale windows, low-confidence guesses, implausible jumps (`> 32 cm`), and reassignments onto already-picked cubes.
5. **Stages, Premises & Safety Guards (`PickHighlightField`):**
   - `WAIT_HIGHLIGHT` / `HOLD_WAVE`: hold high (`z >= 0.30 m`) so the front camera stays unobstructed during highlights and rearrangement waves.
   - `PRESS_BUTTON_START` / `PRESS_BUTTON_END`: channel-potential vertical press with closed gripper, full-stroke target `press_z = clamp(btn_top - 0.011, 0.018, 0.023)` with 4-step physical bottom-out dwell, wave-busy guard before descent, wrist refinement on retry at `z = 0.165 m`, and fresh non-target cube bumps.
   - `APPROACH_CUBE` -> `GRASP_CUBE` (`pi0.5` inside tight `W_k`, wrist xy refinement guarded strictly to `z in [0.090, 0.175]` and `<= 1.8 cm`, two-tier hover & yo-yo assist `z=0.075/0.095 -> 0.048/0.068` switching to pure-pick `PROMPT_PICK_COLOR` with color cycling on repeated retries, `already_lifted` z-gate `< 0.050 m` + 3-step dwell, wrong-object gripper-open safety guard, `FailureCounter`) -> `LIFT_AND_PLACE` (confirmed lift `z >= 0.125 m` with `lift_confirmed_steps >= 3`, clear-spot placement, high retreat).
   - `PremiseMonitor`: `SceneSettledPremise` and `TargetPresentPremise`.
