# PickHighlight fine skill

## Entry Point
- Runner: `plus_run.py --task PickHighlight ...`
- Registry: `tasks.pickhighlight_plus:SPEC` (`sim/robomme/tasks/pickhighlight_plus.py`)

## Task & Plus Patterns
- Official instruction: press the button, pick up all highlighted cubes one by one, then press the button again to stop (avoiding wrong-object pickups through the final button press).
- Plus variations observed in demos (patterns):
  1. More cubes & targets (9/13/17 cubes, 5/6/6 highlighted vs 3-6 cubes, 1-3 highlighted in original RoboMME).
  2. Shorter early highlight cues (physical ~10-11 mm disk + white brightness delta in world-space annulus around each cube).
  3. Periodic smooth curved-arc cube rearrangements throughout execution (every ~80-140 steps, ~30 steps duration, 2-9 cubes moving at up to ~0.32 m/s).
  4. Relocated button position and look-alike/non-primary cube colors on varied table textures.
  5. Final stop-button press required after all highlighted cubes are picked and placed back on the table.

## Design
- **Perception**: Two-pass geometry-first initial detection (`plus_geo.detect` on front + wrist) separates the whole button (~50 cm^2) before splitting flush cubes (`expected_area=0.0019`). Per-step fast 5 mm aliasing-filled masked-depth tracker (~10-15 ms/step) with constant-velocity Hungarian assignment, 3D + front-camera-ray robot-occlusion detection, soft RGB tie-breaking, target-count conservation invariant, and explicit identity-uncertainty flags.
- **Highlight Capture**: Robot holds high (`z >= 0.45 m`) during early steps (`observe_highlights`) for unobstructed viewing. World-space annulus detector checks both physical height rise (`dz`) and luminance/white delta vs `t=0`. Ambiguous/occluded highlight evidence triggers `AnswerSheet.ask`.
- **Premises (`tasks/premises.py`)**:
  - `SceneStationary`: pauses irreversible acts and retreats arm high (`z = 0.26 m`) when a rearrangement threatens the active target/gripper/button/placement or occludes a cube; resolves from tracker evidence (0 model calls) or triggers `AnswerSheet` rebuild with target-count conservation if identities merged/lost.
  - `TargetStillThere`: detects target displacement during approach/grasp and rebuilds stage goal + fresh bumps.
- **Field Stages (`field.py`)**: Fresh bumps per stage; channel-potential button press (closed gripper); policy contact grasp in guarded `W_k` with wrong-cube gripper guard and hover-bounded open-gripper `pregrasp_lower`; confirmed lift (`z > 0.125 m`, 4-step steady finger width verified); collision-free placement (`>= 9.5 cm` from button) + release; final stop-button press.
- **Model Calls & Fallbacks**: 0 calls when clear; capped at `max_model_calls=4` (90 s timeout, 1 retry) via `AnswerSheet` + `FallbackLadder` (memory-preserving).
