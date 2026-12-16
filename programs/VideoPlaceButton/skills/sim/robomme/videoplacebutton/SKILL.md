---
name: videoplacebutton
description: COMPASS2-High fine skill for RoboMME-Plus VideoPlaceButton.
---
# VideoPlaceButton Fine Skill (COMPASS2-High)

Solves RoboMME-Plus `VideoPlaceButton` from public RGB-D observations, camera calibration, proprioception, and natural-language instructions (zero simulator ground truth).

## Architecture
1. **Two-Height-Band Geometry-First Perception (`tasks/vpb_perception.py` on `tasks/plus_geo.py`):**
   - Low band (`h_min=0.004`, multi-frame consensus + wrist fusion) detects flat target rings (`top < 0.018`, `area >= 0.0020`), invariant to `ring_colors` and lighting.
   - High band (`h_min=0.014`) separates cubes (`0.024 <= top <= 0.068`) and the achromatic button (`top <= 0.0375`, `area > 0.0038`), with button-filtered touching-cube splitting (`expected_area=0.0019`, `solidity=0.95`).
   - Neighbor-aware flat-face yaw estimation (`estimate_cube_yaw`, tight `0.029 m` radius + Voronoi neighbor exclusion + orthogonal jaw clearance selection) aligns the gripper jaws to flat faces without colliding with adjacent cubes or the button.
2. **Stride-Invariant Event Extraction & Pure-Depth Swap Tracking:**
   - Detects button presses (closed-fist `finger < 0.010 & z < 0.085` primary criterion) and multi-cube pick-and-place transports across 1x–6x video subsampling.
   - Tracks the target slot through continuous post-placement swaps (including simultaneous 4-slot swaps and arm-occluded swaps) using pure depth-mean (`z_mean`) slot vacancy detection (invariant to `wood_rings`, distinct ring colors, dim/bright/tinted/spot lighting), cube-occupied slot pinning, and a Dual Solver (parametric two-lane matcher + general CV tracker).
3. **Proactive High-Effort VLM Verification (`tasks/answer_sheet.py`, `effort="high"`, `timeout=110 s`, `max_calls=6`):**
   - `vpb_cube`: triggered on cube color ambiguity or anomalous lighting.
   - `vpb_event`: proactively triggered on multi-cube / multi-placement videos, complex scenes (`>= 5` slots), or ambiguous/paraphrased instructions using a chronological annotated event sheet.
   - `vpb_swap`: triggered on 4-slot / arm-occluded / low-margin swap windows and proactively on the final affecting swap when `stride >= 3.5`, using 8 dense local frames spanning entry to exit (`mark_keys=False`) with clean post-override re-tracking.
4. **Staged Potential-Field Execution & Live Premise Monitor (`tasks/videoplacebutton_plus.py` on `field.py`):**
   - Stages: `approach_cube` (flat-face yaw pre-alignment) -> `pick_cube` (frozen `pi0.5` grasp inside non-target-guarded `W_k`, strict low-z stable-width confirmation, retry yaw alternation + re-localization) -> `lift_cube` -> `transport_over_target` (no-twist gentle transport) -> `descend_place` -> `release_cube` -> `retreat`.
   - Live `TargetSlotStillThere` `PremiseMonitor` stays active through high-z `descend_place` (`z > 0.060`), holds at safe altitude during live execution swaps until all unoccluded slots settle, and resolves via dual-solver tracker or High-Effort VLM live rebuild.
