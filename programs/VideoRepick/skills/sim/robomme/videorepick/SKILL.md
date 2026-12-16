---
name: videorepick
description: COMPASS2-High fine skill for RoboMME-Plus VideoRepick (multi-view geometry tracking, high-effort VLM binding & event tracing, pure potential-field multi-cycle repicking and button pressing).
---

# VideoRepick Fine Skill (`tasks/videorepick_plus.py`)

## Overview
Solves `VideoRepick` across both Original RoboMME and RoboMME-Plus (varying object counts, unseen shapes/colors, continuous simultaneous multi-object motion up to 512 sampled conditioning frames, moving light patches, tall front-camera occluders, rolling/shifted objects after put-down, and arbitrary repeat counts).

## Architecture
1. **Multi-View Geometry-First Perception (`fit_scene_geometry`, `fast_detect_view`, `merge_front_wrist_dets`):**
   - Fits the table plane, static button `(bx, by, top, radius)`, tall static occluders (`top >= 0.095m`), and runtime movable object area/height from front + wrist RGB-D (`plus_geo`).
   - Fuses wrist (overhead, sees behind front-camera occluders) and front (wide table edges) detections across all conditioning video frames using above-table capsule masking (~15x speedup, bit-exact on object pixels) and area-based splitting for touching blobs.
2. **Global Multi-Object Tracker (`track_video_objects`):**
   - Extracts demo grasp, max-lift (`i_lifted`), release, and post-drop clear frames from proprioception.
   - Initializes all tracks on the cleanest post-release frame prioritizing target visibility near `release_xy`, then runs global Hungarian constant-velocity tracking through execution reset (`exec0`) with adaptive `dt` scaling and risky-event logging (`close_pass`, `dropout`, `low_margin`).
3. **High-Effort VLM Verification & Disambiguation (`VRVLMVerifier`, `effort="high"`, `max_calls=6`, `timeout=110s`):**
   - **Proactive initial binding + repeat count:** unbiased high-effort VLM inspects dense grasp/drop frames from the best unobstructed camera (auto-switches to wrist when front is occluded). Disagreements with EEF binding are resolved via the independent **table-absence physical invariant at `i_lifted`** (the picked object physically vanishes from the table depth map while held aloft).
   - **Event-localized dense-window tracing:** on any `close_pass` / `dropout` / `low_margin` event, sends 8-10 zoomed consecutive frames spanning `[i_enter - 3 .. i_exit + 3]` (green circle on entry, numbered local candidates on exit, no tracker hint) and propagates any corrected track ID forward to `exec0`.
   - **Reactive runtime rebuild:** re-identifies dropped or shifted targets on premise breaks (`TargetStillPresent`) or repeated grasp timeouts (`FailureCounter`), bounded during pick retries to prevent distractor jumps.
4. **Pure `field.py` Stage Machine (`VideoRepickField`):**
   - Fresh per-stage `Bump` lists for every distractor, button (protected during pick/drop), and tall occluder (tight clearance bump).
   - Cycles `0 .. num_repeats - 1`: `approach` (low `obj_top + 32mm` framing keeps nearby buttons out of wrist FOV) -> `pick` (`pi0.5`-owned grasp closure inside progressively tightened `Workspace.z_max`, hover rescue pre-positioning, misaligned-closure gripper guard) -> `lift` (verifies `finger >= 1.5mm`, rejects empty air grasps) -> `lower` -> `release` -> `retract` (post-drop target re-localization).
   - Final `button_approach` (closed gripper `-1.0`, overhead wrist refinement) -> `button_press` (vertical press with bounded rim-stall spiral search).
