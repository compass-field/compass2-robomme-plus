# VideoPlaceOrder — COMPASS2-High Fine Skill

## Overview
Fine skill for RoboMME and RoboMME-Plus `VideoPlaceOrder`: watch the conditioning video, identify the requested colored cube and the requested ordinal target it was placed on, track that target through all subsequent swaps/motion (including simultaneous multi-pair swaps and arm-occluded swaps), pick up the requested cube, place it cleanly on the tracked target, release it, and retreat straight upward.

## Key Mechanisms (`sim/robomme/tasks/vpo_plus.py`)
1. **Two-Pass Geometry-First Perception (`plus_geo` + `FastDepthScene`):**
   - Pass 1 detects flat circular targets (`top 0.3..1.85 cm`, `area 22..85 cm²`), cubes, and distractor button fixtures purely from 3D depth without assuming target color.
   - Pass 2 slices at `h_min=0.022 m` with `expected_area=0.0018 m²` (excluding buttons) to cleanly separate touching 4 cm cubes even when 4–8 flat 50 cm² targets dominate scene median area.
   - Fuses front and wrist RGB-D views with white-balanced + relative chromaticity cube scoring and static + dynamic lighting anomaly detection (comparing `exec_t0` and mid-video frames).
2. **Target-Focused Conditioning-Video Solver (`<= 512` frames, `< 4.5 s`):**
   - Tracks every cube across all `(grasp, release)` intervals (filtering out empty-fist button presses using measured finger width `0.006..0.034 m` and target-drop radius `0.048 m`) so distractor cube placement sequences never corrupt target visit order.
   - Uses `exec_t0` stationary slots as canonical slots (robust even if `demo_t0` misses an occluded target), locates `(t_drop, s_drop)` for the requested cube and ordinal visit, and tracks ONLY that target forward through post-drop swap windows touching its current slot.
   - Resolves each swap window via joint `(t_start, t_end, lane_offset, sign)` optimization over two-lane arcs (with straight-line and 3-cycle support, back-to-back zero-bridge / valley window splitting, static button/cube-skirt filtering in `obs_to_pred`, and occluded-slot inference), plus a continuous blob-tracker fallback if resting slots shift.
3. **High-Effort Uncertainty Principle (`AnswerSheet`, `effort="high"`, `timeout=110s`, `max_calls=6`):**
   - Proactively invokes unbiased high-effort VLM verification (no `geo_colour_hint`, `mark_keys=False`) on static/dynamic lighting anomalies, unseen cube colors, low color margins, front/wrist disagreement, `> 3` cubes, or any genuinely uncertain/occluded/coarse post-drop swap window touching the tracked target (`margin < 0.022`, high residual with low margin, occluded focus, or coarse 4+ slot swap).
4. **6-Stage Potential-Field Controller (`field.py`) & Live Premises (`premises.py`):**
   - `pick` (policy-owned grasp closure inside `W_0` with policy-native prompt, clearance-scaled non-target `Bump`s, genuine-stall open pre-position guard with fallback prompt rotation after severe stalls) -> `lift_cube` -> `transport_place` -> `lower_place` -> `release_dwell` -> `retreat_up`.
   - Live premises `TargetCubePresent` (2-hit depth debounce, `other_cubes`-safe resolution) and `TargetSlotStationary` (slot-vacancy + static-filtered multi-pair swap resolution + continuous fallback) monitor cube and target state during execution; `FailureCounter` handles empty grasps and mid-transit slips with safe re-perception and VLM re-verification.
