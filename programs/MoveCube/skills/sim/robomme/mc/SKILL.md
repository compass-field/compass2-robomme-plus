# MoveCube — COMPASS2-High Fine Skill

## Overview
COMPASS2-High fine skill for RoboMME and RoboMME-Plus `MoveCube` ("Watch the video carefully, then move the cube to the target in the same manner shown in the video").

Handles both:
- **Original RoboMME** (3 methods: `grasp_putdown`, `gripper_push`, `peg_push`), and
- **RoboMME-Plus** (5 methods: `hook`, `poke`, `scoop`, `ball`, `cue`, including 2-trial automatic-reset physics calibration for `ball` and `cue`).

## Architecture
1. **Multi-view Geometry-First Perception (`tasks/mc_perception.py`):**
   - Fuses front and top-down wrist RGB-D views with mild per-channel tabletop white-balance and robot-base exclusion.
   - Detects the inclined ramp via 5 mm upper-envelope grid + IRLS plane fitting (color-independent).
   - Detects the elevated cue grip (`z > 0.078 m`, strictly outside ramp footprint), parked shaft ray, and pivot collar (`z ∈ [0.036, 0.058 m]`).
   - Detects handheld tool handles (`hook`, `poke`, `scoop`, `orig_peg`) via relative teal + geometry-first elevated rectangular handle union (`z > 0.0195 m`), traces shafts/heads with gap bridging, and refines grasp centers using top-down wrist depth points.
   - Fast live front-camera cube tracker (`track_cube_live`) and wrist-view scoop-load confirmation (`check_cube_in_scoop_wrist`).
2. **Conditioning Video Analysis & High-Effort VLM Verification (`tasks/mc_video.py`):**
   - Extracts kinematics (`z_close`, `f_held`, `t_open`, `max_pitch`, `peak_speed`, `cube_max_z`, TCP-to-cube pull/push alignment) and demo physics priors (`dist_demo_ct`, `h_drop_demo`, `v_demo_peak`).
   - Proactively invokes `gpt-6.1-sol` at `effort="high"` (`timeout=110 s`, inline images, neutral prompt) on annotated front+wrist reset images and an 8-frame conditioning video sheet to independently verify method classification and execution tool-handle binding.
3. **Unified Potential-Field & Closed-Loop Controllers (`tasks/mc_field.py`):**
   - Policy-active `W_k` stages with fresh per-stage `Bump` obstacles for original cube/peg grasping and placement, plus joint7-safe orientation selection (`Stage.quat` / `pick_joint7_safe_yaw`).
   - Channel-potential stages and closed-loop controllers for all 5 Plus methods:
     - `hook`: IK + ramp-clearance yaw search, U-cradle placement behind cube, closed-loop pull.
     - `poke`: IK + ramp-clearance angled push, closed-loop lateral visual servoing with automatic backup & re-centering.
     - `scoop`: ramp-uphill loading with nose-down pitch (`+0.13 -> +0.18 rad`), wrist+front lift verification with retries, level carry, pitched dump (`+0.35 rad`).
     - `ball` (2 trials): oblique billiard steering + demo-calibrated drop height on Trial 1; automatic Trial 2 reset detection and empirical ratio + lateral deflection recalibration.
     - `cue` (2 trials): circular pivot-arc aiming + demo-calibrated fast linear strike on Trial 1; automatic Trial 2 reset detection and `sqrt(dist_goal / d_actual)` speed + aim-bias recalibration.
4. **Premises & Fallbacks (`tasks/premises.py`, `tasks/plus_retry.py`, `tasks/safe_field.py`):**
   - `CubePresentPremise` and `ToolHeldPremise` with fast mechanical re-perception / re-grasp recovery and `SafeField` outer safety net.
