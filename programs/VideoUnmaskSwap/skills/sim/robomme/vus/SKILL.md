---
name: vus
description: COMPASS2-High fine skill for RoboMME-Plus VideoUnmaskSwap (multi-view fused depth tracking, overhead OBB yaw/TCP calibration, high-effort VLM binding/verification, guarded staged potential field).
---

# VideoUnmaskSwap Fine Skill (`vus`)

## Task & Plus Patterns
`VideoUnmaskSwap` reveals colored cubes (briefly unmasked via spawn-then-cover or lift-and-drop), covers them with identical containers, and moves/swaps the containers simultaneously — continuing into early execution (~61+ steps) while the arm starts at a high vantage pose (`z ≈ 0.52 m`). Scenes scale up to 7–10+ containers with distractor colors (`orange`, `yellow`, `purple`, `white`, `black`), multi-pick & plural instructions (`"all containers hiding <color> cubes"`), gray-tinted containers, harsh lighting/tints, and tall static occluding pillars (`z ≈ 0.30 m`) that can completely occlude target cubes in the front camera.

## Architecture
- **Multi-view perception (`tasks/vus_perception.py`)**:
  - `plus_episode.write_layout_dump` exports `demo_wrist.npz` alongside `demo.npz` so both front and wrist RGB-D/extrinsics are available across the full conditioning video without extra RPCs.
  - `find_unmask_and_cover` detects both Plus spawn-then-cover and original RoboMME lift-and-drop (plus staggered unmasks), fusing front + wrist views (`plus_geo`) to capture cubes hidden behind tall pillars in front view, and dynamically measures `table_z`, `cont_top`, footprint area, and tall static occluders (`h_hi = 0.135 m`).
  - `ContainerTracker` projects fused front + wrist depth onto a 4 mm tabletop height grid with tall-pillar and low-robot masking, prediction-guided blob splitting, count-conserving Hungarian assignment, damped constant velocity, and physical non-overlap repulsion (`>= 0.052 m`). Tracking runs seamlessly from the cover frame through the conditioning video (`<= 512` sampled frames) and continuously through early execution until containers settle (rolling 8-step displacement window).
  - `fit_top_face_obb` fits the exact flat top-face minimum-area OBB from overhead wrist depth at settle, calibrating Panda TCP center (`-8 mm X, -2 mm Y`) and aligning `home_quat` yaw to the target container (<1 mm, <1.6 deg vs expert).
- **High-effort VLM verification (`effort="high"`, `timeout=110s`, `max_calls=6`)**:
  - **Proactive initial unmask binding (`verify_unmask_binding_vlm`)**: Unbiased prompt (no heuristic anchoring) with annotated front + wrist unmask frames and 4x zoomed crops of every cube. Triggered proactively on cluttered scenes (`n >= 5`), tall occluders, non-RGB colors, lighting/white-balance anomalies, or uncertain instruction parses. Enforces singular-group white-balanced hue tie-breaking when `pick_all=False`.
  - **Zoomed local event-window verification (`verify_tracking_window_vlm`)**: Triggered ONLY when a target track actually suffers multi-frame occlusion/dropout (`max_unseen >= 3`), rendering a 2.5x zoomed overhead wrist 6-frame strip with radially-separated local candidate callouts (never overriding clean `unseen == 0` continuous 3D tracks).
  - Degrades safely via `FallbackLadder` (`needs_memory=True`) when the broker is unavailable.
- **Field stages & premises (`tasks/vus_plus.py`)**:
  - Pure `field.py` channel-potential stages (`wait_settle`, `approach`, `pregrasp_lower`, `grasp`, `lift`, `putdown_descend`, `putdown_release`, `retreat`, `reposition`), `table_z`-invariant heights, fresh per-stage non-target `Bump`s (other containers + tall pillars), and dynamic tall-pillar `transit_z` clearance.
  - Contact grasping belongs exclusively to `pi0.5` inside a tight guarded `Workspace` (`radius=0.040 m`, `guard=0.32`), with rim-level open-gripper hover assist (`pregrasp_lower`), stepped-container finger confirmation (`0.008 < f < 0.033`, `z_rel >= max(0.042, ctop - 0.032)`) + immediate active-lift confirmation, bare-cube grasp rejection (`z_rel < z_min_bin`), `FailureCounter` retries, and live overhead depth re-perception (`_refit_target_obb`) on `reposition`.
  - `PremiseMonitor` monitors `ContainersSettledPremise` (using arm-shadow-immune `count_unobstructed_bg_moves` after settle so arm shadows never cause false breaks while genuine mid-episode reshuffles re-enter `wait_settle`) and `TargetPresentPremise`.
