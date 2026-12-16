# ButtonUnmaskSwap Fine Skill (COMPASS2-High)

## Entry Point
- Runner: `plus_run.py --task ButtonUnmaskSwap --seed <seed> --revision <rev> --out <dir>`
- Registry entry: `sim/robomme/tasks/button_unmask_swap_plus.py:SPEC` (`robot="gripper"`, `skill="button_unmask_swap"`)
- Companion modules:
  - `sim/robomme/tasks/bus_tracker.py` (geometry-first multi-view perception & 20 Hz occlusion-aware tracker)
  - `sim/robomme/tasks/bus_vlm.py` (high-effort VLM binding & continuous-window occlusion disambiguation)

## Official Task & Observed Plus Patterns
- **Instruction:** Press both buttons on the table once before pickup (within the published early deadline before control step 180), then pick up the container(s) hiding the requested colored cubes in the specified order (putting down each non-final container before picking the next).
- **Observed Plus Patterns (across released training demos):**
  - Short initial unmasking window at episode start (`t=0..9`), followed by identical white containers covering the cubes (`t=10`), versus lift-and-drop unmasking (`t=0..64`) on original RoboMME.
  - Higher container density (8–11+ identical white containers, some rotated up to ~45° or parked behind the buttons at `x < -0.20 m`) and more color distractors (including orange/yellow/purple/black/white).
  - Tall moving occluder pillar standing between the front camera and workspace, occluding cubes at `t=0` and moving containers in front view; the overhead wrist camera sits behind the pillar and provides unoccluded views.
  - Simultaneous multi-container shuffling, accelerated container speed (2×), and continuous container motion throughout the episode on harder levels.

## Architecture
1. **Multi-View Perception & 20 Hz Tracker (`tasks/bus_tracker.py`):**
   - `t=0` front + wrist depth fusion (`plus_geo.detect_views`, overhead wrist preferred to defeat front-view tall-pillar occlusion) fits the table plane, locates both buttons (including a smaller-button fallback down to 22 cm² and top-6 mm circular cap depth refinement), detects exposed cubes, and detects shifted/tinted lighting via robot-white gain.
   - Unified covering detector handles both early-exposed (Plus) and lift-and-drop (original RoboMME) unmasking and adapts live to measured container height (`container_top`) and area (`expected_area_cm2`).
   - Per-step 20 Hz front + wrist container detector masks the robot from proprioception, removes the tall occluder, splits touching flush containers by measured median area, enforces physical separation NMS (`>= 5.0 cm`), protects tracked centroids against front-camera gripper occlusion, models the front-camera tall-occluder shadow cone, and runs constant-velocity + global Hungarian assignment with count conservation and genuine pillar-crossing logging (excluding robot-arm occlusions).
2. **High-Effort VLM Calls (`tasks/bus_vlm.py`, `effort="high"`, `timeout=110 s`, `max_calls=6`):**
   - Proactive unbiased `vlm_bind_initial_cubes` at `t=0` (overhead wrist + front + 4× zoomed crops, no heuristic color anchoring) whenever the scene has `>= 4` cubes, tall occluder, shifted lighting, evidence warnings, or ambiguous/duplicate colors.
   - Unbiased continuous-window `vlm_disambiguate_container` (up to 8 sequential frames from entry to exit with strict continuity guard—no jump-cuts, entry container circled on frame 1 only) triggered immediately after a target track exits a genuine pillar close-pass crossing (up to 2 calls), on target merge premise breaks, or after 2 failed grasps if prior track ambiguity existed.
3. **Field Stages (`field.py`):**
   - `btn_hover -> btn_down -> btn_up` (×2): one-shot channel-potential button presses with closed fingers, overhead wrist cap refinement, and height-adaptive push depth; completes both presses in ~100–116 steps (64–80 steps ahead of the 180-step deadline) and never re-presses after physical contact.
   - `observe`: high-altitude overhead wrist observation pose (`z = 0.39 m`) seeing all containers unoccluded behind the front tall occluder until containers settle or continuous motion is detected.
   - `approach -> grasp -> lift -> put_down -> put_open -> put_up` per requested target:
     - Velocity-led `approach` in continuous motion with fresh per-stage non-target bumps (vanishing below `transit_z = 0.22 m`) and pillar-adjacent clearance.
     - Policy-first `pi0.5` contact-rich `grasp` inside a tight guarded `W_k` (`z_max = table_z + container_top + 0.088 m`) with pre-occlusion static XY lock, open-gripper rim guard, and stable-finger grasp confirmation (`0.012 <= finger <= 0.0335 m`, covering 45°-rotated containers).
     - Guided field grasp fallback (`field_grasp_active`): engages cleanly only if `pi0.5` stalls/rejects for 26 steps (e.g., OOD rear workspace behind buttons at `x < -0.20 m`) or on retry for fast-moving / rear-workspace containers, tracking velocity-led XY all the way down to `container_top - 0.010 m` and closing smoothly.
     - Height-adaptive `lift` and collision-free `put_down` (with vertical-stall release) / `put_open` / `put_up`.
4. **Premises & Retries:**
   - `TargetTrackPremise` (`tasks/premises.py`) monitors track loss and non-arm-occluded merges with bounded holds and VLM rebuilds; `FailureCounter` (`tasks/plus_retry.py`) cycles horizontal retry offsets and re-perceives on ambiguity after 2 grasp failures.
