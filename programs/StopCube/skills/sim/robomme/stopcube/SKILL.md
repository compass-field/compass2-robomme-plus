# StopCube Fine Skill (COMPASS2-High)

## Entry Point
- Registered in `sim/robomme/tasks/registry.py` (`tasks.stopcube_plus:SPEC`).
- Live Plus run: `plus_run.py --task StopCube --seed <seed> --revision <commit> --out <dir>`
- Offline stress/regression: `tools/fake_plus/fake_plus_sim.py <ep> <out> 600 --task StopCube [--inject '<json>']`

## Task & Observed RoboMME-Plus Patterns
The instruction asks the robot to press a tabletop button to stop a moving cube right as it reaches a flat circular target for the N-th time. Across the released Plus demonstrations:
- No conditioning video (`is_video_demo = False`).
- Longer sequences (up to 9th visit in demos; parser + VLM handle 1st..30th+ and non-canonical phrasings).
- Varied nonlinear motion: elongated ellipses with close near-misses on the return leg (~6.2 cm), small fast circles (period ~18 ticks, with early visits occurring during arm approach), and figure-8 trajectories with alternating speeds up to 0.65 m/s (3.25 cm/tick).
- Perceptual and geometric variations: target ring color changes (`ring_colors`, e.g., blue-white instead of purple-white), shrunken target ring radius (down to ~2.5 cm), and wide button placement across the table.

## Architecture
1. **Perception & Initial Compile (`t = 0`, 0 control steps spent):**
   - Geometry-first `plus_geo.detect` separates the button (two-tier base + raised cap), flat target ring (`top ~ 0.015 m`), and cube (`top ~ 0.031 m`).
   - Proactive high-effort VLM compile (`gpt-6.1-sol`, `effort="high"`, `timeout=110 s`, images sent inline) independently parses `visit_count` and binds `button_id`, `target_id`, `cube_id`, and `distractor_ids` from raw front RGB, numbered overlay, crops, and 3D measurements.
   - Exact button cap top-face localization eliminates oblique front-wall bias (~2–3 mm accuracy) and is refined closed-loop via wrist camera depth while hovering overhead.
2. **Per-Tick Cube Tracking & Visit Counting (`t >= 0`):**
   - Vectorized depth height-slicing above target top (`z > tgt_top + 0.35*(cube_top - tgt_top)`) prevents cube-target merging on every pass (0% merges), with RGB frame-difference fallback, occlusion coasting, and unbounded global re-acquisition.
   - Continuous segment-to-point distance with measured-radius adaptive hysteresis (`d_enter`, `d_exit`) counts visits from `t=0` (catching visits that occur during approach), rejects near-misses, and never skips fast passes.
   - 2D constant-curvature + damped-acceleration rollout predicts arrival over the calibrated 2.0-tick press lead from low closed-gripper hover (`z_ready = cap_top + 0.024 m`) and triggers on the single optimal integer control tick.
3. **Channel-Potential Stages (`field.py`, empty `W_k`):**
   - `approach_above` -> `descend_ready` -> `wait_ready` -> `press`, with fresh per-stage `Bump` lists, closed-gripper press kinematics, and closed-loop press stall micro-offset recovery.
4. **Premise Monitoring & High-Effort VLM Rebuild:**
   - `ButtonStillThere`, `TargetStillThere` (core + centroid shift check), and `CubeTracked` (`stale_after=12`) monitored via `PremiseMonitor` (`quiet=3, quiet_max=10, reserve=45, max_rebuilds=2`), backed by `AnswerSheet(effort="high", timeout=110, max_calls=6, max_seconds=360)`.

## Files
- `compile_prompt.md`, `compiled.schema.json`, `compile.json` (t=0 VLM compile)
- `rebuild/compile_prompt.md`, `rebuild/compiled.schema.json`, `rebuild/compile.json` (premise rebuild)
- `opts.json` (default runtime parameters)
