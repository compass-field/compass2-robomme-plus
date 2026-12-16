# RouteStick Fine Skill (COMPASS2-High)

## Purpose
Executes RoboMME and RoboMME-Plus **RouteStick**: watch a conditioning video demonstrating a continuous stick-drawn route between 5 collinear targets (`T0..T4`) circling 4 vertical obstacle boards (`B0..B3`), then reproduce the exact topological path in the execution scene under layout shifts/rotations/scaling, altered stick lengths, taller or dynamically moving boards, `longer_activation` target dwell requirements, and visual/depth perturbations.

## Entrypoint & Files
- Task module: `sim/robomme/tasks/route_stick_plus.py` (registered in `sim/robomme/tasks/registry.py` as `RouteStick`).
- Framework extensions (backward-compatible):
  - `sim/robomme/runtime.py`: optional synchronized `quats` in `cartesian_to_joint` (with elbow-flip `max |dq| > 0.65 rad` guard) and `run_episode`.
  - `sim/robomme/model_call.py`: honors optional `effort` and `timeout` fields in `compile.json`.
- Skill prompts & config: `skills/sim/robomme/route_stick/{compile_prompt.md,compiled.schema.json,compile.json,opts.json}` and `rebuild/{compile_prompt.md,compiled.schema.json,compile.json}`.

## Architecture
1. **Geometry-First Perception & Collinear Lattice Fit (`fit_route_layout`)**:
   - Uses `tasks/plus_geo.py` table-plane estimation and full Panda FK robot masking to detect boards (`0.05-0.25 m` above table) and target disks (`<= 0.045 m`), fusing front and wrist RGB-D views to recover front-occluded targets.
   - Fits a 9-slot equally spaced collinear lattice (`T0, B0, T1, B1, T2, B2, T3, B3, T4`) with RANSAC outlier rejection against off-line distractors and median consensus board-height filtering.
   - Aligns execution `T0..T4` indexing to the conditioning video layout using direction and board-color sequence correspondence.
2. **Runtime Tool Geometry (`measure_stick_geometry`)**:
   - Measures physical stick tip height from reset wrist depth (`dL = z_min - (tcp_z + 0.001)`).
   - Computes drawing height `z_draw` inside the valid drawing ceiling (`clip(0.0750 - dL, 0.012, 0.068)` for shortened sticks; `clip(0.0680 - dL, 0.068, 0.132)` for elongated sticks), `need_yaw_avoid` when `panda_hand` bottom (`z_draw + 0.100`) falls near/below board tops, and tall-board-clearing `z_lift`.
3. **Topological Video Route Extraction (`parse_video_route`)**:
   - Tracks target visits and signed lateral offsets (`cross(t_to - t_from, p - t_from) / L`) across conditioning-video frames (`<= 512` frames) with FK fallback and front-RGB red-highlight cross-checking; stores exact `apex_frame` per hop.
4. **Proactive High-Effort VLM Verification (`effort="high"`, `timeout=110 s`, cap `6` calls)**:
   - Renders `layout_compare.png` (2x2 video/exec front + wrist) and `route_evidence.png` (start + exact hop-apex frames for every hop + end, unbiased labels) plus `route_summary.txt`.
   - Proactively invoked on layout shifts/rotations/scales, non-default sticks, tall boards, occlusion, or evidence self-check warnings (`tasks/evidence_check.py`), rescuing silent 180-degree ordering reversals and stick-class mismatches.
5. **Channel-Potential Stages, Yaw-Avoidance & Closed-Loop Safeguards (`RouteStickField`)**:
   - **Exact curve-tangent-normal yaw**: `nrm = -cos(phi)*lat_amp*e_f + sin(phi)*half_L*n_out` keeps `panda_hand` strictly tangent to elliptical arcs and parallel to adjacent boards (`~1.5 deg` error vs expert).
   - **Joint-7 unwinding `lift_turn`**: when consecutive arcs flip yaw by `> 26 deg`, lifts vertically over the current target to `z_lift`, rotates in the direction unwinding `joint7` toward `+0.785 rad`, and lowers to `z_draw` (`dz < 0.005 m`) before XY motion.
   - **Closed-loop table-level red-target dwell (`detect_wrist_red_and_trail`)**: scale-invariant red detector gated by wrist-depth table plane (`wd >= table_d - 0.032 m`, rejecting red vertical boards) confirms target activation before departing or lifting (5 steps on instant activation, 13-15 steps on `longer_activation`, up to 42 steps for unseen delays).
   - **Closed-loop annular white-trail verification**: after moving `2.9-4.0 cm` off `T_start` on hop 0, verifies white trail beads outside the red target disk and steps `z_draw` down `-4 mm` in-place if missing.
   - **Dynamic Moving-Board Tracker & `BoardClearancePremise`**: tracks active board top-face color/depth with anisotropic gating (`|du| <= 0.055 m`, `|dv| <= 0.16 m`), yields dynamically while board blocks corridor, and triggers premise rebuild (`widen_arc` with IK-reachability check or `proceed`) if blocked `>= 95` steps.
