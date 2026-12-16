# InsertPeg Fine Skill (COMPASS2-High)

Entry point: `plus_run.py --task InsertPeg` -> `tasks/insertpeg_plus.py:SPEC` (`build_plus`).

## Architecture

1. **Geometry-First RGB-D Scene Parsing (`parse_table_scene`)**:
   - Uses `plus_geo.detect()` on front + non-duplicate wrist RGB-D views (robot-masked) with raw 3D point clouds.
   - Selects a settled high-arm early video frame (`v_clear`) to avoid `t=0` mid-air spawn artifacts.
   - Measures box center, major axis, depth/width/top, and all pegs (center, canonical axis `A`/`B`, length, width, top, half-colors) directly from live RGB-D — zero hardcoded object counts, sizes, or hole positions.
   - Automatically de-merges touching/T-cluster pegs (`width > 38 mm`) using the conditioning-video grasp pose on static scenes.

2. **Conditioning-Video Kinematic Binding (`analyze_video_and_scene`)**:
   - Extracts grasp event, target peg, grasped end (`A`/`B`), grasp fraction, insertion travel direction (`ins_dir`), and insertion side (`S1`/`S2`) from the conditioning video EEF/gripper/depth stream.
   - Locates `t_vid_end` (last low peg-holding frame) before `t_lift_peak` to ignore trailing reset home frames and stationary holds; walks `t_ins_start` over the full low-altitude insertion slide; uses active-slide median TCP `+X` axis and ALWAYS enforces entry-side sign `(box_v0.center - p_entry) @ ins_dir > 0` (invariant to 180-deg Panda gripper symmetry and end-of-video retraction/lift).
   - Detects lighting anomalies, box shifts/rotations, peg shifts, and evidence anomalies (`evidence_check`).

3. **Proactive & Reactive High-Effort VLM Verification (`run_compile_vlm`, `_run_hole_vlm_fallback`)**:
   - Triggered proactively on clutter (`>= 4` pegs), lighting anomalies, scene shifts, or kinematic uncertainty, using `gpt-6.1-sol` at `effort="high"`.
   - Renders high-evidence sheets (`ip_exec_annotated.png`, `ip_video_grasp.png` with distinct-color `POST-LIFT` overlay, per-peg `A`/`B` crops, and side-by-side high-res `ZOOM BEFORE` vs `ZOOM POST-LIFT (EMPTY=PICKED)` peg-cluster panels, `ip_video_insert.png`, `ip_summary.txt`).
   - Applies field-scoped VLM overrides only to fields whose kinematic cue is genuinely uncertain (target peg, grasp end, or insertion side).
   - Reactive VLM grid fallback (`rebuild/`) locates the hole if geometric multi-view scanning fails.

4. **Seven-Stage Potential-Field Controller (`InsertPegField`)**:
   - `approach_grasp`: Open-gripper overhead alignment + close-range wrist peg refinement (`refine_peg_from_wrist`), followed by open pre-grasp lowering to `~0.76 * peg.top` (no mid-air close, no table tilt).
   - `grasp_peg`: Policy-owned (`pi0.5`) grasp closure inside tight `W_k` with wrong-end & distractor bumps, mid-air close refusal (`z > peg.top + 1 mm`), rolled/corner-grasp finger-width guard (`o.finger > finger_vid + 2.2 mm`), and immediate geometric `x_tip`/`z_ctr_loc` prior update from the wrist-refined peg & closure pose (essential when `tcp_sign=-1`).
   - `lift_calibrate`: Channel lift to `z = 0.225 m` + unbiased center-strip wrist-depth in-hand peg calibration (`calibrate_inhand_peg` for `tcp_sign=+1`).
   - `transit_to_peek`: Verified jump-free Panda IK yaw planning (`_plan_yaw_path` testing CW/CCW + simultaneous/translate-first/rotate-first + automatic 180-deg `tcp_sign=-1` fallback for the Panda `joint7` dead zone) + chunk-level IK jump guard (`_guard_chunk_ik`).
   - `scan_hole`: Multi-view wrist-depth scan of the vertical entry face with finger/peg masking and tilted-plane fitting (`along = a_face + face_slope * lat`), 3D through-hole floor plateau estimation (`z_bot`), zero `dyaw` skew on static boxes, and world-point re-projection when `box_moved=True`.
   - `align_pre_insert`: Exact rigid-body tip-to-hole mouth alignment with zero transient `pd_trim`.
   - `insert_search`: Smooth closed-loop insertion along the hole axis with 3-tier clearance-adaptive search:
     - Ultra-tight (`w_min < 21.8 mm`): every-point friction-free hop-and-tap `[hop, probe, probe]` on a `0.22 x 0.24 mm` Archimedean spiral (`Pass 0` up to `r <= 1.78 mm`) + interleaved `+-0.75..1.90 deg` yaw passes so sideways wall friction never bends the peg tip off-center.
     - Medium (`21.8 <= w_min < 26.5 mm`): fast `0.36 mm` continuous micro-glide with face-clearing un-wedge hops (`d_hop = min(d_rel - 3.5 mm, -2.5 mm)`).
     - Wide (`w_min >= 26.5 mm`): fast `0.90 mm` continuous micro-glide.
     - Dedicated in-hole binding recovery (`d_past in [4, 45] mm`): accumulated `base_yaw_off` + `+-0.35 mm` micro-dither + `+-0.55..1.70 deg` yaw relaxation.

5. **Premise Monitoring & Failure Recovery**:
   - `HoldingPegPremise` monitors continuous grasp retention and triggers mechanical re-grasp via `PremiseMonitor`.
   - `FailureCounter` tracks grasp/lift/insertion retries cleanly.
