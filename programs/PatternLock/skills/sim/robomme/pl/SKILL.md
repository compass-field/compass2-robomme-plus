# PatternLock Fine Skill (`pl`)

## Entry Point & Registration

- **CLI entry point:** `plus_run.py --task PatternLock ...`
- **Registry entry:** `sim/robomme/tasks/registry.py` (`"PatternLock": ("tasks.pl_plus", "SPEC")`)
- **Implementation:** `sim/robomme/tasks/pl_plus.py` (`SPEC`, `build_plus`, `PatternLockField`, `StickKinematics`, `StickCalib`, `GridModel`)
- **Robot runtime:** `robot="tool"` (`tool_runtime.py` + `StickKinematics` hand-local TCP calibration + `choose_best_draw_yaw`)
- **Offline injector:** `sim/robomme/tools/pl/inject.py:make`

## Official Task Goal & Plus Shift Patterns

- **Official goal:** Reproduce the demonstrated unlock pattern on the table-mounted grid of target discs by guiding the stick tip sequentially onto every demonstrated target node in order, keeping the stick held upright at drawing height (`z_tip < 0.10 m`) without stopping on wrong targets or pausing too long.
- **Plus generalization shifts observed in training demos (handled as general physical/geometric mechanisms, never scene constants):**
  1. **Arbitrary 3D stick attachment geometry:** Both stick length `L` and 3D tilt angle relative to `panda_hand` vary across episodes (`0°` to `30°+` tilt, `4–10+ cm` length), while the task requires the *actual stick axis* to be held vertical (`R_hand @ u_stick_h = [0, 0, -1]`) at `z_tip ≈ 0.068–0.070 m`.
  2. **Demo-to-execution grid similarity transform:** The grid changes scale, 2D translation, and in-plane yaw between the demonstration and execution (and may vary in grid size `R×C`, disc scale, or table texture such as grey `table_steel`).
  3. **High home reset in Plus:** Both demo and execution start at Panda home (`z_eef ≈ 0.47 m`) rather than original RoboMME's low pre-aligned node-0 start (`z ≈ 0.07 m`).
  4. **Complex non-adjacent patterns:** Multi-cell jumps pass swiftly over intermediate discs without pausing; only true vertices dwell and trigger red highlights.
  5. **Conditioning video edge case:** Live Plus `frames()` appends a trailing copy of the execution reset frame (with the shifted execution grid); trailing reset-copy / home-jump frames are stripped before grid fitting and pattern decoding.

## Architecture: Perception, Calibration, Decoding & Control

### 1. 3D Depth-Based Grid Fit (`fit_grid_from_depths`)
- Back-projects `front_depth` into world coordinates using camera intrinsics/extrinsics, segments raised discs above the local table plane (`h ∈ (0.0042, 0.045) m`, fallback `h > 0.0028 m` if `< 9` blobs), prunes gap-separated noise blobs, fits a 2D rotated orthogonal lattice `(R, C, origin, u_r, u_c)` with contiguous-core row/column selection, and anchors occluded border rows against `ref_grid` or the initial robot tip XY.
- Supports arbitrary grid dimensions (`3×3` through `6×6+`), arbitrary rotations (`±45°`), scale shifts, and 1–3 missing/occluded discs.

### 2. Zero-Step 3D Stick Calibration + Passive Front Refinement (`StickCalib`)
- **Step 0 (`wrist_depth`):** Extracts stick surface points in `panda_hand` local frame and runs Huber/soft-L1 3D cylinder-surface least-squares (`fit_stick_cylinder`) to recover `u_stick_h`, `L_stick`, and confidence (`0.18°–0.96°` accuracy in 0 steps).
- **Two-level `calib_probe` fallback:** If the wrist camera sees too few points (e.g. stick tilted away from wrist view), descends first to `z_hand = 0.280 m`, then `0.245 m` if needed, fusing `front_depth` + any partial `wrist_depth` points while keeping even a 15 cm stick safely above `z = 0.10 m`.
- **Passive length refinement:** During `align_high` and `descend_0`, accumulates `front_depth` stick points to refine `L_stick` when the tip was clipped at the edge of the wrist FOV (improving length accuracy to `< 2 mm`).
- **Hand-local kinematics (`StickKinematics`) & yaw optimization (`choose_best_draw_yaw`):** Calibrates a hand-local offset on `panda_v3.urdf` (`0.00 mm` tilted FK error) and selects the best vertical-axis hand yaw over `[0°, ±180°]` to avoid Panda `joint6` limits across all 360° stick azimuths.

### 3. Multi-Evidence Pattern Decoder + High-Effort VLM Verification (`decode_demo_pattern`)
- **Independent evidence stream A (Visual red-highlight tracker):** Measures per-disc redness delta `Δ(R - max(G,B))` relative to the clean base frame across the trimmed conditioning video, with luminance-scaled thresholds and runaway false-positive guard.
- **Independent evidence stream B (3D kinematic dwell tracker):** Projects the calibrated stick tip onto the fitted DEMO grid and separates true vertices (dwell with `med_v < 2.2 mm/tick`) from fast pass-through crossings (`v >= 3.5 mm/tick`).
- **Evidence self-checks & VLM triggers (`effort="high"`, `timeout=110s`, max 1 compile call):**
  - Triggers VLM whenever: `seq_red` and `seq_kin` disagree, either signal is weak/short/runaway, lighting is unusual (dim/monochrome), or the pattern contains non-adjacent jumps (`has_jumps`).
  - Renders a compact annotated grid map (`grid_map.png`) plus an up-to-25-tile (`4×4` or `5×5`) chronological contact sheet (`events_sheet.png`) with dense frame backfill even when heuristic signals fail completely.
  - **2-of-3 consensus arbitration:** Trusts VLM when `seq_red != seq_kin`, or when `seq_vlm` agrees with either `seq_red` or `seq_kin`; preserves `seq_red == seq_kin` against single-stream VLM hallucination unless `red` is weak/runaway.

### 4. Stages, Premises, Live Red Feedback & Fallbacks
- **Stages:**
  1. `calib_probe` (conditional, `<= 55` steps): two-level front-depth stick capture if wrist `t=0` lacked confidence.
  2. `align_high` (`~35–75` steps, Plus high-start only): rotate `R_draw` to make stick vertical while moving safely above node 0 (`z_tip ≈ 0.20 m`) and passively refining `L_stick`.
  3. `descend_0` (`~30–40` steps): lower stick tip vertically to drawing height (`z_tip ≈ 0.068–0.070 m`) onto node 0.
  4. `draw` (`idx = 0 .. N-1`): adaptive-speed straight-line interpolation (`0.0055–0.0090 m/step`, slowing to `0.0025 m/step` near target) keeping stick vertical and palm clear of table (`>= 15 mm`).
     - **Live red confirmation:** Watches target disc pixels in `front_rgb` with adaptive thresholds scaled from `demo_max_red` (`red_reliable = (demo_max_red >= 35.0)`, independent of table color/saturation). Advances immediately on confirmed red; runs bounded XY/Z micro-search (`±6–9 mm`, `-15 mm Z`) after 12–14 dwell steps if red has not appeared, and learns running `xy_bias` across subsequent nodes.
  5. `finish_hold`: holds final target cleanly until simulator termination.
- **Premises (`PremiseMonitor`):**
  - `StickVerticalPremise`: checks stick verticality error every tick during drawing (`< 8°` tolerance) and forces orientation restore on violation.
  - `GridStaticPremise`: re-checks execution grid discs every 15 steps (when unobscured) and refits `exec_grid` mechanically (`0` model calls) if the grid shifts `>= 12 mm`.
- **Policy fallback:** If `build_plus` fails fatally, `plus_episode.py` falls back cleanly to the base policy (`pi0.5`).

## Skill Files

- `skills/sim/robomme/pl/SKILL.md` — This specification document.
- `skills/sim/robomme/pl/compile_prompt.md` — High-effort VLM prompt for pattern verification from annotated grid map + chronological event contact sheet.
- `skills/sim/robomme/pl/compiled.schema.json` — Strict JSON output schema (`nodes`, `confident`, `reason`).
- `skills/sim/robomme/pl/compile.json` — Model call config (`effort: "high"`, `max_calls: 1`, `timeout: 110`).
- `skills/sim/robomme/pl/rebuild/` — Rebuild prompt/schema/config stubs.
- `skills/sim/robomme/pl/opts.json` — Default skill options (`reserve_steps: 80`, `vlm_enabled: true`).
