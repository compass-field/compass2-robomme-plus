# BinFill fine skill (COMPASS2-High)

## Entry Point & Registry
- Runner: `sim/robomme/plus_run.py --task BinFill --seed <seed> --revision <commit> --out <out_dir>`
- Registry entry: `sim/robomme/tasks/registry.py` (`"tasks.binfill_plus"`) -> `tasks.binfill_plus:SPEC`
- Implementation:
  - `sim/robomme/tasks/binfill_perception.py`: geometry-first scene fitting (table plane, raised conveyor belt detection, hollow-cavity bin & stepped-cap button localization, belt-plane-subtracted cube detection, white-balanced dim-safe 7-color HSV classification, multi-frame moving-cube tracker with global velocity estimator, wrist held-cube color verification, and wrist top-down fixture refinement).
  - `sim/robomme/tasks/binfill_plus.py`: `BinFillField`, premises, high-effort VLM verification/fallbacks, stage machine, and `build_plus(ctx)`.
  - `sim/robomme/tools/binfill/`: `analyze_demos.py`, `dissect_physics.py`, `test_plus_demos.py` (Gate A), `test_vlm_offline.py` (M4), `inject.py` (Gate B adversarial injector), `stress_v1.txt`.

## Official Task & Observed Plus Patterns
- **Goal**: Put the specified counts of target-color cubes into the bin, then press the stop button.
- **No conditioning video** (`video_len = 0`).
- **Two scene topologies**:
  1. **Table-only** (original RoboMME & Plus easy): cubes sit on the table (`z_table ~ 0.0015 m`), optionally spawning dynamically over steps 50–250, under normal or dim/tinted lighting (`light_dim`).
  2. **Moving conveyor belt** (Plus medium & hard): a large flat raised striped belt (`z_belt ~ 0.016 m`, `area ~ 2000 cm^2`) carries cubes continuously at constant velocity (`~0.05–0.065 m/s`, measured online without hardcoding direction or speed) amid dense 7-color distractors (`red, orange, yellow, green, cyan, blue, purple`). Target colors can be scarce; color order is flexible. Bin and button sit behind the belt near the robot base.
- **Irreversible rules**: cubes dropped into the bin vanish (internal count tracking is mandatory); dropping a wrong-color cube or pressing the button early/with wrong counts fails immediately.

## Architecture
- **Perception (`binfill_perception.py`)**:
  - Robot-masked depth back-projection; belt slab detected by dominant flat height peak (`|z - z_pk| < 5 mm` + opening) without bridging nearby fixtures.
  - Cubes detected above local support surface (`z_belt` inside belt, `z_table` outside) on a **6 mm 8-connected XY grid** matching the front camera's back-row pixel pitch so far-row rotated cubes stay single unfragmented components without X-centroid bias; touching blobs split via erosion-watershed / SVD.
  - Cube top-face orientation estimated in `[-pi/4, +pi/4)` via minimum-area bounding box (`estimate_square_yaw`) with `yaw_valid` guard (`top_pts >= 16, area >= 11 cm^2`) and circular modulo-`pi/2` track smoothing (`best_yaw`).
  - Bin and button separated by 3D cavity signature (`z_rim - z_in > 0` hollow dark cavity vs `< 0` solid raised cap) using top-rim midpoint and top-down wrist refinement (`2–6 mm`).
- **Stages (`binfill_plus.py` + `field.py`)**:
  - `WAIT`: unobstructed ready hover pose (upstream of belt on moving scenes) via channel-potential `correction_path`; VLM color rescue if stuck waiting while cubes are present.
  - `APPROACH`: channel-potential `correction_path` (empty `W_k`, open gripper) moving to static target or predictive moving-belt intercept (`p_now + v * lead_steps`, `lead` rotating `8.5 -> 10.0 -> 7.0` steps, `z_aim = z_top + 0.026 m`), aligning `episode.home_quat` yaw to `target_yaw` so rotated cubes appear axis-aligned to `pi0.5`, dynamically replanning every 4 steps on moving scenes with clipped non-target bumps.
  - `GRASP`: frozen `pi0.5` has **100% control of contact grasp closure** inside tight `Workspace W_k` (tight `z_max` rejects upward bailouts; fresh non-target bumps protect bin & button; active descents are never interrupted; fast abort on repeated upward bailouts or missed moving-belt descents; bounded open-gripper hover rescue).
  - `LIFT_VERIFY`: channel-potential lift (`gripper = -1`, restoring `orig_home_quat`) with slip detection and tightened **wrist held-cube color verification** (`v in [0.78..0.99], u in [0.36..0.64]`, `>= 3` elevated votes, plus high-effort VLM on low margin/tinted/unknown). Wrong-color grasps are diverted to `REJECT_MOVE` / `REJECT_DROP` far from bin & button instead of poisoning the bin.
  - `TRANSPORT_BIN` / `DROP_BIN`: channel-potential transport (`gripper = -1`) with button bump -> low anti-bounce drop (`z_drop = clip(table_z + bin_top + 0.120, 0.155, 0.188)`, `d_bin < 0.014 m`) -> wrist bin refinement -> increment `in_bin[color]`.
  - `BUTTON_APPROACH` / `BUTTON_CLOSE` / `BUTTON_PRESS`: entered only when `in_bin == target_counts`; wrist refines button cap center -> closes gripper above cap -> vertical press stroke with wrist re-refinement and bounded local-offset recovery on non-contact misses.
- **Premises (`tasks/premises.py`)**: `FixtureLocatedPremise` (bin & button present and separated, step-1 refresh) and `TargetTrackPremise` (active track alive and reachable before belt exit).
- **High-Effort VLM Triggers (`effort="high"`, `max_calls=6`, `max_seconds=420`, `timeout=110 s`)**:
  1. Unusual instruction phrasing / unmatched color-clause / quantifier fallback (`_vlm_parse_instruction`).
  2. Reset fixture disambiguation if bin/button missing or ambiguous (`AnswerSheet`).
  3. Deadlock color rescue in `WAIT` if cubes are visible under heavy tint/unseen shade (`AnswerSheet`).
  4. Held-cube wrist verification before irreversible bin drop when wrist HSV is uncertain/low-margin/disagrees under tint (`_vlm_verify_held_cube`).
- **Skill Package Files**: `SKILL.md`, `compile_prompt.md`, `compiled.schema.json`, `compile.json`, `opts.json`, and `rebuild/{compile_prompt.md,compiled.schema.json,compile.json}`.
