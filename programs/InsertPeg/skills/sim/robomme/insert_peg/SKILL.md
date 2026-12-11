# InsertPeg fine skill

## Entry point
- CLI: `plus_run.py --task InsertPeg ...`
- Registry: `tasks/registry.py` -> `tasks/insert_peg_plus.py:SPEC` (`TaskSpec(name="InsertPeg", build_plus="tasks.insert_peg_plus:build_plus", skill="insert_peg", injector="tools.insert_peg.inject:make", opts={"max_model_calls": 4, "reserve_steps": 160})`)

## Instruction and Plus observations
- Official instruction pattern: `"watch the video carefully, then grasp the same end of the same peg you've picked before and insert it into the same side of the box"`.
- Observed patterns across conditioning demos and Plus episodes:
  - Number of pegs can vary (3–4 pegs + 1 box observed), with varied peg lengths/widths/colours and tighter hole clearances (`hole_width_m` ~ 2.0–2.3 cm vs ~3.4 cm in original RoboMME).
  - Appearance/lighting perturbations (spotlights/overexposure, dim/tint/grey) can appear, so RGB thresholds and box-top yaw estimates must not depend on bright un-occluded colour assumptions.
  - Peg orientation / box position can vary between conditioning video and reset (`E0`), or shift/rotate/drop during execution.
  - Box occlusion and merged pegs: pegs near/behind the box in front view are reconstructed via wrist depth (`_dedup_pegs`) or `_peg_effective_ends`; adjacent pegs merged by `peg_detect` are split via `_split_merged_pegs` / peak-frame `cKDTree` subtraction (`_peg_from_points`) after planar table fitting (`_world_and_z`).

## Perception, evidence, and model budget
- Early video scan selects the clearest unoccluded early frame across `(0, 2, 5, 10)` and merges front + wrist detections at `E0` (`_dedup_pegs`), filtering out tall box/arm fragments (`top < max(0.045, 0.65 * box.top)`).
- Three initial target decisions use `Evidence` checks first (0 model calls when confident) and escalate via `FallbackLadder` -> `AnswerSheet` (`effort="low"`, `max_calls=4`, `timeout=150s`, `max_seconds=320s`) only when ambiguous:
  1. `target_peg`: peg count/length consistency, uniqueness margin (`0.20`), and shift `<= 3.5 cm`.
  2. `grasp_end`: end-to-end geometry alignment when unmoved/unrotated (`grasp_frac` in `[0.31, 0.36]`, with `_adjust_grasp_for_box` keeping `>= 0.132 m` box clearance), else RGB end colour margin (`> 0.10`).
  3. `box_side`: horizontal insertion plunge displacement (`>= 3.0 cm`, excluding post-insert lift/bounce via tight gripper-holding band around `g_hold` and `z_min_ins + 0.005`, refining `u_app` direction over the terminal `5.5 cm` flat plunge) and box yaw change (`<= 40 deg`).

## Stages, gripper control, and retries
1. `approach_peg` (`channel`, open): move above `grasp_xy` (`z = 0.085`), aligned within 6 deg of `_grasp_yaw()` (branch closest to +45 deg so `joint7` stays away from ±2.897 rad limits), avoiding non-target pegs, wrong end, and box (`near_grasp` skips box bump within `0.145 m`).
2. `pre_grasp` (`channel`, open): descend to `max(0.010, peg_top * 0.48)` (`norm < 0.0045` or `stage_steps >= 28`) so `grasp_peg` starts low at peg height.
3. `grasp_peg` (`Workspace` radius `0.008 m`, `z_max = 0.06`, `guard = 0.45`): policy closes on `grasp_xy`. Records `sign_x` and `z_grasp_off` (compensating both low pedestal grips when `z_grasp_vid > 0.022` and high table grips above `max(0.015, z_grasp_vid + 0.004)`) once `finger < 0.026` with closing command for 3 steps. Hover guard (`z > peg.top + 0.032` at `>= 40` steps or `finger >= 0.025` at `>= 75` steps) channels back to `pre_grasp`.
4. `lift_peg` (`channel`, closed): lift to `z = 0.21`. Empty gripper check at `z > 0.135` (`f < 0.0040`) increments `FailureCounter` (`reperceive_after=2, give_up_after=5`), cycles `top-grasp` -> `pre-grasp-channel` -> `offset-tip`, reperceives unmatched/nearest peg (`verify_target` after 2 misses), and returns to `approach_peg`.
5. `pre_insert` (`channel`, closed, `transit_z = 0.24`): clear non-target pegs and box, route yaw safely through `+45 deg` when `|u_ins - u_now| >= 165 deg` so `joint7` never hits `±2.897 rad`, align within `15 deg` at high altitude before descending to `insert_align`.
6. `insert_align` (`channel`, closed): match `_insert_yaw()` (`< 1.5 deg` or `stage_steps >= 65`) at `pre_dist` along hole axis `u_eff` at height `hz`.
7. `insert_push1` -> `insert_push2` (`channel`, closed): push straight into hole to `mid_dist` then `push_dist`. On stall (`stall_steps >= 10` / `stage_steps >= 45` before `1.2 cm` entry, `20` / `100` after), odd tries re-check box pose (`box.area >= 0.005`, shift `> 2.8 cm`) and `_INSERT_SEARCH` sweeps fine spiral offsets starting with `±1.2 mm`, `±2.5 mm`, `±3.0/4.5 deg`, `±4.5 mm`, `(±2, ±2) mm`, `±6/8 mm`, `±6.5 deg` pivoted at the hole entrance (`0.5 * box_len`).

## Runtime premises (`PremiseMonitor`, `reserve=160`, `max_rebuilds=2`, `quiet=5..40`)
- `TargetPegStillThere` (`cost=0`): during `approach_peg`/`pre_grasp`/`grasp_peg` when arm is clear, checks target peg stayed within `4.5 cm`. Resolves via filtered full pegs (`length >= 0.06`, `area >= 0.0012`, preferring pegs `>= 6.5 cm` from box) via single moved or unique unmatched peg; otherwise calls `ctx.rebuild` and falls back to `best_guess:moved_peg`.
- `PegStillHeld` (`cost=0`): during carry/insert (`pre_insert..insert_push2`), breaks after 3 frames with `finger < 3.5 mm`. Resolves by identifying newly dropped/unmatched full peg (`reacquire`, without grabbing stationary distractors > 14 cm away, escalating to `rebuild` if ambiguous), resetting `insert_tries = 0`.
- `BoxStillThere` (`cost=1`): during `pre_insert..insert_push1` when TCP is clear (`>= 8.5 cm`), breaks if full box (`area >= 0.005` and `< 0.0095`, `length <= 0.165`) shifted `> 3.0 cm`. Resolves by re-detecting box top (`_refine_box_top`, updating `u_app` yaw only if `fill >= 0.68` and `|dyaw| < 30 deg`).

## Prompt and option files
- `compile_prompt.md`, `rebuild/compile_prompt.md`, `opts.json` (`{"max_model_calls": 4, "reserve_steps": 160}`).
