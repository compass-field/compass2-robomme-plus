# VideoPlaceButton Fine Skill (Compass2)

## Entry Point & Settings
- **Entry point**: `plus_run.py --task VideoPlaceButton` (registered in `sim/robomme/tasks/registry.py` as `tasks.vpb_plus:SPEC`).
- **Implementation files**:
  - `sim/robomme/tasks/vpb_video.py`: geometry-first perception, instruction parser, video event & swap tracker, evidence checks.
  - `sim/robomme/tasks/vpb_plus.py`: `SPEC`, `build_plus`, `VpbField`, `TargetMotionPremise`, `CubeMovedPremise`, `AnswerSheet` + `FallbackLadder`.
  - `skills/sim/robomme/videoplacebutton/{opts.json,compile_prompt.md,compile.json,compiled.schema.json,rebuild/*}`.
- **Options (`opts.json`)**: `max_model_calls=4`, `reserve_steps=115`, `pick_hover_steps=36`, `place_hover_steps=44`.
- **Variant override**: reads `COMPASS_VPB_VARIANT` or `COMPASS_VPO_VARIANT` (`plus` default, `no_model`, `c1`).

## Task & RoboMME-Plus Patterns Handled
1. **Recolored targets (`ring_colors`)**: targets are detected purely from depth geometry (`top 3..19 mm`, `area 18..105 cm^2`) rather than purple HSV thresholds.
2. **Variable target counts & layouts**: supports arbitrary slot counts (3-7+ targets), fitted across multiple masked frames with button-flange (`r=56 mm`) and dilated tall-object masking.
3. **Touching / multi-cube clusters**: detects merged cube blobs and splits them via `plus_geo.detect(..., expected_area=cube_area_ref)` while keeping the stationary low-saturation button separate.
4. **Multiple placements & distractor cube moves**: parses `before`/`after`, ordinal (`first`/`second`/`last`), and button-press order; tracks cube identities across pick/place events and cross-checks against `exec_0` cube positions.
5. **Repeated & simultaneous target swaps**: robot-masked + tall-masked slot-occupancy and active-subset trajectory tracker follows single-pair and multi-pair simultaneous swaps throughout the entire conditioning video.
6. **Execution-time target/cube motion & occlusion**: monitored online via `PremiseMonitor` with bounded holds, depth-occlusion detection (`z > plane_z + 0.075 m`), evidence resolution, model fallback, and pair-conservation fallback.
7. **Post-placement release & upward retreat**: explicit `retreat` stage opens gripper and lifts cleanly above the placed cube (`z=0.175 m`).

## Field Stages
- `pick`: policy-driven grasp over `cube_xy` with fresh non-target bumps (other cubes + button) and settled-grip detection (`0.010 <= finger <= 0.027`, `dfinger < 0.003`, descended, 4 consecutive steps).
- `pre_grasp`: bounded channel-potential descent (open gripper `+1.0`, `z = max(plane_z + 0.032, cube_top - 0.004), capped at 3 attempts`) when policy hovers above the target cube without actively closing (`finger < 0.034` or `cmd_gripper < 0` pauses the hover counter); contact stays with pi0.5.
- `lift`: low-grasp lift assist after 6 consecutive settled-grip steps while holding the cube low (`z <= plane_z + 0.085 m`).
- `place`: transport over `target_xy` with fresh non-target bumps and transit gripper guard (prevents accidental drop in transit).
- `lower_release` / `open_dwell`: bounded fallback if policy hovers over target or step budget tightens — lowers onto target, opens gripper, and dwells before retreating.
- `retreat`: lifts straight up (`z=0.175 m`) with open gripper to satisfy Plus release-and-retreat completion.
- `hold`: bounded pause during active execution-time premise windows (`step_limit - reserve_steps`).

## Premises, Evidence Checks & Model-Call Policy
- **Initial compile (`build_plus`)**: runs geometry-first video analysis and `evidence_check` self-checks (slot count, cube count, button detection, event parse, color match, swap-window closure). When all checks pass cleanly: **0 model calls**.
- **Model triggers (budgeted to `max_model_calls=4`, 1 attempt, 95 s timeout)**:
  1. Initial compile uncertainty (ambiguous cube/target color or unresolved video swap): `AnswerSheet.ask` with annotated key-frame contact sheet.
  2. `TargetMotionPremise` break (a slot empties/shifts during execution): holds while motion or occlusion is active; resolves via local evidence first (slot occupancy / continuous shift), then `AnswerSheet` rebuild with pre/mid/post contact sheet, then `best_guess` (2-slot pair conservation or nearest predicted slot).
  3. `CubeMovedPremise` break (target cube moves before grasp): updates from confirmed color-matched cube detection, else `AnswerSheet.verify` (never silently overwrites with an unverified cube).
  4. `FallbackLadder`: `evidence -> model -> pair_conservation/nearest_heuristic -> policy_prompt`, recording every fallback and never raising out of an episode.
