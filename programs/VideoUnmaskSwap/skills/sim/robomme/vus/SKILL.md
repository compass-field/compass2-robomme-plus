# VideoUnmaskSwap (`vus`) Compass2 Fine Skill

## Entry Point & Registry
- **Runner**: `plus_run.py --task VideoUnmaskSwap --seed <seed> --revision <sha> --out <dir>`
- **Registry**: `sim/robomme/tasks/registry.py` (`"VideoUnmaskSwap": "tasks.vus_plus:SPEC"`)
- **Task module**: `sim/robomme/tasks/vus_plus.py:SPEC` (`build_plus = "tasks.vus_plus:build_plus"`, `skill = "vus"`, `injector = "tools.vus.inject:make"`, `opts = {"max_model_calls": 6, "reserve_steps": 160}`)
- **Tracker & Perception**: `sim/robomme/tasks/vus_tracker.py` (`analyze_video`, `FastContainerDetector`, `ContainerTracker`, `hue_colour_name`)

## Task & Observed Plus Patterns
The instruction asks the robot to watch the conditioning video, identify the container(s) hiding target-coloured cube(s) in order (supporting single picks `"the container hiding the <colour> cube"` and multi-target clauses `"all containers hiding <colour> cubes"`), lift each target container high enough (`obj.z > 0.15 m`), put every non-final container back down (`obj.z <= 0.07 m`), and avoid lifting any wrong or already-completed container.

Plus differences observed in the conditioning demos and training seeds:
1. **Delayed spawn & cover**: Frame 0 has an empty table; uncovered cubes appear early (`top ~ 0.033 m`), then identical white containers cover them (`top ~ 0.072 m`, `area ~ 25-42 cm^2`, separation `>= 0.085 m`).
2. **Post-video continuing swaps**: Container swaps continue into execution for ~63 steps before settling.
3. **Dense scenes & distractor colours**: 7-10 containers with distractor colours (`yellow`, `orange` `[231,160,4]`, `purple`, `black`, `white`). Orange vs red/yellow is disambiguated via HSV hue (`hue_colour_name`) and `_STRICT_ALIASES` rather than raw `plus_geo` aliases.
4. **3+ sequential picks / multiple same-colour targets**: Easy can require up to 5 picks (e.g., 3 green cubes); medium/hard require 3+ picks across cluttered 10-container layouts.
5. **Tall static occluder**: Medium/hard scenes include a tall pillar (`top ~ 0.30 m`, `kind="tall"`) near `(0.20, 0.024)`. Multi-view detection fuses front+wrist (`merge_dist=0.045`, preferring larger area) and `_check_tall_detour` routes around it.
6. **Downsampled conditioning video**: 756 frames are sampled to `<= 512` packets; `ContainerTracker` scales velocity/gate by `src_index` delta.

## Stages, Field, and Execution Substages
- **`settle`**: Holds arm at `z = 0.45 m`, `gripper = 1.0`, `Workspace(radius=0.0)` while `SceneSettledPremise` confirms containers are static before building the ordered pick queue.
- **`detour`**: Side waypoint around `tall` obstacles when the straight path passes within obstacle radius.
- **`pick` / `pregrasp` / `pick_grasp` / `lift`**:
  - `pick`: Handover target at `[txy[0]+off[0], txy[1]+off[1], 0.145]` with `Workspace(radius=0.060, z_max=0.26)`, low non-target `Bump`s (`centre_z=0.035, half=[0.036, 0.036, 0.040]`) so `z >= 0.145 m` lateral transit is bump-free, and in-distribution single-pick prompt `"watch the video carefully, then pick up the container hiding the <colour> cube"`. Every grasp is executed by the policy.
  - `pregrasp`: Triggered by `hover_guard` (`hover_steps >= 28`, `<= 2` per attempt) or `retreat_retry`; uses `forced_plan` (`field.correction_path` with `gripper=+1.0`, open) to descend vertically (`sigma=[0.022, 0.022, 0.010]`) to `pz=0.060` (`0.055` for `pregrasp-low`), then hands over to `pick_grasp`.
  - `pick_grasp`: Tight vertical handover workspace (`Workspace(radius=0.045, z_max=0.115, guard=0.25)`, `gripper=+1.0`) keeping the open gripper over the container without allowing empty pull-ups until the policy closes its fingers on the container (`0.008 < finger < 0.032`, `cmd_gripper < 0`, `0.042 < z < 0.115` for `>= 3` steps). On `stage_steps >= 36` without grasp or `empty_close_steps >= 6`, cycles approach offsets via `retreat_retry`.
  - `lift`: After a verified policy grasp (`grasp_steps >= 5` in `pick_grasp` or `>= 18` in `pick`), uses `forced_plan` (`field.correction_path`, `gripper=-1.0`) to lift cleanly to `z=0.195` (`picked` at `z >= 0.168` for 2 steps, or `z >= 0.178` for 3 steps / `z >= 0.188` on final pick; `lift` timeout 40 steps -> retry).
- **`putdown` / `putdown_lower` / `putdown_release` / `retreat`**:
  - Non-final picks lower back to `put_xy` (`z=0.072`, `Workspace(z_max=0.25 -> 0.125)`). `putdown_lower` (`z=0.070`, `gripper=-1.0`) catches hovering, then `putdown_release` (`gripper=1.0`) holds low until `finger >= 0.035` and `putdown_lowered_ok` is True, followed by `retreat` (`z=0.20`).
- **`done`**: Holds `gripper=-1.0` at `z=0.22` when terminating via `picked final` (`final_picked_hold=True`), or `gripper=1.0` after putdowns complete.
- **Task-level `gripper(o, policy_g)` guard**: Forces `+1.0` in `settle/detour/pregrasp/retreat_retry/retreat/putdown_release` (preventing re-grasp of completed containers during retreat) and `-1.0` in `lift/putdown_lower` and `putdown` above `z=0.095`.

## Premises, Evidence Self-Checks, Model Triggers & Retries
- **`SceneSettledPremise` (`cost=0`, `stale_after=None`)**: Checks 1-step (`< 0.003 m`) and 6-step (`< 0.005 m`) displacement across visible tracks (`min_init_steps=4`).
- **`TargetStillTherePremise` (`cost=0`, `stale_after=None`)**: Confirms active target is visible in front or wrist within `0.060 m` (skips while `holding_container`, `in_putdown_or_retreat`, or actively holding `0.006 < finger < 0.033 and cmd_gripper < 0`). `resolve` accepts tracker relocation only if `miss <= 2`, unmerged, and displacement `< 0.045 m`; otherwise `PremiseMonitor` calls `rebuild` (`quiet=6`, `quiet_max=110`, `reserve=160`).
- **Model-call budget (`max_model_calls=6`) & triggers**:
  - `compile` (`compile_prompt.md`, `compiled.schema.json`, `compile.json` with `demo_sheet.png`): only called when `analyze_video` flags uncertainty and requests/colours could not be bound cleanly.
  - `AnswerSheet` (`mark_keys=False`, `crops=1`, `blends=0`, `max_seconds=300`): called at settle if colour bindings tie/merge or during `reperceive_verify` (deferred until `retreat_retry` clears `z >= 0.175`, and skipped when unmerged under arm occlusion).
  - `rebuild` (`rebuild/compile_prompt.md`, `rebuild/compiled.schema.json`): only when `PremiseMonitor` window cannot resolve mechanically.
- **Retries (`FailureCounter(reperceive_after=2, give_up_after=5)`)**: Cycles `APPROACHES = ["top-grasp", "offset-y+", "offset-x-", "pregrasp-low", "offset-y-", "offset-x+"]` on `empty_close_steps >= 6`, `pick_grasp` timeout (`36` steps), or `pick_attempt_steps >= 140`. Never skips target order on `give_up` (reperceives and cycles approaches cleanly); `_reperceive_and_verify` ignores arm-occluded partial blobs (`area < 0.0020` or arm directly above target).
