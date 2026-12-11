# MoveCube fine skill (`mc`)

## Entry point
- Runner: `plus_run.py --task MoveCube`
- Registry: `tasks.mc_plus:SPEC` (`sim/robomme/tasks/registry.py`)
- Implementation: `sim/robomme/tasks/mc_plus.py`, `sim/robomme/tasks/mc_video.py`

## Task & Plus patterns
Instruction: *"Watch the video carefully, then move the cube to the target in the same manner shown in the video."*
- Original RoboMME has 3 methods: `peg_push`, `gripper_push`, `grasp_putdown`.
- RoboMME-Plus expands to 5 demonstrated methods (`hook`, `poke`, `scoop`, `ball`, `cue`) with distractor tools/objects, completely rearranged execution layouts, tall/elevated assemblies (`cue` butt at `z≈0.115–0.140m`, blue `ramp` `top≈0.089–0.185m`), and 2 allowed trials on `ball` and `cue`.

## Architecture
- **Perception (`mc_video.py`)**: Geometry-first RGB-D (`plus_geo` with `x_range=(-0.55, 0.45)`, `y_range=(-0.55, 0.55)`, `drop=("fragment",)`, `white_balance=True`). Extracts cube, target disc (`h_min=0.003` fallback), ball, ramp (`hi_xy`, `lo_xy`, `z_at`), cue (`grasp_xy`, `pivot_xy`, `L_pivot`), and tools (`handle_xy`, `tip_xy`, `L_tool`, `hook_bend_vec`, colinear chain merging).
- **Video compile (`build_plus`)**: Mechanically classifies the conditioning video (`analyze_video`), runs `evidence_check`, and calls `ctx.compile()` (`compile_prompt.md`, `compiled.schema.json`, `video_keys.png`, `overlay_geo.png`, `geo_regions.txt`) whenever confidence is not `high` or the scene has multiple objects/distractors (`n_objs > 4`).
- **Stages & Field Rules**:
  - Policy keeps all grasps (`approach` -> `pick` with bounded hover `36–80` steps -> `pregrasp` channel -> `close_pick`, never closing the gripper in the field to grasp).
  - Post-grasp transport/actuation runs via `field.py` stages with `target_quat` (`hook`, `poke`, `scoop`, `ball`, `cue`) or policy workspace `W_k` (`peg_push`, `grasp_putdown`, `gripper_push` with `finish_push` stall watchdog).
  - `hook` uses an elevated `pre_lower` (`z=0.14`) live RGB-D peach-tip servo (`find_held_peach_tip_rgbd`) to compensate grasp yaw/length offset before `lower` + `pull` + forced `done` lift (`z=0.140`).
  - `poke` / `scoop` select push/slide angles clearing `ramp` (`_ramp_clearance`), `cue`, `ball`, and distractors along the full hand/shaft sweep; `cue` enforces `floor_z = max(0.008, gz - 0.012)` and zero-radius elevated `pick` channel with `forced_plan` `"contact cue stroke"` (`~0.028 m/step`).
- **Premises (`PremiseMonitor`)**: `TargetCubeStillThere`, `GoalSiteStillThere`, `ToolGraspHeld` (triggers `FailureCounter` + `AnswerSheet` `verify_target` after 2 failures). Unresolved scene-shift breaks call `ctx.rebuild()` (`rebuild/`).
- **Budget**: `max_model_calls=4`, `reserve_steps=140`, timeout `100s` per call.
