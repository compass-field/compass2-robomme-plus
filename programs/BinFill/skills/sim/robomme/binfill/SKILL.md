# BinFill fine skill (Compass2)

## Entry point
- CLI: `plus_run.py --task BinFill --seed <seed> --revision <commit> --out <dir>`
- Registry entry: `tasks.binfill_plus:SPEC` in `sim/robomme/tasks/registry.py`
- Offline original-RoboMME harness: `tools/fake_plus/fake_plus_sim.py <ep> <out> 1300 --task BinFill [--inject '<json>']`

## Task & Observed Plus Patterns
- **Goal**: collect exact requested counts of specified cube colour(s) into the open bin, then press the stop button. Order of colours does not matter; dropping a wrong colour / excess cube or pressing the button early fails. No conditioning video (`video_len = 0`).
- **Plus patterns observed across the 3 released demos (as general patterns)**:
  1. **Dynamic cube spawning on static tabletop + perceptual variation** (seen in easy demo: `light_dim`, cubes spawn dynamically onto the table over time).
  2. **Raised moving conveyor belt** (seen in medium and hard demos): wide raised grey striped surface (`top ~ 0.015 m`) that merges with cubes under default `plus_geo(h_min=0.006)`. Segmented by detecting the `large` belt at step 0 and running `plus_geo(h_min=belt_z + 0.012, expected_area=0.0020, white_balance=True)`.
  3. **Moving cubes of unknown direction/speed + dense distractor colours**: cubes spawn continuously and ride across the belt at varied speeds; velocity `(vx, vy)` is estimated online from the rolling median of matched displacements across all belt cubes. Target cubes are scarce and leave the belt; target selection uses intercept travel-time budgets and scarcity/deadline priority.
  4. **Relocated and re-styled fixtures**: bin and stop button may sit behind the belt in arbitrary left/right corners, and the bin may be tan/cardboard rather than grey. Distinguished geometry-first by interior depth cavity (`depth_dip`) + lighting-invariant relative interior darkness (`rel_dark`) + footprint size.

## Design
- **Perception (`tasks/binfill_plus.py`)**:
  - `detect_fixtures`: geometry-first `plus_geo(..., white_balance=True)` with `depth_dip`, `rel_dark`, size, and low-saturation filtering; verified with `evidence_check.count_plausible` and `evidence_check.unambiguous`. Ambiguous or incomplete fixture detection triggers `answer_sheet.ask` (budgeted).
  - `CubeTracker`: multi-cube colour-strict nearest-neighbour tracker with online belt velocity `(vx, vy)`, active-grasp occlusion protection (`protected_tid`), and immediate deletion of picked tracks.
  - `classify_held_wrist`: verifies the grasped cube's colour between the fingers in the wrist camera (`ROI [150:256, 60:196]`, close depth `20..140 mm`) after lifting above `base_z + 0.125 m`.
- **Stages (fresh `Bump` objects built per stage; contact stays with policy for every grasp)**:
  1. `wait_ready`: channel-potential hold at unoccluded ready pose (open gripper) while waiting for target cubes to spawn or enter the belt.
  2. `pick_<color>`: tracks static or velocity-led moving target with button/neighbour bumps and stage prompts (`"pick up the <color> cube"`, rotating to `"pick up the first <color> cube"` / `"pick up the cube"` on retries or rejections). Uses bounded hover recovery / conveyor intercept guidance (`pregrasp_track_open` / `pregrasp_descent_open`, open gripper `+1.0` only) and finger-jammed un-stick retreat + approach offsets (`FailureCounter`).
  3. `lift`: locks grasp after 3 stable steps (`0.010 <= finger <= 0.030`), lifts above evaluator pickup height, and verifies held colour in the wrist camera.
  4. `place_in_bin`: guides held cube to bin center (`z ~ 0.178–0.195 m`) with gripper kept closed while away from bin; channel-potential transport/release fallback over unfamiliar bins or bounded hover.
  5. `discard_wrong`: if wrist check confidently detects an unneeded colour, releases safely away from bin and button without incrementing delivered counts.
  6. `press_button`: only entered once `delivered == required` for all colours; policy press with channel-potential `contact: press button` fallback and offset retries.
- **Premises (`tasks/premises.py`)**:
  - `TargetCubeValidPremise`: checks tracked target remains visible and reachable (never breaks while gripper is actively low/closing/holding); resolves locally by re-selecting best cube.
  - `FixturesValidPremise`: checks bin and button remain physically present in front depth; resolves via `detect_fixtures` (geometry first, then `answer_sheet` rebuild on uncertainty).
- **Model-call triggers & budget**:
  - `AnswerSheet(max_calls=6, max_seconds=260, timeout=100, retries=0)`.
  - Triggered only when initial/rebuilt fixture evidence fails `evidence_check` or repeated button presses fail. Zero calls when geometry/colour evidence is unambiguous.

## Files
- `compile_prompt.md`, `compiled.schema.json`, `compile.json`: compile call spec.
- `rebuild/compile_prompt.md`, `rebuild/compiled.schema.json`, `rebuild/compile.json`: premise rebuild spec.
- `opts.json`: default options (`max_model_calls: 6`, `reserve_steps: 140`).
