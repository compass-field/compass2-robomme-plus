# Field Library

The task field runtime of `sim/robomme/`: a compact single-arm counterpart of `compass.potential` and
`compass.arbitration` (paper Eq. 2-5), with the perception, kinematics and episode loop RoboMME needs.

| File | Content |
| --- | --- |
| `field.py` | `Bump` ($C^2$ non-target region with compact support, fitted to vanish before the stage goal), `Workspace` (policy workspace $W_k$, a vertical cylinder), `Stage` (goal, tolerance, workspace, bumps, prompt, gripper command for corrections), `chunk_decision` (Eq. 3), `correction_path` (Eq. 4: bounded descent with a detour over a blocking bump) |
| `runtime.py` | `Episode` (environment, observation packing, forward and inverse kinematics, video) and `run_episode(ep, task, mode)` with modes `policy`, `language` (stage prompts only), `waypoint` (stage goal as a waypoint, then the policy) and `field` |
| `stick_runtime.py` | The same for the robot that holds a stick and has no gripper; selected when the task class has `ROBOT = "stick"` |
| `perception.py` | `detect_regions(rgb, depth, extrinsic)`: raised objects and flat markers with world-frame extents and colour names; `overlay`, `describe` (the region table of the compile prompt); `backproject`, `project` |
| `video_tracks.py` | Tracker over pre-episode demonstration frames for tall containers |
| `dump_reset.py`, `prepare.sh` | Layout dump per episode: `front.png`, `overlay.png`, `regions.json/txt`, `depth.npy`, `meta.json`; with a demonstration also `demo.npz` (frames, depth, and the robot's `eef`, `gripper`, `joints` per frame) and `demo_sheet.png`; then `tools/<task>/prepare_extra.py` |
| `compile_codex.py`, `compile_task.sh` | The per-layout compile step: one model call per episode (prompt and schema from `skills/sim/robomme/<task>/`), cross-check, second call on a disagreement |
| `run.py`, `run_set.sh`, `arm.sh`, `heldout_arms.sh` | Runners: one episode range and mode; one arm of the comparison; every arm on the held-out episodes |
| `record_still.py`, `frames.py`, `summary.py` | Recording with the robot held still (to measure in-episode cues), frame sheets from run videos, results tables |
| `tasks/common.py` | Building blocks shared by task fields: `box_bump`, `line`, `relocalise`, `PickRecovery` (the adaptive-$W_k$ retry ladder), finger-opening thresholds |
| `tasks/<task>.py` | One task field per task |
| `tools/<task>/` | Task-specific tools: cross-check, evidence trackers, compile drivers, run summaries |
| `paths.sh` | Paths shared by the shell scripts: package, runs root, skill directory, interpreter |

## Task Module Interface

`run_episode` drives an object built as `Cls(compiled, regions, instruction, **task_opts)`:

- `stage() -> Stage`: the current stage; rebuilt whenever the goal or the bump set changes.
- `update(o) -> list[str]`: called after every executed action with the measured observation `o` (`o.p`
  end-effector position, `o.finger` finger opening in metres, `o.cmd_gripper` last command, `o.rgb`,
  `o.depth`, `o.extrinsic`, `o.step`). It owns the ledger and the transition predicates and returns event
  strings for the run record.
- `stage_changed() -> bool`: true once after a transition; the runtime then drops the rest of the chunk.
- `ledger() -> dict`: saved with the run; holds one list per contact kind (`grasps`, `presses_by`,
  `releases_by`, ...) naming the side that performed it.
- optional `before_query(o) -> list[str]`: image predicates evaluated before each policy query.
- optional `on_decision(dec)`: receives every chunk decision.
- optional `forced_plan(o) -> {"name", "points", "grippers"} | None`: a field primitive executed in place of
  a policy query (stage timeout, recovery).
- optional `gripper(o, cmd) -> float`: the gripper term; may set the gripper channel of any action about to
  be executed (for example, keep closed while carrying).

For every policy query the runtime calls `forced_plan(o)`, then `before_query(o)` if no plan was returned,
then `stage()`; `update(o)` runs after each executed action.

With COMPASS (fixed $W_k$) (`COMPASS_FIELD_CONTACT=0`) the runtime does not execute a `forced_plan` whose
name contains one of `runtime.CONTACT_PRIMITIVES`, and `PickRecovery` stops at the re-hand-over level.

## Run Records

`runs.jsonl` holds one line per episode: `status`, `steps`, `counts` (`queries`, `accepted_outside`,
`accepted_in_workspace`, `rejected`, `field_primitive`, ...), `events`, `ledger`, `compiled`.
`ep<id>_<mode>.json` adds every chunk decision (stage, admissibility and reason, start, chunk end,
potentials, the proposed chunk as end-effector positions, the correction path), the stage geometry (goal,
workspace, bumps, prompt) and a per-step trace (end-effector position, finger opening, gripper command, and
the source of the action: policy, field correction or field primitive). `ep<id>_<mode>.mp4` is the front
camera, one frame per step.

## Default Parameters

| Parameter | Value |
| --- | --- |
| Hand-over goal | 5 cm above the object top, directly above it |
| Policy workspace $W_k$ | radius 6 cm |
| Non-target bump | footprint plus 2 cm margin, 7 cm half-height (3 cm while carrying over it) |
| Chunk test tolerance $\tau$ | 0.02 |
| Bump threshold $\epsilon$ | 0.05 |
| Correction | at most 1.2 cm per step, 0.20 m per chunk |
| Executed horizon | 16 of 20 steps per chunk |
