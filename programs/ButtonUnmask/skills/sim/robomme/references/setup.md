# RoboMME Setup

## Requirements

- The [RoboMME](https://github.com/RoboMME/robomme_benchmark) benchmark and its [policy-learning repository](https://github.com/RoboMME/robomme_policy_learning),
  installed in their own Python environment (ManiSkill, `mplib`).
- The $\pi_{0.5}$ baseline checkpoint of the benchmark, served through the repository's websocket policy
  server (port 8001 by default; joint-angle actions, no history).
- The Codex CLI for the per-layout compile step (`compile_codex.py`; model `gpt-6.1-sol`, medium effort).

## Environment Variables

| Variable | Meaning | Default |
| --- | --- | --- |
| `ROBOMME_PYTHON` | Interpreter of the RoboMME environment | `python3` |
| `ROBOMME_ENV_SH` | Optional script sourced before every run (library paths, rendering backend) | unset |
| `ROBOMME_POLICY_REPO` | Path of the RoboMME policy-learning repository (benchmark wrappers, policy client) | unset |
| `COMPASS_SIM_RUNS` | Root of run directories, layout dumps (`resets/`) and logs | `sim/robomme/runs` |
| `COMPASS_SIM_SKILLS` | Skill documents and declarative assets (compile prompts, schemas, options) | `skills/sim/robomme` |
| `COMPASS_SIM_DUMPS` | Layout dumps and compile decisions read by the compile step | `$COMPASS_SIM_RUNS/resets` |
| `COMPASS_FIELD_CONTACT` | `0` selects COMPASS (fixed $W_k$); set by `arm.sh` | `1` |
| `COMPASS_ROBOT` | `stick` forces the stick robot before a task module exists | `auto` |
| `COMPILE_MODEL`, `COMPILE_JOBS`, `COMPILE_TIMEOUT`, `COMPILE_RETRIES` | Compile model and call limits | `gpt-6.1-sol`, 3, 150 s, 4 |

## Commands

```bash
cd sim/robomme
bash prepare.sh <Task> 0-11                              # layout dumps: images, depth, regions, overlay
bash compile_task.sh <Task> 0-11                         # one model decision per layout, cross-check
bash arm.sh <Task> 0-11 policy   <task>_dev_policy       # base policy
bash arm.sh <Task> 0-11 language <task>_dev_language     # COMPASS-language
bash arm.sh <Task> 0-11 waypoint <task>_dev_waypoint     # COMPASS-waypoint
bash arm.sh <Task> 0-11 strict   <task>_dev_strict       # COMPASS (fixed W_k)
bash arm.sh <Task> 0-11 contact  <task>_dev_contact      # COMPASS (adaptive W_k)
bash heldout_arms.sh <Task> v1                           # every arm on held-out episodes 12-49
source paths.sh && $PY summary.py $O/<task>_dev_strict $O/<task>_dev_contact
```

`arm.sh` reads the task options from `skills/sim/robomme/<task>/opts.json`. Layout dumps and compile decisions live in
`$COMPASS_SIM_RUNS/resets/<Task>/ep<i>/`; run directories take the names given on the command line, and
results append to `<run directory>/runs.jsonl`. The policy server accepts several clients, and two workers
may share one run directory when their episode ranges do not overlap.

## Benchmark Facts

- Sixteen tasks, fifty test episodes each with fixed seeds (easy, medium and hard layouts). Franka Panda,
  20 Hz, step limit 1300.
- Observations used: `front_rgb_list`, `wrist_rgb_list` (256x256), `front_depth_list` (int16 millimetres),
  `front_camera_extrinsic_list` (world-to-camera 3x4), intrinsics fx = fy = 128, cx = cy = 128,
  `joint_state_list`, `eef_state_list` (xyz and rpy), `gripper_state_list` (0.04 = open). At reset the lists
  hold every frame of the pre-episode demonstration, if the task has one.
- Table top at z = 0; cubes 4 cm (top 0.042), button top 0.034, target disk 0.009, containers 0.075.
- The policy outputs 20-step joint chunks, of which 16 are executed. It does not receive demonstration frames.
- Scripted events (reveals, swaps, highlights) run on the episode clock, which includes demonstration steps.

## Privileged Fields (Never Read)

`info["simple_subgoal_online"]`, `info["grounded_subgoal_online"]`, `info["success"]`, `info["fail"]`,
`obs["maniskill_obs"]`, `info["available_multi_choices"]`, and any attribute of `env.unwrapped` (object
poses, joint states of buttons, target identities, event schedules). `info["status"]` is read only to end
and score an episode. The robot base pose is calibration.
