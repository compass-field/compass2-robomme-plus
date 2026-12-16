# Compass2 base (`compass2-base-v1`): task-agnostic framework for RoboMME-Plus fine skills

This repository holds only the framework. It contains no task code, no task skill and no task parameters: the task
registry (`sim/robomme/tasks/registry.py`) is empty. A per-task agent clones it into its dev dir and adds its task
following the meta skill (`<META_SKILL_DIR>/SKILL.md`) and the template (`sim/robomme/tasks/template.py`).

## What is here (all under `sim/robomme/` unless noted)

| Part | Files | Role |
| --- | --- | --- |
| Potential-field core | `field.py` | Stage (target term, tolerance, policy workspace W_k, non-target bumps, prompt), chunk test, bounded correction |
| Runtime | `runtime.py`, `tool_runtime.py` | Control loop over the frozen policy (arms `policy`, `language`, `waypoint`, `field`); kinematics; gripper robot and tool robot (7 joints, no gripper) |
| Plus episode client | `plus_episode.py` | PlusSim packets -> `StepObs`; conditioning video (`fetch_video`); layout dump; `PlusEpisode` (drop-in for `runtime.Episode`) |
| Plus runner | `plus_run.py` | One Plus episode of a registered task: reset, video, dump, `build_plus(ctx)`, control; never raises out of an episode |
| Premise checks | `tasks/premises.py` | `Premise`, `PremiseMonitor`: per-step rule checks, bounded hold, settle, evidence -> one model rebuild -> best guess |
| Compile / rebuild LLM path | `compile_codex.py`, `model_call.py` | Model calls through the LLM broker with a skill's prompt + JSON schema; budgeted, never raise |
| Shared mechanisms | `tasks/plus_geo.py`, `tasks/evidence_check.py`, `tasks/answer_sheet.py`, `tasks/plus_retry.py`; API: `tools/shared/SHARED.md` | 1 geometry-first objects, 2 evidence self-checks, 3 look-and-answer calls, 4 retries that change approach and fallbacks that keep memory |
| Safety net | `tasks/safe_field.py` | Any field exception -> the policy with the instruction until the step limit |
| Registry + template | `tasks/registry.py`, `tasks/template.py`, `skills/sim/robomme/_template/` (repo root) | How a task plugs in |
| Original-RoboMME harness | `tools/fake_plus/fake_plus_sim.py`, `tools/fake_plus/run_suite.sh` | The Plus pipeline on the free original simulator, with a per-task injector hook |
| Original-RoboMME arms | `run.py`, `prepare.sh`, `compile_task.sh`, `arm.sh`, `run_set.sh`, `heldout_arms.sh`, `reprepare.sh`, `dump_reset.py`, `summary.py` | Compass1-style layout dumps, compile and arms on original episodes |
| Perception helpers | `perception.py`, `frames.py`, `record_still.py` | Back-projection, region table, contact sheets, still recordings |
| Offline checks | `tools/shared/geo_eval.py`, `geo_stress.py` | `plus_geo` on your demos: counts and appearance stress |
| Tests | `tests/test_field.py`, `tests/test_shared_plus.py`, `tests/test_premises.py` | NumPy-only unit tests |

## Plugging a task in

1. `cp tasks/template.py tasks/<task>_plus.py`; define `SPEC = TaskSpec(name="<Task>", build_plus=..., skill="<task>",
   injector=...)`, your premises, evidence and field.
2. Add `"tasks.<task>_plus"` to `_REGISTERED` in `tasks/registry.py` (the only framework line you touch).
3. `cp -r ../../skills/sim/robomme/_template ../../skills/sim/robomme/<task>`; write the compile and rebuild prompts
   and schemas.
4. Offline tools, demo analysis and the injection factory go to `tools/<task>/`.

Do not edit the framework files for one task. If the framework lacks something general, add it in a general form
(with a test) and say so in your FINAL.md; if it is task-specific, write a thin adapter in your task files.

## Running

```sh
cd <dev dir>/code/sim/robomme
PY=<EVAL_PYTHON>
export ROBOMME_POLICY_REPO=<ROBOMME_POLICY_REPO> COMPASS_LLM_BROKER=http://127.0.0.1:8770 COMPILE_MODEL=gpt-6.1-sol
$PY tests/test_premises.py && $PY tests/test_field.py && $PY tests/test_shared_plus.py      # unit tests
$PY tools/fake_plus/fake_plus_sim.py 0 <DEV_RUNS_DIR>/<dir>/fake/ep0 1300 --task <Task>   # original RoboMME, free
bash tools/fake_plus/run_suite.sh <Task> <suite.txt> <out dir> 1300                         # an injection suite, free
bash <dev dir>/work/plus_start.sh <seed> <run name> "<purpose>"                             # ONE COUNTED Plus start
```

Pool regressions (original RoboMME, CloudML 5090 pool, committed code only), from the machine that has ai-ssh:
`~/main/compass-harness/robomme_pool/regress.sh --repo <dev dir>/code --rev <commit> --task <Task> --episodes 0-49 --max-steps 1300`
(add `--suite <file>` for injection suites). The pool runs `sim/robomme/tools/fake_plus/fake_plus_sim.py <ep> <out>
<max steps> --task <Task> [--inject <json>] [--video]` and reads its `RESULT` line; keep that interface.

## Rules built into the framework

- No simulator ground truth at run time: the runner and the field see only observation packets (RGB-D, camera
  parameters), robot state and the instruction. Injectors in `tools/<task>/` may read and set ORIGINAL RoboMME state
  (they are the test harness); nothing may read RoboMME-Plus state.
- No model call while nothing changes: model calls happen in `build_plus` (compile), on an unresolved premise break
  (rebuild) or on uncertain evidence (look-and-answer), each counted in `ctx.calls` against `max_model_calls`.
- Nothing raises out of an episode: build failure, field exception, failed call -> degrade and keep acting.
