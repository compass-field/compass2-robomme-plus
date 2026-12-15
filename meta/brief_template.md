# Task: build the Compass2 fine skill for RoboMME-Plus `<Task>` from scratch

You are a coding agent. Build the Compass2 fine skill of the RoboMME-Plus task **`<Task>`** by following the meta
skill (`meta/SKILL.md` — read it fully first). This brief adds only where your work lives; everything else (rules,
environment, procedure, mechanisms, principles, report) is in the skill.

## Your dev dir: `$DEV_DIR`
- `docs/`: the allowed Plus documents (`PLUS_README.md`, `plus_training_data_format.md`, `agentic_development.md`,
  `prompt_bundle/*.md`).
- `demos/`: the released Plus H5 demos of `<Task>` (3 training seeds; 5 for `MoveCube`), `train_seeds.csv`, and
  `metadata/train/`.
- `tools/plus_sim.py` + `wire.py`: the client of the `<Task>` Plus training sim on `run/sim.sock`
  (`PLUS_SIM_SOCKET=$DEV_DIR/run/sim.sock`). `status()` costs nothing.
- `code/`: your git repo, initialized from `meta/base_code/` at tag `compass2-base-v2` (task-agnostic framework,
  empty task registry, `sim/robomme/tasks/template.py`). Register `<Task>` there; name your files with the task's
  lower-case name or `<abbr>`.
- `work/`: `starts.log`, `plus_start.sh` (one counted start), your `NOTES.md` and `FINAL.md`, plus `plus_runs/` and
  `ana/` (may symlink to `$RUNS_DIR`).
- `run/`: the operator's sim server. Never touch it.

## Plus start budget: check `status()`
Starts are counted per task in an independent study ledger (fresh 10-start budget). Run
`PLUS_SIM_SOCKET=$DEV_DIR/run/sim.sock $EVAL_PYTHON tools/plus_sim.py status` before planning and before every start;
keep the reserve the skill asks for, and never open a new study, start a sim server, or use another socket.

## Forbidden (never read, list, search, import or run)
- Any earlier per-task development directories, sibling task dev directories other than `$DEV_DIR`, prior runs, or
  packaged submissions.
- The `robomme_benchmark` repository containing `src/robomme_plus/`, any operator harness directory, any
  `robomme_plus` package or module, and any Python environment containing `robomme_plus`.
- `demos/train_plan.json` or any `oracle_parameters` / sampling-plan metadata (use only video/state observations,
  released training metadata, and `train_seeds.csv`).
- Any Plus dataset directory beyond `$DEV_DIR/demos` and `$ORIG_LEROBOT_DIR/<Task>`; any run directory other than
  `$RUNS_DIR`.
- Other agents' session scratchpads or prior Compass / agent-field checkouts and git history.
- Any task-specific prompt, code, skill, or note from earlier work.

Allowed: `$DEV_DIR`; `meta/SKILL.md` and `meta/base_code/` (read only); the original RoboMME benchmark
(`$ROBOMME_POLICY_REPO/third_party/robomme_benchmark`) and `$EVAL_PYTHON`; the pi0.5 policy server (`127.0.0.1:8001`)
and LLM broker (`127.0.0.1:8770`) as a client; optional parallel regression runner for original-RoboMME episodes.

## Hand-off & Freeze
Follow the skill's milestones (M0–M7). Tag your frozen final commit `<abbr>-c3-final` (clean `code/` tree), write
`work/FINAL.md` and `work/NOTES.md`, and keep your final report to at most 30 lines including paths of
`work/NOTES.md` and `work/FINAL.md`.
