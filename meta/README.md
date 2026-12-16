# COMPASS2 Meta Skill & Base Framework (`compass2-meta-v4-high` + `compass2-base-v2`)

This directory packages the **task-agnostic development inputs** used in the COMPASS2-High agentic run
(`compass2-high-v1`, study `compass2-high-v4-r10`), so anyone can reproduce or run the open agentic development phase on
any RoboMME-Plus task from scratch.

> **Immutability note:** Adding `meta/` does **not** alter `programs/`, `MANIFEST.json`, or the frozen release tag
> `compass2-high-v1` (see `MANIFEST.json`). All 16 frozen task programs remain byte-identical to their audited commits.

## Contents

| Path | Description |
| --- | --- |
| `meta/SKILL.md` | Portable, path-normalized version of the exact `compass2-meta-v4-high` meta skill (verbatim rules, 4 shared mechanisms, milestones M0–M7, and general lessons). The unnormalized run copy is archived verbatim inside the `compass2-high-v1` development-logs tarball. |
| `meta/brief_template.md` | Task-agnostic per-task brief template given to each developing coding agent (only `<Task>`, `<abbr>`, and workspace paths are substituted per task). |
| `meta/base_code/` | Clean snapshot of the task-agnostic base framework (`compass2-base-v2`, git commit `6cc7b8fc167a646d1241c30a231f25309021db33`) with an empty task registry (`sim/robomme/tasks/registry.py`) and task template (`sim/robomme/tasks/template.py`). All runtime Python files are untouched; only local host paths in `README.md`, `run_suite.sh`, and `SHARED.md` were replaced with portable placeholders. |

## Running the Agentic Development Phase from Scratch

To let a coding agent develop a COMPASS2 fine skill for one RoboMME-Plus task `<Task>` (e.g., `BinFill`, `<abbr>=bf`):

### 1. Prepare services

1. **Frozen $\pi_{0.5}$ policy server (`127.0.0.1:8001`):** serve [`Yinpei/pi05_baseline@80caa59a`](https://huggingface.co/Yinpei/pi05_baseline/tree/80caa59a) (`pi05_baseline/79999.zip`) using the RoboMME policy-learning websocket server.
2. **LLM broker (`http://127.0.0.1:8770`):** either run your own broker implementing `POST /call`, or run the included OpenAI-compatible shim in this repository (`compass2_plus/llm_shim.py`, which translates `POST /call` to OpenAI Chat Completions or Responses API using `COMPASS_LLM_BASE_URL`, `COMPASS_LLM_MODEL`, and `COMPASS_LLM_API_KEY`).
3. **Original RoboMME (unlimited offline dev/injection harness):** install the original RoboMME environment (`$EVAL_PYTHON`) and `ROBOMME_POLICY_REPO` (`robomme_policy_learning` with `third_party/robomme_benchmark`).

### 2. Create an isolated per-task dev workspace (`$DEV_DIR`)

Set up the workspace layout expected by `meta/SKILL.md` and `meta/brief_template.md`:

```text
$DEV_DIR/
  code/          # git init from meta/base_code/ (clean initial commit)
  docs/          # allowed RoboMME-Plus docs from RoboMME/robomme_benchmark:
                 #   PLUS_README.md, plus_training_data_format.md,
                 #   agentic_development.md, prompt_bundle/*.md
  demos/         # released Plus H5 demos for <Task> (Yinpei/robomme_plus_data_h5)
  tools/         # copy of harness/plus_sim_client/{plus_sim.py,wire.py}
  run/           # operator-managed Unix socket (sim.sock) for counted training starts
  work/          # starts.log, plus_start.sh, NOTES.md, FINAL.md, plus_runs/, ana/
```

**Operator-side training simulator server:** In RoboMME-Plus, counted training-seed rollouts (up to 10 starts per task) are managed outside the agent's workspace through RoboMME's `scripts/plus_eval/training.py` (`TrainingSession`) / `benchmark_io`.

- The agent's `code/sim/robomme/plus_episode.py` speaks the small Unix-socket RPC protocol implemented in `harness/plus_sim_client/{plus_sim.py,wire.py}` (`status`, `reset`, `observe`, `frames`, `step`, `close`), matching the server-side reply schema in `compass2_plus/sim_server.py`.
- You can either expose `TrainingSession` behind a socket server matching `compass2_plus/sim_server.py` (recommended for strict OS-sandbox containment, so the agent process never imports `robomme_plus`), or wire a thin adapter around `TrainingSession` for `plus_start.sh`.

### 3. Verify `meta/base_code/` before launching the agent

```bash
cd $DEV_DIR/code/sim/robomme
$EVAL_PYTHON tests/test_premises.py
$EVAL_PYTHON tests/test_field.py
$EVAL_PYTHON tests/test_shared_plus.py
```

All three NumPy-only unit test suites should pass on the clean base framework before any task is registered.

### 4. Launch the coding agent

Provide the coding agent with:
1. `meta/SKILL.md` (the task-agnostic meta skill), and
2. `meta/brief_template.md` instantiated with `<Task>`, `<abbr>`, and `$DEV_DIR`.

The agent follows milestones **M0–M7** (orient on docs -> study released demos -> reproduce on original RoboMME -> design field, premises, and evidence checks -> configure selective VLM compile/rebuild/look-and-answer calls -> validate on synthetic injection/stress suites -> spend counted Plus training starts sparingly -> freeze `<abbr>-c5-final` with `work/FINAL.md`).

Once frozen, the resulting `code/` tree plugs directly into `programs/<Task>/` and can be evaluated on all 50 held-out Plus test episodes via `compass2_plus/eval_plus.py` (see the root [README.md](../README.md#evaluate)).
