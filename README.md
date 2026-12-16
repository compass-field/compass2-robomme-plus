# COMPASS2-High (`compass2-high-v1`) on RoboMME-Plus: frozen task programs

This repository packages the COMPASS2 method as evaluated on RoboMME-Plus
(`Hybrid` setting, 10 rollouts per task, independent from-scratch run `compass2-high-v4-r10` using the task-agnostic `compass2-meta-v4-high` meta skill): one framework entry point that maps a Plus
task name to the frozen program of that task, and the 16 frozen programs themselves.

## Layout

| Path | Contents |
| --- | --- |
| `compass2_plus/` | Framework: task registry (`tasks.py`), dispatcher (`dispatch.py`), evaluation driver (`eval_plus.py`), study freezing (`freeze_study.py`), one-episode simulator server (`sim_server.py`), LLM broker shim (`llm_shim.py`), git tree hashing (`treehash.py`) |
| `programs/<Task>/` | The complete tree of the task's frozen COMPASS2 tag, byte-exact (16 directories) |
| `meta/` | Task-agnostic development kit: portable meta skill (`meta/SKILL.md`), per-task brief template (`meta/brief_template.md`), clean base framework (`meta/base_code/`, `compass2-base-v2`), and quickstart (`meta/README.md`) |
| `harness/plus_sim_client/` | `plus_sim.py`, `wire.py`: the PlusSim socket client loaded via `PLUS_SIM_TOOLS` |
| `MANIFEST.json` | Per task: tag, commit, git tree id, entry point; variants of the shared COMPASS2 core files |
| `tools/verify_programs.py` | Checks every program against its frozen tag |
| `tests/test_llm_shim.py` | Offline unit tests of the LLM shim, dispatcher, worker port pool, and simulator server cleanup |
| `requirements.txt` | Python package requirements for the policy execution environment |
| `LICENSE` | MIT License |

## Why each task carries its own copy of the framework core

The 16 tasks were developed in separate branches of one COMPASS2 code base and frozen
at different commits. The shared core modules (`field.py`, `runtime.py`,
`plus_episode.py`, ...) therefore differ between some tasks (see `core_variants` in
`MANIFEST.json`). To keep every task's behaviour exactly that of its frozen tag, nothing
was merged or edited: `programs/<Task>/` is the tag's full tree, including its own copy
of the core, and the task's entry point runs inside it. All in-repo imports and data
paths of the frozen code are relative to that tree.

| Task | Tag | Commit | Entry point (in `programs/<Task>/sim/robomme/`) |
| --- | --- | --- | --- |
| BinFill | bf-c5-final | 4e28468e1a | `plus_run.py --task BinFill` |
| ButtonUnmask | bu-c5-final | 55814c8afa | `plus_run.py --task ButtonUnmask` |
| ButtonUnmaskSwap | bus-c5-final | ed77f0f446 | `plus_run.py --task ButtonUnmaskSwap` |
| InsertPeg | ip-c5-final | b17e45d9c1 | `plus_run.py --task InsertPeg` |
| MoveCube | mc-c5-final | 47e11a939e | `plus_run.py --task MoveCube` |
| PatternLock | pl-c5-final | 858fe29f4c | `plus_run.py --task PatternLock` |
| PickHighlight | ph-c5-final | 57d51dd6ae | `plus_run.py --task PickHighlight` |
| PickXtimes | px-c5-final | f323e11803 | `plus_run.py --task PickXtimes` |
| RouteStick | rs-c5-final | e55f6685c3 | `plus_run.py --task RouteStick` |
| StopCube | sc-c5-final | d923557db6 | `plus_run.py --task StopCube` |
| SwingXtimes | sx-c5-final | 69848a9be2 | `plus_run.py --task SwingXtimes` |
| VideoPlaceButton | vpb-c5-final | 9116427c6c | `plus_run.py --task VideoPlaceButton` |
| VideoPlaceOrder | vpo-c5-final | 5973a1b2ef | `plus_run.py --task VideoPlaceOrder` |
| VideoRepick | vr-c5-final | 05b8771744 | `plus_run.py --task VideoRepick` |
| VideoUnmask | vu-c5-final | 3bd732672e | `plus_run.py --task VideoUnmask` |
| VideoUnmaskSwap | vus-c5-final | dace79b4f1 | `plus_run.py --task VideoUnmaskSwap` |

## Verify

```bash
python3 tools/verify_programs.py                       # check disk and HEAD against MANIFEST.json
python3 -m unittest discover -s tests -v               # offline unit tests
```

A program passes when its directory hashes to the git tree id of its frozen tag
(same file set, bytes and executable bits). The dispatcher repeats this check for the
task before every run.

## Dependencies

Two Python 3.11 environments (which may be the same interpreter if all packages are installed together):

1. **Simulator environment (`--sim-python`):** the `robomme_plus` environment from `RoboMME/robomme_benchmark` (`Python 3.11`, `torch 2.9.1`, `mani_skill 3.0.0b21`, `robomme_plus`).
2. **Policy environment (`--policy-python`):** the RoboMME evaluation environment (`Python 3.11`, `mani_skill 3.0.0b21`, `mplib`, `sapien`, `robomme`, `openpi-client` from `robomme_policy_learning`) plus the packages in `requirements.txt` (`pip install -r requirements.txt`).

## Evaluate

COMPASS2 is an agentic method: each task's program runs its own control loop and reaches
the simulator through a small socket client (`PlusSim`: `reset`, `frames`, `step`, `close`).
`compass2_plus.eval_plus` runs, for every test episode, a fresh one-episode simulator server
(`compass2_plus/sim_server.py`) and a fresh method process (the dispatcher starting the task's
program). The `plus` backend builds the episode with the official `benchmark_io` `Episode`
(`robomme_plus.BenchmarkEnvBuilder(task, dataset="test", action_space="joint_angle")`) under a
frozen `benchmark_io` `EvaluationStudy`, which hands out each test episode once.
Success is the benchmark's first terminal status (`success`); failures, timeouts and errors stay
in the denominator. Episodes are never retried.

1. **Freeze an evaluation study** (records the SHA-256 of every file under `programs/` and the 800 test episodes; when `--dev-study` is omitted, an empty reference `Study` is created automatically next to `--root` for external evaluation):

```bash
export ROBOMME_PLUS_REPO=<ROBOMME_BENCHMARK_DIR>
$PLUS_PY compass2_plus/freeze_study.py --root runs/evaluation_study
```

2. **Run the 800-episode evaluation:**

```bash
export ROBOMME_PLUS_REPO=<ROBOMME_BENCHMARK_DIR>
export ROBOMME_POLICY_REPO=<ROBOMME_POLICY_LEARNING_DIR>
export COMPASS_POLICY_SERVER=127.0.0.1:8001                 # pi0.5 websocket server (comma-separated for --workers > 1)
export COMPASS_LLM_BASE_URL=https://api.openai.com/v1       # OpenAI-compatible endpoint
export COMPASS_LLM_MODEL=gpt-6.1-sol
export COMPASS_LLM_API_KEY=<YOUR_API_KEY>                   # never logged
python -m compass2_plus.eval_plus --backend plus --study runs/evaluation_study \
  --tasks all --episodes 0-49 --out runs/plus_test --sim-python $PLUS_PY --policy-python $EVAL_PY
```

Outputs: `runs/plus_test/results.jsonl` (one row per episode), `summary.json`,
`llm_calls.jsonl` (every model call with token usage), and per episode
`<Task>/ep<i>/` with the program's logs and `benchmark_outcome.json`.

### Services

| Service | Variables | Default |
| --- | --- | --- |
| pi0.5 policy server | `COMPASS_POLICY_SERVER=host:port[,host2:port2,...]`; remote hosts are forwarded locally. Because pi0.5 resets server state per episode, `--workers N` requires `N` endpoints | `127.0.0.1:8001` |
| LLM, OpenAI-compatible | `COMPASS_LLM_BASE_URL`, `COMPASS_LLM_MODEL`, `COMPASS_LLM_API_KEY` (or `OPENAI_API_KEY`), `COMPASS_LLM_API` (`auto`/`chat`/`responses`), `COMPASS_LLM_EFFORT` (`request`/`none`/value), `COMPASS_LLM_STRICT` (1/0), `COMPASS_LLM_SANITIZE_SCHEMA` (`auto`/`always`/`never`) | used when `COMPASS_LLM_BASE_URL` is set (`--llm openai`) |
| LLM, development broker | `COMPASS_LLM_BROKER` | `http://127.0.0.1:8770` (`--llm broker`) |
| Compile calls | `COMPILE_TIMEOUT`, `COMPILE_RETRIES` | 150 s, 3 |

The programs make every model call through the broker protocol (`POST /call`).
In `openai` mode, `eval_plus` runs `compass2_plus/llm_shim.py` in-process: it answers that
protocol and calls Chat Completions (or falls back automatically to `/responses` when `COMPASS_LLM_API=auto`
and the model requires the Responses API) with the prompt, the images inline as base64 data
URLs, the program's JSON schema, and its reasoning effort.
`--llm shim-broker` sends the same shim to another broker (`COMPASS_LLM_UPSTREAM`).
The frozen development and test runs used `gpt-6.1-sol` at the effort each program requests.

The pi0.5 checkpoint is the official RoboMME release
[`Yinpei/pi05_baseline`](https://huggingface.co/Yinpei/pi05_baseline/tree/80caa59a) (revision `80caa59a`, file
`pi05_baseline/79999.zip`): config `pi05_baseline`, training step 79999. No COMPASS2-specific
weights exist. Serve it with the RoboMME policy-learning repository's websocket server.
The programs connect to `127.0.0.1`; a remote server is reached via the forwarder that `eval_plus` starts.

### Smoke test on the original RoboMME

`--backend robomme` serves episodes of the original RoboMME simulator through the same server
and observation format (`benchmark_io.episode.public_frames`), with no Plus code, episode or
ledger involved:

```bash
export ROBOMME_PLUS_REPO=<ROBOMME_BENCHMARK_DIR>
export ROBOMME_POLICY_REPO=<ROBOMME_POLICY_LEARNING_DIR>
python -m compass2_plus.eval_plus --backend robomme --tasks RouteStick,PatternLock --episodes 0 \
  --max-steps 500 --out runs/smoke --sim-python $EVAL_PY --policy-python $EVAL_PY
```

## Run one episode

```bash
python -m compass2_plus.dispatch list
PLUS_SIM_SOCKET=runs/sim.sock ROBOMME_POLICY_REPO=<ROBOMME_POLICY_LEARNING_DIR> \
  python -m compass2_plus.dispatch run BinFill --episode 0 --out runs/ep0
```

`run` reproduces the frozen test runs' command and environment; `python -m
compass2_plus.dispatch --help` and the module docstring list every variable and its
default (pi0.5 server port 8001, compile-LLM broker `http://127.0.0.1:8770`, model
`gpt-6.1-sol`, 150 s timeout, 3 retries). Use the interpreter of the RoboMME
evaluation environment (Python 3.11 with ManiSkill, numpy, the openpi client).

## Develop from scratch with the meta skill

To reproduce or run the open agentic development phase on any RoboMME-Plus task starting from the task-agnostic meta
skill (`compass2-meta-v4-high`) and empty base framework (`compass2-base-v2`), see [meta/README.md](meta/README.md) and
[meta/SKILL.md](meta/SKILL.md).

## License

Released under the [MIT License](LICENSE).
