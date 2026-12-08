# Running COMPASS on RoboMME

This guide covers installing RoboMME, running a RoboMME task under a compiled task field, and developing the
fine skill of a task. It supports three levels of use, each building on the previous one:

| Level | You start from | What runs | What you get |
| --- | --- | --- | --- |
| **1. Run a fine skill** | An existing fine skill ([`skills/sim/robomme/<task>`](../../skills/README.md)) | One model call per layout, then the frozen policy under the field | Success table of the base policy and COMPASS, per-episode records and videos |
| **2. Develop a fine skill** | The benchmark layer ([`skills/sim/robomme`](../../skills/sim/robomme/SKILL.md)) | A coding agent explores one task and writes its skill | A new `skills/sim/robomme/<task>` and its task field |
| **3. Start from the paper** | The meta skill ([`skills/meta`](../../skills/meta/SKILL.md)) | A coding agent works with you from the paper and a new task | The task's fine skill, and first the benchmark layer when the benchmark is new |

The Colab notebook [`notebooks/compass_robomme.ipynb`](../../notebooks/compass_robomme.ipynb) walks through
the same three levels.

---

## 1. Requirements

The figures below were measured on our setup (Ubuntu 22.04, one RTX 4090).

| Resource | Measured use |
| --- | --- |
| GPU memory | 8.6 GB for the $\pi_{0.5}$ policy server, 0.7 GB per simulation worker |
| System memory | 4.7 GB for the policy server, about 3 GB per simulation worker |
| Disk | 11 GB checkpoint (plus 11.5 GB for the archive while unpacking), about 8 GB per Python environment (two environments) |
| Time per episode | 15-40 s of simulation; 12-18 s for the compile call of a layout |
| Accounts | An OpenAI API key (or a ChatGPT login) for the Codex CLI; for levels 2 and 3 also an Anthropic API key |

A GPU with 16 GB of memory runs the policy server and several simulation workers side by side.

## 2. Installation

RoboMME consists of two repositories and uses two Python environments, one for the policy and one for the
simulator, which communicate over a websocket. The steps below follow the RoboMME documentation.

```bash
# 2.1 Policy repository and policy environment (uv)
git clone https://github.com/RoboMME/robomme_policy_learning.git
cd robomme_policy_learning
sed -i 's#git@github.com:#https://github.com/#' .gitmodules   # clone the submodule over HTTPS
git submodule update --init                      # third_party/robomme_benchmark
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
export OPENPI_DATA_HOME=$PWD/.openpi             # cache directory of the policy code

# 2.2 Simulator environment (Python 3.11)
micromamba create -n robomme python=3.11 -y      # conda or venv work as well
micromamba activate robomme
pip install -r examples/robomme/requirements.txt
pip install -e third_party/robomme_benchmark
pip install -e packages/openpi-client
python examples/robomme/simple_test.py           # sanity check of the simulator

# 2.3 The pi0.5 baseline checkpoint (an 11.5 GB archive, 11 GB unpacked; needs git-lfs)
git clone https://huggingface.co/Yinpei/pi05_baseline runs/ckpts/pi05_baseline
uv run ./scripts/unzip_ckpt.py runs/ckpts
export ROBOMME_CKPT=$(find $PWD/runs/ckpts -type d -name 79999 | head -1)

# 2.4 The Codex CLI, used once per layout by the compile step
npm install -g @openai/codex
printenv OPENAI_API_KEY | codex login --with-api-key      # or: codex login
```

Then point this package at the installation:

```bash
cd <this repository>/sim/robomme
export ROBOMME_POLICY_REPO=/path/to/robomme_policy_learning
export ROBOMME_PYTHON=$(micromamba run -n robomme which python)
export COMPASS_SIM_RUNS=$PWD/runs                # run directories, layout dumps, logs (default)
```

The remaining environment variables are listed in
[`skills/sim/robomme/references/setup.md`](../../skills/sim/robomme/references/setup.md).

## 3. Policy Server

A single server serves every run and accepts several clients.

```bash
cd $ROBOMME_POLICY_REPO
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run scripts/serve_policy.py --seed=7 --port=8001 \
    policy:checkpoint --policy.dir=$ROBOMME_CKPT --policy.config=pi05_baseline
```

`XLA_PYTHON_CLIENT_PREALLOCATE=false` keeps JAX from reserving the whole GPU, so that the simulator can
share it. The server is ready once it reports that it is listening.

## 4. Level 1: Run a Fine Skill

A fine skill runs with three commands, `prepare.sh`, `compile_task.sh` and `arm.sh`, issued from
`sim/robomme`. The example runs PickXtimes on the twelve development episodes and summarizes three arms:

```bash
bash prepare.sh PickXtimes 0-11          # layout dumps: reset images, depth, 3D regions, numbered overlay
bash compile_task.sh PickXtimes 0-11     # one model decision per layout, before control
bash arm.sh PickXtimes 0-11 policy   pickxtimes_policy     # base policy
bash arm.sh PickXtimes 0-11 strict   pickxtimes_fixed      # COMPASS (fixed W_k)
bash arm.sh PickXtimes 0-11 contact  pickxtimes_adaptive   # COMPASS (adaptive W_k)
source paths.sh && $PY summary.py $O/pickxtimes_policy $O/pickxtimes_fixed $O/pickxtimes_adaptive
```

- `prepare.sh` writes the layout dumps to `$COMPASS_SIM_RUNS/resets/<Task>/ep<i>/`; `compile_task.sh` adds
  `compiled.json` to each and reports how many layouts have a model decision. No model is called after
  this step.
- Each run directory contains `runs.jsonl` (one line per episode: status, steps, chunk counts, ledger),
  `ep<i>_<mode>.json` (every chunk decision, the stage geometry, a per-step trace) and `ep<i>_<mode>.mp4`.
- `arm.sh` also accepts `language` (stage prompts only) and `waypoint` (stage goal as a waypoint, then the
  policy), the two interface variants of the paper. `heldout_arms.sh <Task> <tag>` runs every arm on the
  held-out episodes 12-49.
- PatternLock, RouteStick and VideoPlaceButton have their own compile command: use the commands under
  *Deliverable Format* in the skill of these tasks.

## 5. Level 2: Develop a Fine Skill

The benchmark layer is written for a coding agent. It states the ground rules, describes the field library
and the deliverable contract, and leaves the exploration of the task to the agent. Every RoboMME task has a
fine skill in this repository; to develop one from scratch, first move the task's `skills/sim/robomme/<task>/`,
`sim/robomme/tasks/<task>.py` and `sim/robomme/tools/<task>/` out of the checkout, so that the agent starts
from the benchmark layer alone. With Claude Code:

```bash
npm install -g @anthropic-ai/claude-code         # needs ANTHROPIC_API_KEY
cd <this repository>
claude -p "Read skills/sim/robomme/SKILL.md and follow it to develop the fine skill of the RoboMME task \
InsertPeg. The policy server is running on port 8001; the environment variables of sim/robomme are set. \
Work on development episodes 0-11 only and deliver the files the skill lists." \
    --model claude-opus-5-5 --permission-mode bypassPermissions
```

`bypassPermissions` lets the agent run commands without confirmation; use it only in a disposable
environment. To follow and steer the work, run Claude Code interactively (`claude`, without `-p`). Once the
agent has delivered the skill, run the held-out episodes yourself with `heldout_arms.sh`; the agent never
sees them.

The benchmark layer can also be followed by hand: read the task's rules in the benchmark source, run the base
policy, separate what is compiled before control from what is detected during it, write the stages, and
iterate on the development episodes.

## 6. Level 3: Start from the Paper

[`skills/meta/SKILL.md`](../../skills/meta/SKILL.md) takes the paper and a new task, in a simulation
benchmark or on a real robot where a frozen policy runs, and describes how an agent, working with you,
arrives at the task's fine skill. In a new environment, such as a benchmark without a benchmark layer, the
agent first builds that shared layer. The meta skill is meant for an interactive session, because several
decisions belong to the user (what counts as privileged information, how contact is shared, what is
reported):

```bash
cd <a checkout that contains the benchmark and skills/meta>
claude --model claude-fable-5-2
> Read skills/meta/SKILL.md. The benchmark is <name>, installed at <path>; its policy server runs on <port>.
```

## 7. Results

**Held-out success on RoboMME.** Each cell counts successes out of 38 held-out episodes (episodes 12-49 of
each task; 608 in total), with 1300 steps per episode, the $\pi_{0.5}$ policy and the compile model
`gpt-6.1-sol`. The columns are the arms of `heldout_arms.sh` (`policy`, `language`, `waypoint`, `strict`,
`contact`, and `empty` where the task has it).

| Task | Base policy | COMPASS-language | COMPASS-waypoint | COMPASS (fixed $W_k$) | COMPASS (adaptive $W_k$) | COMPASS (empty $W_k$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PickXtimes | 12 | 18 | 20 | 33 | 36 | |
| BinFill | 9 | 13 | 33 | 38 | 38 | |
| SwingXtimes | 15 | 26 | 4 | 38 | 38 | |
| StopCube † | 2 | 10 | 0 | 15 | 34 | 38 |
| PickHighlight | 9 | 7 | 8 | 36 | 37 | |
| VideoUnmask | 12 | 8 | 15 | 36 | 36 | |
| VideoUnmaskSwap | 6 | 6 | 13 | 32 | 32 | |
| ButtonUnmask | 10 | 8 | 2 | 30 | 38 | |
| ButtonUnmaskSwap † | 3 | 3 | 6 | 35 | 36 | |
| VideoRepick | 0 | 4 | 29 | 37 | 35 | |
| VideoPlaceButton | 7 | 7 | 36 | 38 | 38 | |
| VideoPlaceOrder | 8 | 12 | 38 | 38 | 38 | |
| MoveCube | 10 | 13 | 23 | 29 | 30 | |
| InsertPeg | 0 | 0 | 10 | 10 | 8 | 17 |
| PatternLock | 2 | 0 | 38 | 38 | 38 | |
| RouteStick | 3 | 4 | 32 | 36 | 36 | |
| **Total (of 608)** | **108 (17.8%)** | **139 (22.9%)** | **307 (50.5%)** | **519 (85.4%)** | **548 (90.1%)** | |

- Each cell is a single run. The policy samples its actions, so a rerun differs by a few episodes per cell.
- † The skills of these tasks were revised after a first evaluation on these episodes.

## 8. Cost

Token use was measured while this package was built and is priced at list prices (USD per million tokens:
GPT-6.1 Sol 2 input / 10 output; Claude Opus 5.5 4 / 20, cache read 0.20; Claude Fable 5.2 8 / 40, cache
read 0.20). Prices change; check the providers' pricing pages.

| Level | Model | Measured use | Cost at list price | Wall time |
| --- | --- | --- | --- | --- |
| 1. Run a fine skill | GPT-6.1 Sol, one call per layout | 18-28k input and 30-250 output tokens per layout | about $0.04-0.06 per layout; $0.5-0.7 for 12 layouts, $2-3 for 50 | 12-18 s per layout, plus simulation |
| 2. Develop a fine skill | Claude Opus 5.5, one agent per task | about 0.08M output, 13-19M cached input and 0.25M cache-write tokens per task | about $5-10 per task, more for the hardest tasks | 10-70 minutes per task |
| 3. Start from the paper | Claude Fable 5.2 with Opus 5.5 agents for single tasks | Whole RoboMME bring-up: environment, field runtime, benchmark layer, sixteen tasks | about $500 in total (about $330 Fable, $180 Opus) | Two days, interactive |

Level 3 was measured once, on the bring-up of this benchmark, and includes everything built along the way;
treat it as an order of magnitude. Simulation and policy inference run locally and are not billed.

## 9. Troubleshooting

- **Rendering fails on a headless machine.** The simulator renders with Vulkan. Install the NVIDIA Vulkan
  ICD (`libvulkan1` and the driver's `nvidia_icd.json`) and run `examples/robomme/simple_test.py` first.
- **The GPU runs out of memory when the simulator starts.** Start the policy server with
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`; on a machine with several GPUs, pin it to one with
  `CUDA_VISIBLE_DEVICES`.
- **`compile_task.sh` reports fewer decisions than layouts.** A model call failed or timed out; the layout
  has no `compiled.json` and the runners skip it. Run the command again: it only redoes missing layouts.
  `COMPILE_JOBS` limits the number of parallel calls (default 3).
- **A run stops with "reset scene differs from the compiled one".** The layout dump is older than the
  simulator state; run `prepare.sh` and `compile_task.sh` again for that episode.
