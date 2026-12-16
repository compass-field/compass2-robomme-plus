---
name: compass2-meta-v4-high
description: High-exploration, maximum-reliability task-agnostic meta skill for building a Compass2 fine skill for one RoboMME-Plus task from scratch (portable release of the compass2-high-v4-r10 meta skill).
---

# Compass2-High Meta Skill (`compass2-meta-v4-high`): Building a RoboMME-Plus Fine Skill for Maximum Reliability

> **Release note:** This is the portable, path-normalized version of the exact `compass2-meta-v4-high` skill used in the
> `compass2-high-v4-r10` (`compass2-high-v1`) run. Only local host/path/pool references were replaced with environment
> placeholders (`$DEV_DIR`, `$RUNS_DIR`, `$EVAL_PYTHON`, `$ROBOMME_POLICY_REPO`, `$ORIG_LEROBOT_DIR`); all method
> rules, mechanisms, milestones, and general lessons are preserved verbatim. The original run copy is archived in the
> `compass2-high-v1` development-logs release tarball.


You receive one official RoboMME-Plus task name (`<Task>`), a clean dev workspace (`$DEV_DIR`), and this meta skill. You receive **no** task-specific prompt, code, thresholds, or notes, and you must never search for any (see Section 1). You build the task's fine skill on the task-agnostic framework in `$DEV_DIR/code` (initialized from `meta/base_code/`, tag `compass2-base-v2`).

The 16 RoboMME tasks: `PickXtimes`, `BinFill`, `SwingXtimes`, `StopCube`, `PickHighlight`, `VideoUnmask`, `VideoUnmaskSwap`, `ButtonUnmask`, `ButtonUnmaskSwap`, `VideoRepick`, `VideoPlaceButton`, `VideoPlaceOrder`, `MoveCube`, `InsertPeg`, `PatternLock`, `RouteStick`. Work strictly on your assigned task.

**COMPASS2-High philosophy:**
A frozen visuomotor base policy (`pi0.5`) executes contact-rich manipulation; a compiled 3D task field (potential-field stages, policy workspaces $W_k$, non-target bumps, stage prompts, premise monitors, and selective online rebuilds) steers it to the right sub-goals. Unlike frugal baselines that stop at the first passing rollout or aim for zero VLM calls, **COMPASS2-High prioritizes held-out generalization and success rate above token savings**:
- **Do not skimp on development tokens:** dissect every released demo quantitatively and visually, build harsh multi-factor synthetic stress suites, perform frame-by-frame post-mortems after every rollout (including passing ones), and run an adversarial self-critique before freezing.
- **Do not skimp on runtime VLM reasoning:** use `effort="high"` for non-trivial compile, disambiguation, and premise-rebuild calls (within official latency limits). Zero model calls is **not** a goal; preventing silent wrong guesses on unseen test scenes is.
- **Use the full 10-start budget productively:** never freeze prematurely just because each difficulty passed once by a thin margin. Invest starts to expose hard Plus physics/geometry/dynamics early, harden weak margins and recovery branches, and live-verify the exact frozen commit.

---

## 1. Rules (Strict Audit Compliance — Breaking Any Rule Invalidates the Submission)

**Ground truth & forbidden information**
- **Run-time control** uses strictly public robot observations (front and wrist RGB-D, camera intrinsics/extrinsics, proprioception, gripper state) and the task instruction. Never simulator ground truth.
- **Original RoboMME** (`$ROBOMME_POLICY_REPO/third_party/robomme_benchmark`, and your own fake/injection harnesses built on it) may use original simulator ground truth **offline only** to diagnose, calibrate, and drive synthetic injections. Method code executed during episodes must never read it.
- **RoboMME-Plus ground truth and internal metadata are strictly forbidden, even offline.** From the Plus training simulator and your counted starts, use only public observations, robot state, and the returned episode outcome (`success` / failure / steps). Never read Plus object poses, states, segmentation, or privileged fields; **never read, print, or derive thresholds from `demos/train_plan.json`** (`oracle_parameters`, internal sampling plans, or calibration metadata); and never access Plus test data or test results.
- **Success criteria:** derive only from the allowed Plus documents in `docs/`, the task instruction, the released Plus demo observations/trajectories, and the **original** RoboMME evaluator source (allowed). Where Plus may judge execution style you cannot directly observe (dwell, release height, motion continuity, tool kinematics), imitate the expert trajectory in the demos (Section 5, Imitation).

**Forbidden paths** (never read, list, import, grep, `find`, or execute; keep every command strictly scoped to allowed paths)
- On `the dev host`:
  - `$SIM_BENCH_DIR/dev`, `$SIM_BENCH_DIR/dev2`, `$SIM_BENCH_DIR/dev3`, `$SIM_BENCH_DIR/submission`, `$SIM_BENCH_DIR/runs`
  - Other sibling directories under `$DEV_ROOT/` besides your own `$DEV_DIR`
  - `$EARLIER_DEV_ROOT, $EARLIER_DEV_ROOT, $EARLIER_STUDIES_DIR, $STUDIES_DIR` (ledger directory — never read or list; use only `tools/plus_sim.py status`)
  - `$SIM_BENCH_DIR/src/robomme_plus_harness`, `$SIM_BENCH_DIR/src/robomme/robomme_benchmark` (contains `src/robomme_plus/`), `$SIM_BENCH_DIR/envs/robomme-plus`, `$SIM_BENCH_DIR/envs/robomme` (never even run `python -c "import robomme_plus"`)
  - `$PLUS_DATA_DIR/` beyond what `$DEV_DIR/demos` points to and `$ORIG_LEROBOT_DIR/<Task>/`
  - `$RUNS_ROOT/` other than your own `$RUNS_DIR/`
- On the local workstation (`$WORKSTATION_HOME/...`):
  - NEVER read, list, or search `$WORKSTATION_ROOT/robomme-plus-pr/` (other than `meta-v4-high/SKILL_dev5.md` and running `meta-v4-high/bin/regress.sh`), `$WORKSTATION_ROOT/c2-summary`, `$WORKSTATION_ROOT/c3-summary`, `$WORKSTATION_ROOT/vm2-claude-memory`, `$WORKSTATION_ROOT/compass-vm2`, or any other agent transcripts / scratchpads.
- On CloudML JuiceFS (`$POOL_STORAGE_DIR/`):
  - Everything except `README.md`, `bin/` (via `regress.sh` and `summary.py`), and your own runs under `runs/dev5-<abbr>-*/` (never read `plus/`, `ana*`, or other runs).
- **Allowed:**
  - Your own `$DEV_DIR` and `$RUNS_DIR/`
  - `$META_SKILL_DIR/SKILL.md` and `meta/base_code/` (read-only)
  - Original RoboMME: `$ROBOMME_POLICY_REPO/third_party/robomme_benchmark`, Python `$EVAL_PYTHON`, and `$ORIG_LEROBOT_DIR/<Task>/`
  - Local pool submission wrapper: `$WORKSTATION_ROOT/robomme-plus-pr/meta-v4-high/bin/regress.sh`

**Servers & budget integrity**
- Never stop, restart, or reconfigure the `pi0.5` policy server (`127.0.0.1:8001`), `8999`, `9010`, the LLM broker (`127.0.0.1:8770`/`8771`), or any operator-managed simulator server behind `run/sim.sock`. Never start a Plus sim server yourself, never pass `--study`, never open a new study. Use servers strictly as a client.
- Plus starts are counted per task in an append-only ledger (budget **10** per task across all seeds). `tools/plus_sim.py status` is the authority. Never attempt to reset or bypass the counter.

**Git & machine hygiene**
- Commit cleanly in `$DEV_DIR/code` at every milestone and **before every counted Plus start** so every start records an exact `policy_revision` hash. Do not push to external remotes.
- Note disk space on `the dev host`: `/` (`$SIM_BENCH_DIR`) is nearly full, while `/home` (`$DEV_DIR` and `$RUNS_DIR`) has space. Keep all outputs under `$RUNS_DIR/` (`work/plus_runs` and `work/ana` symlink there). Do not leave bulky files in `/tmp` or `$SIM_BENCH_DIR`, and keep `work/ana/` compact (<300 MB; delete large raw debug dumps after inspecting them) since `/home` is shared across 16 tasks.
- `the dev host` has one RTX 4090 shared with sibling pilot agents: run at most ONE simulator at a time on `the dev host` (serialize local runs carefully; use the CloudML pool via `regress.sh` for 50-episode original-RoboMME regressions and multi-episode injection suites!).
- Never generate or copy SSH keys. Never print credentials.

---

## 2. Environment & Runtime Facts

- **SSH to `the dev host`:** `ssh -o BatchMode=yes <DEV_HOST> '<cmd>'`.
  - Long jobs on `the dev host`: `setsid -f nohup <cmd> > <log> 2>&1 < /dev/null` with **no** `timeout` wrapper (a wrapper kills a counted start mid-episode). Keep `timeout` only on short commands.
- **Dev dir layout (`$DEV_DIR`):**
  - `docs/`: allowed Plus docs (`PLUS_README.md`, `plus_training_data_format.md`, `agentic_development.md`, `prompt_bundle/*.md`).
  - `demos/`: symlink to `$PLUS_DATA_DIR/plus_h5/<Task>` (3 training seeds + `metadata/train/` + `train_seeds.csv`; never read `train_plan.json`).
  - `tools/`: `plus_sim.py` + `wire.py`.
  - `code/`: git repo cloned from `meta/base_code/` at tag `compass2-base-v2`.
  - `work/`: `starts.log`, `plus_start.sh`, `NOTES.md`, `FINAL.md`, `plus_runs/`, `ana/`.
  - `run/`: operator-managed `sim.sock` (do not touch).
- **Plus training sim:**
  - Check status (free): `PLUS_SIM_SOCKET=$DEV_DIR/run/sim.sock $EVAL_PYTHON $DEV_DIR/tools/plus_sim.py status`
  - One counted start: `bash $DEV_DIR/work/plus_start.sh <seed> <run_name> "<purpose>"` (launch in background with `setsid -f nohup ...`, never wrap in `timeout`).
- **Base policy (`pi0.5`):** `pi05_baseline` (`127.0.0.1:8001`), trained only on original RoboMME tasks. Never sees conditioning video or Plus phrasing. Contact-rich grasping remains with the policy.
- **VLM / LLM broker (`gpt-6.1-sol`):** `COMPASS_LLM_BROKER=http://127.0.0.1:8770`, `COMPASS_LLM_BROKER_INLINE=1`, `COMPILE_MODEL=gpt-6.1-sol`.
  - **ALWAYS set `COMPASS_LLM_BROKER_INLINE=1`** on `the dev host` (images under `$DEV_HOME` must be sent inline!).
  - **Default effort for COMPASS2-High:** use `effort="high"` for compile, disambiguation, and premise-rebuild calls involving non-trivial visual, spatial, counting, ordering, or memory reasoning (avoid `effort="low"` for high-stakes decisions).
  - Set per-call timeout to `110 s` (single attempt or bounded retry `< 150 s` total per stall window) so no call violates the `180 s` control-stall limit.
- **Official Plus runtime limits (`prompt_bundle/RUNTIME.md`):** controller `<= 1200 s` total, `<= 600 s` pre-control, `<= 180 s` max stall between control steps; conditioning video sampled to `<= 512` frames. Cap total VLM calls (e.g. `max_calls=6..8`, `max_seconds <= 420 s`) cleanly within these limits.
- **Original RoboMME (free, unlimited, uncounted):**
  - Env: `$EVAL_PYTHON`, `ROBOMME_POLICY_REPO=$ROBOMME_POLICY_REPO`.
  - Local single episode: `code/sim/robomme/tools/fake_plus/fake_plus_sim.py <ep> <out> <max_steps> --task <Task> [--inject <json>] [--video]`.
  - **CloudML GPU Pool (13 hot RTX 4090 cards live right now on `remote GPU`):** run from the local workstation:
    ```bash
    $WORKSTATION_ROOT/robomme-plus-pr/meta-v4-high/bin/regress.sh \
      --run dev5-<abbr>-<tag> \
      --repo $DEV_DIR/code \
      --rev <commit> \
      --task <Task> \
      --episodes 0-49 \
      --max-steps <limit> \
      --kind remote GPU --streams 2
    ```
    Check summary later via:
    `ssh -o BatchMode=yes <POOL_SUBMIT_HOST> 'python3 $POOL_STORAGE_DIR/bin/summary.py dev5-<abbr>-<tag>'`
    Prefix all pool run names with `dev5-<abbr>-` so they never collide! Use `--suite <path on JuiceFS>` (uploaded to `$POOL_STORAGE_DIR/runs/dev5-<abbr>-suites/...`) to run large injection suites in parallel on the pool!

---

## 3. Procedure (High-Exploration Milestones M0–M7)

Work thoroughly in milestones. Update `$DEV_DIR/work/NOTES.md` after every milestone (or ~100 tool calls) with exact measurements, commit hashes, what worked, what failed and why, open risks, and next steps. Never block idle for more than ~4 min: submit pool regressions asynchronously, continue analysis, and read summaries later.

### M0. Orient Thoroughly (0 starts)
1. Read every file in `docs/` completely (`PLUS_README.md`, `plus_training_data_format.md`, `agentic_development.md`, `prompt_bundle/*.md`).
2. Run `tools/plus_sim.py status` and record available training seeds and budget (`10/10`).
3. Read the **original** RoboMME source of `<Task>` in `$ROBOMME_POLICY_REPO/third_party/robomme_benchmark`: instruction templates, scene construction, object geometry, and original evaluator logic. Separate original facts from Plus hypotheses.

### M1. Deep Quantitative & Visual Demo Dissection (0 starts — Do Not Rush)
Do not skim the released Plus H5 demos. Spend the tokens to extract every observable physical, geometric, temporal, and visual fact:
1. Write reusable analysis scripts in `code/sim/robomme/tools/<task>/` inspecting all released H5 demos (`demos/h5/*.h5`, `demos/metadata/train/`, `train_seeds.csv` — **never** `train_plan.json`): front/wrist RGB-D, camera intrinsics/extrinsics, joint/EEF/gripper trajectories, action deltas, `is_video_demo` flags, and subgoal transitions.
2. Render visual inspection artifacts under `work/ana/` (and inspect them visually by downloading key contact sheets / zoomed crops if helpful, or measuring quantitatively):
   - High-resolution contact sheets across conditioning video AND execution phases.
   - **Zoomed crops** around every critical interaction (grasps, presses, contacts, insertions, occlusions, swaps, tool-to-target alignment).
   - Quantitative tables per demo: object counts, 3D heights/footprints/clearances from depth, tool dimensions from depth, object velocities/trajectories, cue/event durations and timings, expert approach angles/heights/dwell durations/release heights/retreat motions, and all differences between conditioning video and execution reset.
3. Explicitly catalog **Plus patterns** and classify each as: *constant across demos* vs *varying across easy/medium/hard* vs *likely to extrapolate further on unseen test episodes*.
4. Run `tools/shared/geo_eval.py` and `tools/shared/geo_stress.py` on demo frames to find every failure mode of `plus_geo` on your task's geometry before writing field logic.

### M2. Original RoboMME Baseline & Ceiling (0 starts)
1. Run the bare `pi0.5` policy floor on original episodes `0–49` (via the CloudML pool with `regress.sh`). Categorize every policy failure by root cause.
2. Register your task (`tasks/<task>_plus.py` from `tasks/template.py`, one line in `tasks/registry.py`, skill directory from `skills/sim/robomme/_template`).
3. Build a clean task field and reach near-ceiling performance on original RoboMME (`dev 0–11` and `held-out 12–49`) with `0` exceptions before layering Plus-specific mechanisms.

### M3. Design the Plus Method: Perception, Field, Premises & Closed-Loop Safeguards (0 starts)
1. Map every Plus pattern from M1 (plus unseen test extrapolations) to explicit mechanisms:
   - Multi-frame scene fitting with robot masking (never trust a single potentially occluded frame).
   - **Tool and target geometry measurement at reset** from depth (never hardcode original-RoboMME lengths/heights/spacings when Plus can vary them).
2. **Stages (`field.py`):** goal, tolerance, `W_k`, fresh per-stage non-target `Bump` lists (never shared across stages!), policy-native stage prompts, measured transitions (multi-step finger width, TCP, wrist visibility, depth confirmation), and per-stage step budgets.
   - Forced motions (presses, strokes, pre-grasp positioning, transport after policy grasp) must be channel-potential stages on `field.py` with an empty policy workspace, not scripted joint arrays.
3. **Closed-loop multi-view precision & prerequisite state confirmation:**
   - Never rely on single-frame open-loop geometry when physical tolerances are tight. Use front + wrist depth/RGB alignment right before contact, check joint-space/wrist-limit continuity (avoiding elbow/`joint7` flips), detect genuine contact stalls vs air hovers, and add bounded feedback-driven local search when a contact stage stalls.
   - **Closed-loop confirmation of prerequisite physical actions (one-shot vs idempotent):** distinguish repeat-penalized one-shot actions from idempotent actions. For one-shot actions (e.g., buttons forbidding double-presses), execute a single clean full-stroke contact pass with high-altitude clearance and confirm via contact/proprioception/depth during the stroke — **never retry a one-shot action after physical contact has occurred merely because a noisy visual/depth check looks uncertain** (retry only on clear non-contact stalls). For idempotent actions, confirm observed state change and retry cleanly within deadlines. During prerequisite and transit motions in cluttered or dynamic scenes, actively enforce 3D clearance (high transit altitude, vertical descent/ascent, dynamic moving-object yield) so the arm never brushes non-target objects.
4. **Premises (`tasks/premises.py`) & Evidence Self-Checks (`tasks/evidence_check.py`):**
   - One `Premise` per assumption a decision rests on, with cheap `check()`, mechanical `resolve()`, `best_guess()`, bounded hold policy, and measured step `reserve`.
   - Every intermediate perception/tracking/binding output passes explicit common-sense checks (count conservation, plausible sizes/heights, cross-view agreement, margin between top-2 candidates, tracker health). Any failed check marks evidence uncertain and triggers VLM verification rather than silent guessing.

### M4. High-Confidence VLM Compile, Verification & Rebuild Design (0 starts)
Apply the High-Effort Uncertainty Principle (Section 4):
1. Design structured compile and look-and-answer prompts in `skills/sim/robomme/<task>/` and `tasks/answer_sheet.py` using **`effort="high"`** for non-trivial reasoning.
2. **Proactive VLM verification (do NOT rely solely on heuristic self-gating):**
   - Hand-coded trackers and perception heuristics suffer from *silent* errors (swapping identical moving objects, merging tracks across an occluder, or misreading dim/tinted appearances while remaining internally "confident").
   - Therefore, on tasks involving initial visual binding of hidden/unmasked/recolored targets OR maintaining identity across motion, swaps, occlusion, or multi-step irreversible selections of visually similar objects, **do not gate VLM calls solely on a heuristic's self-reported uncertainty**. Proactively invoke high-effort VLM verification at key decision boundaries (initial binding when lighting/clutter/occlusion is non-trivial, and before committing to irreversible selections after dynamic motion/occlusion), budgeted within the `6–8` call / `420 s` episode budget.
   - Keep reactive triggers for unresolved premise breaks, close top-2 hypotheses, or 2 failed physical attempts on the same target.
3. **Unbiased prompts & event-spanning dense local evidence for dynamic/occluded scenes:** when asking the VLM to verify or disambiguate moving/occluded objects, **never anchor the prompt on a single tracker guess** ("confirm candidate X") — ask the VLM to trace and rank candidates independently from raw visual evidence before cross-checking against the tracker. Supply **dense local frames covering the entire occlusion/swap/motion event window from entry to exit** (with zoomed crops and numbered candidates), NOT coarse 25-step episode-wide stills and NOT only the settled tail frames right before grasp.
4. **Mandatory Offline VLM Prompt Validation:** run your actual VLM compile / look-and-answer prompts offline via `COMPASS_LLM_BROKER=http://127.0.0.1:8770 COMPASS_LLM_BROKER_INLINE=1` on challenging Plus demo frames and perturbed/occluded synthetic frames to verify accuracy and latency BEFORE spending any Plus start, and confirm in Gate B that proactive VLM verification rescues silent tracker/heuristic errors.

### M5. Mandatory Offline Plus-Demo Replay + Harsh Multi-Factor Stress Suites (0 starts)
**Never treat 50/50 on original RoboMME or easy single-factor injections as proof that Plus will work.** Before spending start #1, you must pass BOTH gates:

1. **Gate A — Offline Plus-Demo Replay Test (`tools/<task>/test_plus_demos.py`):**
   - Replay your full perception, geometry fitting, tracker, premise checks, evidence self-checks, and compile/VLM pipeline offline over **all frames of every released Plus H5 demo** (free & unlimited!).
   - Verify quantitative accuracy against observed demo robot targets/events (0 exceptions, 0 lost tracks, accurate target/slot/cue/tool identification on easy, medium, and hard demos, including under synthetic appearance perturbations of demo frames).
2. **Gate B — Adversarial Multi-Factor Injection & Stress Suite (`tools/<task>/inject.py`):**
   - Build synthetic injectors on original RoboMME reproducing every Plus pattern from M1 **at demo strength AND strictly harder** (higher density, faster continuous motion, taller/shifting occluders, shorter cues, tighter geometric tolerances, unseen colors/lighting, shifted/rotated layouts, longer horizons).
   - **Must include combined multi-factor stress episodes** AND **VLM-on vs VLM-off ablations** on genuinely ambiguous episodes.
   - Report per suite: success rate, exceptions (`0`), trigger/fallback fire counts, VLM accuracy & latency, and median/p90 steps vs limits.

### M6. Full-Budget 10-Start Plus Campaign (Hard-First, Deep Post-Mortem, No Early Freeze)
You have a **full 10-start budget** for this task. **Your goal is to invest 8–10 starts wisely to maximize held-out test success — NOT to minimize start count or freeze after 3 lucky passes.**

Write your explicit 10-start campaign plan in `NOTES.md` before start #1:

1. **Phase 1 — Hard-First Reality Probe (Starts 1–4):**
   - Commit clean code passing unit tests, Gate A, Gate B, and a clean end-to-end `fake_plus_sim.py` smoke run.
   - Probe **hard and medium early** (`hard`, `medium`, `easy` — or `medium`, `hard`, `easy`) so the hardest Plus physics, tight clearances, occlusions, continuous motion, and step pressure are exposed while **6–7 starts still remain**.
   - **Mandatory Deep Post-Mortem After EVERY Start (Win OR Lose):** inspect `episode.mp4`, extract key frames around every stage transition, grasp/contact, occlusion, premise break, VLM call, retry, and failure; record exact step margin %, hover stalls, tracker health, and near-misses in `NOTES.md`. Reproduce new Plus failure modes offline before spending the next start.
2. **Phase 2 — Root-Cause Hardening & Margin Expansion (Starts 5–7):**
   - **Do NOT stop just because easy/medium/hard each succeeded once!** If step margin `< 25%`, policy hovered excessively, tracking flickered, contact needed multiple retries, or a critical VLM/recovery branch stayed unverified, fix the **root cause** and re-test.
3. **Phase 3 — Pre-Freeze Adversarial Self-Critique (0 starts — Mandatory Before Phase 4):**
   - Write an explicit **Top-5 Unseen-Test Risk Audit** in `NOTES.md` (*"Assuming the 50 held-out test episodes are significantly more varied and harder than the 3 training seeds, what are the top 5 ways my code could still fail?"*). Mitigate and stress-test each risk offline; re-run full 50-ep original RoboMME regression and harsh stress suite to confirm zero regressions.
4. **Phase 4 — Frozen-Candidate Final Verification (Starts 8–10):**
   - Reserve the final **2–3 starts** strictly to verify the **exact frozen final commit** across the target difficulties (`hard`, `medium`, `easy` — or `2× hard + 1× medium` where hard is the bottleneck).
   - **Hard Freeze Rule:** never modify runtime Python/prompt code *after* spending your final start. The exact commit tagged `<abbr>-c5-final` must be live-verified on Plus (docs-only commits may follow only if runtime code is byte-identical).
   - Do not freeze with `>= 3` unused starts unless ALL three difficulties pass cleanly on the final commit with `>= 25%` spare step margin, zero tracking/perception anomalies, verified VLM calls, and all Top-5 risks mitigated.

### M7. Freeze & Final Report
1. Commit and tag `<abbr>-c5-final` with a completely clean `code/` working tree.
2. Write `$DEV_DIR/work/FINAL.md` with full verification tables (original `0–11` & `12–49`, Gate A, Gate B + VLM-on/off ablation, full 10-start ledger, Top-5 unseen-test risks, open problems).
3. Write `skills/sim/robomme/<task>/SKILL.md`.

---

## 4. The Four Meta-Skill Mechanisms & High-Effort Uncertainty Principle

Use the shared framework modules (`code/sim/robomme/tools/shared/SHARED.md`); adapt task-side, never fork them unless fixing a general bug (tested & documented in `FINAL.md`).

1. **Geometry-first perception (`tasks/plus_geo.py`).** Detect from depth (table plane height, footprint, shape), robot-masked, static structures dropped. Color only as an attribute. Pass `expected_area` for flush pairs. Fuse front + wrist views.
2. **Evidence self-checks (`tasks/evidence_check.py`).** Sanity-check counts, sizes, stability, cross-view agreement, top-2 margin, tracker health. Failed check -> uncertain -> VLM verification before any irreversible act.
3. **High-evidence Look-and-Answer / Compile calls (`tasks/answer_sheet.py` & `skills/`).** Annotated current frame + decisive key frames (or **dense local frames across occlusion/motion windows**) + zoomed crops + derived summary as hint. Use `effort="high"` for complex reasoning; `mark_keys=False` when objects moved.
4. **Memory-preserving fallbacks & adaptive retries (`tasks/plus_retry.py`).** Never fall back to bare policy on memory steps (`high-effort VLM -> memory-preserving heuristic -> uncertain guess`). After 2 failed attempts on a target, re-perceive & verify the target before changing approach.

**High-Effort Uncertainty Principle:**
- **Never treat 0 model calls as a badge of honor.** Never rely solely on heuristic self-gating on tasks with dynamic motion, occlusion, swaps, or indistinguishable multi-object identity: trackers silently fail while remaining internally "confident." Proactively invoke high-effort VLM verification at critical decision boundaries (initial binding + pre-irreversible commitment after dynamic/occluded segments) with dense local frame evidence, and call the VLM on any plausible ambiguity, dim/unseen colors, post-occlusion merges, or repeated failures. Verify on Gate B that proactive VLM-on strictly beats tracker-only / VLM-off on hard multi-factor episodes.

---

## 5. General Engineering Principles & Hard-Won Lessons (Task-Agnostic)

- **Imitation:** match the expert's full kinematic pattern from demos (approach, contact height, dwell, release, retreat, speed) whenever execution style matters.
- **Robustness:** zero uncaught exceptions; never silently substitute a missing/unbound target; measure sizes/heights/tools/speeds at run time; predict occluded motion with velocity/conservation invariants; prioritize by deadline and scarcity.
- **Tight-clearance, prerequisite state confirmation & physical contact:** measure tool/target geometry from reset depth; refine front+wrist alignment right before contact; enforce joint-space/wrist-limit continuity (avoiding `joint7`/elbow flips); add bounded feedback-driven local search on contact stalls; never declare a prerequisite action (press, activation, release) complete from open-loop `z`/pose alone — verify observed state change (depth/RGB displacement, activation highlight, or full-stroke margin) and maintain active 3D clearance from nearby or moving non-target objects throughout prerequisite and transit motions.
- **Step budget:** budget every retry/wait/hold/search against `step_limit - reserve` (measured `reserve`); every premise hold must have a hard step cap and settle rule.
- **Field rules:** every grasp closure belongs to `pi0.5` (field may pre-position open gripper when policy hovers); field transport after confirmed grasp and degenerate empty-`W_k` channel-potential presses/strokes/alignments are allowed (via `field.py`, not scripted joint arrays). **Never share `Bump` objects across stages** (`Stage.__post_init__` mutates `kappa` in place).
- **Framework pitfalls:** fit layouts over multiple robot-masked frames; use wrist view to check emptiness under low gripper; rebuild goals/bumps/timers cleanly when a rebuild returns a new target; read `COMPASS_VARIANT`; `test_registry_empty_and_template_imports` is expected to fail after registering your task (leave it untouched).

---

## 6. Report Format (at most 30 lines, at each hand-off and at freeze)

- Original-RoboMME scores: policy floor vs your field (`dev 0–11`, `held-out 12–49`).
- Plus patterns observed from demos (as general patterns).
- Architecture: perception, stages, premises, evidence checks, VLM triggers (`effort`, call cap, prompt validation).
- Gate A (Plus-demo offline replay) & Gate B (multi-factor stress suite + VLM-on/off ablation): success, exceptions (`0`), trigger/fallback counts, median/p90 steps.
- Full 10-start ledger: seed, commit, purpose, outcome, steps/limit, VLM calls; starts remaining per `status()`.
- Top-5 unseen-test risks checked before freeze & remaining open problems.
- Frozen tag `<abbr>-c5-final`, commit hash, and paths to `FINAL.md` and `NOTES.md`.
