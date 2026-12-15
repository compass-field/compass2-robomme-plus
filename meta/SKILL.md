---
name: compass2-meta-v3
description: Task-agnostic procedure for building a Compass2 fine skill for one RoboMME-Plus task from scratch, starting from the compass2-base framework, the allowed Plus documents, the task's released demos and original RoboMME. Covers the rules, the environment, the four meta-skill mechanisms, premises and model calls, injection suites, sparing use of counted Plus starts, and the freeze.
---

# Compass2 meta skill: a RoboMME-Plus fine skill from scratch

> **Release note:** This is the portable, path-normalized version of the exact `compass2-meta-v3` skill used in the
> `compass2-clean-r10` (`clean-r10-v1`) run. Only local host/path/pool references were replaced with environment
> placeholders (`$DEV_DIR`, `$RUNS_DIR`, `$EVAL_PYTHON`, `$ROBOMME_POLICY_REPO`, `$ORIG_LEROBOT_DIR`); all method
> rules, mechanisms, milestones, and lessons are preserved verbatim. The original run copy is archived in the
> `clean-r10-v1` development-logs release tarball.

You get one official RoboMME-Plus task name (`<Task>`), a dev dir (`$DEV_DIR`) and this skill. You get no
task-specific prompt, code or notes, and you must not look for any (see Rules). You build the task's fine skill on
the framework in `$DEV_DIR/code` (initialized from `meta/base_code/`, tag `compass2-base-v2`).

The 16 RoboMME tasks: PickXtimes, BinFill, SwingXtimes, StopCube, PickHighlight, VideoUnmask, VideoUnmaskSwap,
ButtonUnmask, ButtonUnmaskSwap, VideoRepick, VideoPlaceButton, VideoPlaceOrder, MoveCube, InsertPeg, PatternLock,
RouteStick. Work only on yours.

Compass2 in one paragraph: a frozen visuomotor policy (pi0.5) acts; a task field (stages of a potential field with a
policy workspace W_k, non-target bumps and stage prompts) keeps it on the right sub-goal. Decisions that need
memory or reading of the scene are made once, before control, from evidence plus at most a few model calls. Each
decision has premises that are checked on every step without a model; the method calls the model again only when
a premise breaks and its own evidence cannot resolve it, or when evidence is uncertain before an irreversible act.

---

## 1. Rules (audit; breaking one invalidates the work)

**Ground truth**
- Control at run time uses only observations (front and wrist RGB-D, camera parameters), robot state and the
  instruction. Never simulator state.
- Original RoboMME (the clean copy below, and your own fake / injection harnesses built on it) may use its
  simulator ground truth offline: to diagnose, calibrate, tune and to drive injections. The method code that runs
  in an episode never reads it.
- RoboMME-Plus ground truth and simulator metadata are forbidden, also offline. From the Plus training sim and your
  starts use only the observations, robot state and the success/fail outcome. Never read Plus object poses, states,
  segmentation or other privileged fields, never read, print, or derive thresholds from `demos/train_plan.json`
  (`oracle_parameters`, internal sampling plans, or simulator calibration fields), and never read Plus test data.
- Success criteria: only what the allowed Plus documents and the instruction say, plus the conventions of the
  ORIGINAL RoboMME evaluator source (allowed to read). Where Plus may judge something you cannot see (how a motion
  is done, dwell, timing), imitate the expert in the demos (section 5, Imitation).

**Forbidden paths** (never read, list, import or run; also no `find`/`grep` that walks into them)
- Any earlier per-task development work, sibling task dev dirs other than `$DEV_DIR`, prior evaluation runs, or
  packaged submission directories.
- The `robomme_benchmark` repository checkout containing `src/robomme_plus/` (including Plus task source,
  scoring/variation code, and `env_metadata/test/`), any operator harness directory, and any `robomme_plus` package,
  module, or Python environment.
- Any Plus dataset directory beyond what `$DEV_DIR/demos` points to; any run-output directory other than your own
  `$RUNS_DIR`.
- Other agents' session scratchpads, agent state directories, or other checkouts / git history / archive tags that
  hold RoboMME task skills.
- Allowed: your `$DEV_DIR`; the meta skill (`meta/SKILL.md`) and base framework (`meta/base_code/`, read only);
  the original RoboMME benchmark (`$ROBOMME_POLICY_REPO/third_party/robomme_benchmark`) and its evaluation Python
  environment (`$EVAL_PYTHON`); the original LeRobot episodes of your task (`$ORIG_LEROBOT_DIR/<Task>`, original
  benchmark, not Plus).

**Servers**: never stop, restart or reconfigure the pi0.5 server (default `127.0.0.1:8001`), the LLM broker
(default `127.0.0.1:8770`), or any operator-managed sim server behind `run/sim.sock` (yours included: the operator
runs it). Never start a Plus sim server yourself, never pass `--study` anywhere, never open a new study. Use servers
only as a client.

**Budget**: Plus starts are counted per task in a shared ledger (budget 10 per task across all its seeds,
including starts spent by earlier work on the same task). `status()` is the authority. Never try to reset the
counter, a different study or a different socket.

**Git** (in `$DEV_DIR/code`): commit cleanly at milestones and before every counted Plus start so each start records
an exact `policy_revision` commit hash. Do not push to external remotes during development.

**Machine hygiene**: put bulky output under `$RUNS_DIR` (`$DEV_DIR/work/plus_runs` and `$DEV_DIR/work/ana` may
symlink there). When sharing a single GPU, run at most one simulator at a time locally; use an optional multi-worker
regression pool only for original-RoboMME 50-episode checks. Never generate or copy SSH keys. Never print credentials.

**Blockers**: if something fundamental blocks you (e.g. the policy cannot do a required motion at all, the
framework cannot express what the task needs), stop and report rather than spend starts.

---

## 2. Environment facts

- **Long jobs**: launch long runs in the background with `setsid -f nohup <cmd> > <log> 2>&1` (stdin closed) and NO
  `timeout` wrapper (it can kill a counted start mid-episode); keep `timeout` only on short commands.
- **Dev dir layout (`$DEV_DIR`)**: `docs/` (the only Plus documents you may read: `PLUS_README.md`,
  `plus_training_data_format.md`, `agentic_development.md`, `prompt_bundle/*.md`), `demos` (the released Plus H5
  demos of your task: 3 episodes = the 3 training seeds, plus metadata; 5 for `MoveCube`), `tools/plus_sim.py` +
  `wire.py` (client of your task's Plus training sim on `run/sim.sock`), `code/` (your git repo, from
  `meta/base_code/`), `work/` (`starts.log`, `plus_start.sh`, `NOTES.md`, `FINAL.md`, `plus_runs`, `ana`), `run/`
  (the operator's sim server: do not touch).
- **Plus training sim**: `PLUS_SIM_SOCKET=$DEV_DIR/run/sim.sock $EVAL_PYTHON tools/plus_sim.py status` shows budget,
  starts used / left and the training seeds; costs nothing. `reset(policy_revision=<commit>, seed=<training seed>)`
  COUNTS ONE START whatever happens afterwards (timeouts and crashes included). `frames(start, count)` reads the
  conditioning video of the last observation; `step(action)`: 7 joints + gripper in [-1, 1] (tool robots: send -1).
  Only training seeds are reachable; test seeds never are.
- **One counted start**: `bash $DEV_DIR/work/plus_start.sh <seed> <run name> "<purpose>"`. It refuses a dirty
  `code/`, passes the commit as `policy_revision`, runs `plus_run.py --task <Task>`, writes
  `work/plus_runs/<name>/` (record.json, log.txt, episode.mp4, conditioning.mp4, dump/) and logs start/end lines in
  `work/starts.log`. Launch it in the background (`setsid`) and watch its log; never wrap it in `timeout`.
- **Policy**: pi0.5 `pi05_baseline` (`127.0.0.1:8001`), trained on all 16 ORIGINAL tasks with the original wording,
  objects and layouts only. It never saw Plus wording, counts, layouts or geometry, and it never sees the
  conditioning video. You choose the prompt per stage; prompts phrased like the original task's instructions
  work best. Contact stays with the policy (see field rules).
- **Model calls**: LLM broker `COMPASS_LLM_BROKER=http://127.0.0.1:8770` (can be backed by
  `compass2_plus/llm_shim.py` against any OpenAI-compatible API), model `$COMPILE_MODEL` (our clean run used
  `gpt-6.1-sol`), effort medium, images inline. One call with images is ~15k input tokens and 13-30 s, sometimes
  ~100 s.
- **Plus runtime limits** (docs `prompt_bundle/RUNTIME.md`): controller at most 1200 s in total, 600 s before the
  first control step, 180 s without advancing control; conditioning video sampled to at most 512 timestamps. Your
  compile path must finish well inside 600 s, and no model call may stall control for 180 s.
- **Step limit and deadlines**: the episode's control step limit is in the reset packet (`max_control_steps`;
  `PlusEpisode.step_limit`). `prompt_bundle/PUBLIC_RULES.md` lists task-specific deadlines; check whether your task
  has one.
- **Original RoboMME** (free, unlimited, not counted): clean copy under
  `$ROBOMME_POLICY_REPO/third_party/robomme_benchmark`, Python interpreter `$EVAL_PYTHON`, with `ROBOMME_POLICY_REPO`
  set. Episodes 0-11 are your dev split, 12-49 your held-out split.
  `code/sim/robomme/tools/fake_plus/fake_plus_sim.py` runs the whole Plus pipeline (`plus_run.run_plus_episode`) on
  an original episode.
- **50-episode original-RoboMME regressions**: run locally with `tools/fake_plus/run_suite.sh` or on an optional
  multi-worker regression runner using the same CLI contract (`fake_plus_sim.py <ep> <out> <max steps> --task <Task>
  [--inject <json>] [--video]`). Do not block idle for more than ~4 min: submit in the background, note the run name
  in `NOTES.md`, and read the summary later.
- **Framework** (`code/README.md`; API of the shared modules: `code/sim/robomme/tools/shared/SHARED.md`): runtime,
  potential-field core, Plus episode client and runner, premise monitor, compile/rebuild model path, the four
  mechanism modules, a fake PlusSim with an injector hook, an EMPTY task registry and `tasks/template.py`.

---

## 3. Procedure

Work in milestones. At each milestone (and after ~100 tool calls, whichever comes first) write
`$DEV_DIR/work/NOTES.md`: state, what works, what was tried and why it failed, open questions, paths, the next
step. A fresh agent must be able to continue from `NOTES.md` alone. Never wait idle for more than ~4 min: put long
jobs in the background, write `NOTES.md`, and continue with analysis.

### M0. Orient (no start)
1. Read `docs/` fully: the task's row in the `PLUS_README.md` task table (what changes in Plus, extra success
   rules), the interface tables, `plus_training_data_format.md`, `prompt_bundle/*` (deadlines, runtime limits).
2. `tools/plus_sim.py status`: note starts used / remaining and the training seeds. Starts spent by earlier work
   count; plan with what is left.
3. Read the original RoboMME task source of `<Task>` in the clean copy: instruction templates, objects, the original
   success check. Note which conventions you take from it (allowed) and keep them separate from Plus guesses.

### M1. Study the demos (no start)
1. Read the demo H5s (`demos/h5/*.h5`, `demos/metadata/`, `train_seeds.csv`): per timestep front/wrist RGB-D,
   camera parameters, joint / eef / gripper state, actions, `is_video_demo` flags, subgoal annotations.
2. Write contact sheets and a subgoal timeline per demo; build measurement scripts (in `code/sim/robomme/tools/<task>/`)
   that read the demos and print numbers: object counts, sizes and heights from depth, speeds, timings of events,
   how the expert moves (approach, dwell, release, retreat), what changes between conditioning video and execution.
3. Write the list of Plus patterns as patterns, each with how you measured it. Distinguish "seen in all 3 demos"
   from "seen once". Three scenes are not the test distribution (section 5, Robustness).
4. Run `tools/shared/geo_eval.py` / `geo_stress.py` on your demos to see where `plus_geo` holds and where it needs
   task-side help.

### M2. Reproduce on original RoboMME (free)
1. Policy baseline through the Plus pipeline: `fake_plus_sim.py <ep> <out> <limit> --task <Task>` runs the policy
   arm while the registry is empty; then evaluate on episodes 0-49. This is your floor.
2. Register a first minimal field (`tasks/<task>_plus.py` from `tasks/template.py`, one line in
   `tasks/registry.py`, a skill dir from `skills/sim/robomme/_template`). Get it to the original-RoboMME success
   level on dev eps 0-11 before adding Plus behaviour; check held-out 12-49.

### M3. Design the Plus version: field, premises, evidence
1. For every Plus pattern from M1 decide: what is compiled before control (from the video and the first frame),
   what is detected during control, which stage handles it, and what must stay true (premises).
2. Stages: goal, tolerance, W_k, bumps for non-targets, stage prompt the policy understands, transitions from
   measured feedback (finger width, TCP, depth evidence), step budget per stage.
3. Forced motions (when the field itself must move or make a press/stroke) are channel-potential stages on
   `field.py` with an empty policy workspace, not scripted joint sequences; name contact primitives with "contact".
4. Premises (`tasks/premises.py`): one `Premise` per fact a decision rests on, a cheap `check()`, a `resolve()`
   from the target's own evidence, a `best_guess()`, the hold policy, and a measured `reserve` of steps.
5. Evidence self-checks (`tasks/evidence_check.py`) on every intermediate result before it is used.

### M4. Decide when to call the model
Apply the uncertainty principle (section 4) and write down, per decision, the trigger, the key frames, the
candidates, the hint, the budget and the fallback. Compile/rebuild prompts live in `skills/sim/robomme/<task>/`;
look-and-answer calls use `tasks/answer_sheet.py`. Calls happen: once in `build_plus` when the instruction needs a
reading of the video or the evidence is uncertain; on an unresolved premise break; before an irreversible act on
uncertain evidence. Never when nothing changed.

### M5. Stress and injection suites on original RoboMME (free)
1. Write an injector (`tools/<task>/inject.py`, `make(env, spec, log)`; registry `injector=`) that reproduces each
   Plus pattern on original episodes: scene changes during execution, other counts, other timings, occluders,
   appearance changes, geometry changes. The injector may use original ground truth; the method may not.
   Keep the original success check consistent with what you inject, or you measure the harness.
2. Suites (`name episode variant spec-json|none` lines): every pattern at the demo's strength and harder
   (more objects, faster, later, longer, combined), plus appearance stress on demo frames (recolour, grey/white/
   black objects, dim/tinted/spot light, other table textures, denser layouts).
3. Run them locally one at a time (`tools/fake_plus/run_suite.sh`) or via your parallel regression runner. Report per
   suite: success, exceptions (must be 0), how often each trigger and fallback fired, success with and without the
   model calls, median / p90 steps against the limit, model calls and wall time per episode.
4. Separate harness failures from method failures and fix the harness when it is the cause.

### M6. Plus starts (counted; spend sparingly)
- Budget: at most 10 per task in total in the shared ledger; `status()` tells you what is left. Plan the whole
  campaign before the first start and write the plan in `NOTES.md`.
- Keep a reserve: never let `remaining` fall below 2 before the final commit has a success on each difficulty you
  can reach. If `remaining` is already 2 or less, spend only on the final commit and say so in the report.
- A start is worth spending only when the method is solid on original RoboMME and the injection suites, the code
  is committed, and you can say what you will learn. Do not spend starts on confirmations you are already sure of.
  Typical plan: one per difficulty on a solid commit, then a few for fixes.
- Before each start: unit tests pass, the fake harness runs the same commit end to end on an original episode,
  `status()` shows the budget you expect. After each start: watch the full video, read the record (status, steps,
  model calls, premise windows, fallbacks), log the outcome and the lesson in `starts.log` and `NOTES.md`.
- Use only observations, robot state and the outcome from a start (no Plus ground truth, no peeking at the
  RPC log or the ledger beyond `status()`).
- Freeze once each difficulty has a success on the final commit.

### M7. Freeze
1. Commit, tag `<abbr>-c3-final` (or `-vN`), all of `code/` clean.
2. Write `$DEV_DIR/work/FINAL.md`: entry point (`plus_run.py --task <Task>`, same interface as every task),
   settings, logic (stages, premises, evidence, model-call triggers and budget, fallbacks), Plus patterns seen,
   what changed vs the original-RoboMME field, original-RoboMME numbers (dev / held-out), injection and stress
   results, starts used (seed, purpose, outcome, commit), model calls and wall time per episode, open problems.
3. Fill `skills/sim/robomme/<task>/SKILL.md`.

---

## 4. The four meta-skill mechanisms (use the shared modules; adapt task-side, never fork them)

1. **Geometry-first objects** (`tasks/plus_geo.py`). Detect objects from depth: height above the fitted table plane,
   footprint, shape. Mask the robot from its own state. Drop static structures (tall or persistent things). Use
   colour only as an attribute to tell objects apart. Never depend on saturated colours, a particular table or a
   particular light. Objects pressed flat together stay one detection unless you pass `expected_area`.
2. **Evidence self-checks** (`tasks/evidence_check.py`). Every intermediate result passes common-sense checks before
   use: plausible counts (no more hidden things than places to hide them; every attribute the instruction needs is
   found), consistent sizes, stability over neighbouring frames, tracker health. A failed check marks the evidence
   uncertain; nothing irreversible is built on uncertain evidence without a model answer.
3. **Look-and-answer calls** (`tasks/answer_sheet.py`). The cameras are fixed, so video frames and the current frame
   align. Give the decisive raw evidence: key frames (the last frame before something is hidden, grasp / release
   frames, frames around crossings or exchanges), the current frame with every candidate numbered, a blend of key
   and current frame, and the method's own derived answer only as a hint. The model answers with candidate numbers.
   When objects moved since the key frames, call with `mark_keys=False`.
4. **Fallbacks keep memory; retries change approach** (`tasks/plus_retry.py`). A step that needs remembered
   information never falls back to the policy alone; it falls back to a look-and-answer call, then a heuristic that
   carries the memory, then the best remembered guess marked uncertain. After 2-3 failed attempts on the same target,
   re-perceive and verify the target itself (is it really the right, graspable object?) before a different approach;
   never repeat an identical failing attempt.

**Uncertainty principle (call the model when unsure).**
- Do not act on a guess. Before every irreversible decision (a pick, a press, a placement, committing to which
  object is the target), the evidence must be unambiguous; otherwise call the model. Triggers: two hypotheses within
  margin; a tracker that lost, swapped or merged identities; a count or layout that disagrees with what the
  instruction implies; a perception stage that failed to start; a premise break the field cannot resolve.
- Give the model the decisive raw evidence (key frames with candidates marked and numbered), with the derived
  summary as a hint. A noisy intermediate list alone is not enough.
- Budget the calls: a per-episode cap, their latency against the step limit and the runtime limits, and reuse an
  answer until a premise changes. Clear evidence: no extra calls.
- Measured model strengths and weaknesses: reliable for "which numbered object was where before it was hidden" from
  the frames just before hiding; unreliable for following exchanges of look-alike objects from a few stills and for
  re-identifying look-alikes after a rearrangement (sometimes wrong with high confidence). In motion-heavy memory
  decisions your own tracking through the video leads, the model is the check. Colour names are fragile under dim or
  tinted light; never decide a target from a colour name alone.
- On your suites, report how often each trigger fires and the success with and without the call. A method that never
  calls the model in its hardest scenes is a warning sign, not a saving.

**Compass2 principles**: no model calls when nothing changes; premises checked every step without model calls;
rebuild only on a break or when the compile step said some information is not yet available.

---

## 5. Principles and general lessons

**Imitation.** If the goal says to do something "as in the video" or "in the same manner", or if the Plus rules
mention how something is done, match the expert's execution pattern from the demos (approach, placement, height,
dwell, release, retreat, speed), not only the end state: the simulator may judge how it is done.

**Robustness (generalise beyond the 3 demo scenes).** The training seeds are the demo scenes; test scenes differ
in object counts, layouts, occlusion, timing, appearance and geometry.
- Nothing in the episode runner raises out of an episode. Every evidence, compile or tracking step that fails or is
  ambiguous degrades: model rebuild with a contact sheet, then a simpler heuristic that keeps memory, then (only for
  stages that need no memory) the policy with the task prompt. Keep acting until the step limit. Record every
  fallback taken.
- Never silently substitute: a missing target, a target with no binding, an attribute not found must become an
  explicit uncertain state and a model question, not "the closest one" or a dropped step.
- Validate offline on many varied scenes (all original episodes of the task, demo frames with crops / occlusion /
  shifted timings, injection variants with other counts) with zero exceptions.
- Prefer parameters that hold across all scenes over values fitted to 3 demos; measure sizes, heights and speeds at
  run time; keep margins on every threshold calibrated on few samples and say where they came from.
- Perception must not depend on the demos' appearance (geometry first; distrust a detection whose count or sizes
  disagree with what the scene and instruction imply).
- In dynamic scenes, keep predicting hidden objects from their measured motion, and order the work by deadline and
  scarcity: what will be gone soonest and what is rarest first, given how many steps each action takes.

**Step budget.** Unseen scenes can be slower (more objects, more motion, harder grasps). Budget every retry, look,
guard, hold, wait and fallback against the remaining steps: track steps per stage, cap repeats, switch to the
cheapest path that can still finish when steps run short. Report median and p90 steps on your suites against the
limits and keep a margin. Holds are bounded by `step_limit - reserve`, with `reserve` measured from your own
successful rollouts.

**General lessons from earlier Plus development** (all tasks; no task specifics):
- When the scene changes while hidden (arm occlusion, objects moving behind others), track identities with explicit
  uncertainty (identity sets, merges, re-acquisition) and verify with the target's own evidence; occupancy of a place
  is not evidence that the same object is there.
- A premise window must always close: settle on "no motion for N steps", cap its length, and tie the hold to the step
  limit. An unbounded hold that waits for a state which never returns is a common timeout.
- A rebuild answer must be allowed to name NEW state (a new place, a new candidate), and the layout, bumps and stage
  must be rebuilt from it; snapping the answer to the old candidates loses exactly the cases that needed it.
- After a resolution that changes the target, reset stage timers and drop the remaining plan.
- Policy grasp misses and slow picks dominate many failures; the field cannot grasp for the policy, but it can
  re-hand-over, re-perceive the target and change approach. Budget the steps these cost.
- Knocking an object over or out of reach is usually unrecoverable: protect non-targets with bumps and approach from
  above.
- IK near the robot base can flip the elbow (large joint swings, dips toward the table): check joint-space
  continuity of field motions.
- Success conditions you cannot observe (timing, dwell, how a motion is done) are best met by imitating the expert;
  when the simulator gives no verdict, do not guess thresholds from outcomes of one start.
- A fallback or retry that sounds right can cost steps without gaining success: decide keep / revert on a small
  sample with the same episodes, and leave it off when it does not help.
- Injection harness fidelity matters: a harness that judges success wrongly or fails before execution must be
  separated from method failures in the report.
- Uncertainty triggers fire rarely on the 3 demo scenes; their value shows on injections. Do not drop them because
  the demos did not need them.
- Calibrations on the demos only (heights of a held object, event timings, motion periods) may not hold on test scenes:
  measure at run time where you can, and keep wide margins where you cannot.

**Field rules.** Contact stays with the policy. The degenerate case is allowed: the field may make a press or a
stroke itself with an empty policy workspace. The field may bring the open gripper to pre-grasp height, but it never
closes the gripper to grasp: every grasp is the policy's. Once the policy holds an object, the field may carry it and
lower it to its place (transport after a policy grasp is allowed). Prefer a policy put-down when it works as well,
and count a pick only once the held object is clearly above the evaluator's lift threshold, since handing over too
low loses the pick. A forced motion is a channel-potential stage on `field.py`, not a scripted primitive.

**Shared code.** Keep framework files unchanged. If you need something general, add it in a general form with a
test and list it in `FINAL.md`; task-specific needs go into thin adapters in your task files.

---

## 6. Report (at most 30 lines, at each hand-off and at the end)

- Original-RoboMME numbers: policy floor and your field (dev 0-11, held-out 12-49).
- Plus patterns seen (as patterns).
- Design: stages, premises, evidence checks, model-call triggers.
- Injection / stress results: success, exceptions, trigger and fallback counts, median / p90 steps.
- Plus starts used: seeds, purposes, outcomes, commits; remaining per `status()`.
- Model calls and wall time per episode.
- Tag and commit; paths of `FINAL.md` and `NOTES.md`.
- Open problems.

---

## 7. Lessons from the first from-scratch runs (general; read before planning)

- **Plan the start budget on day one.** Check `status()` first. With 3 or fewer starts left there is no room for an
  exploratory start. Make the method solid on original RoboMME, your injection suites and offline dry runs on the
  demos, then spend the remaining starts only on the final commit, one per difficulty.
- **The policy may not grasp unfamiliar objects.** Plus objects can have shapes or looks the policy never saw. A
  frequent failure is the policy hovering above the right target for hundreds of steps without descending, while the
  method's perception is correct. Do not rely on prompt switching alone. Bound the hover (measure the steps without
  descent), then let the field bring the gripper down to a pre-grasp height over the target with a channel-potential
  stage, and hand the closing back to the policy. Contact stays with the policy. Test this on original RoboMME with
  objects the policy finds hard, and budget its steps.
- **Fit scene structure from many video frames, not one.** The arm hides parts of the scene in single frames. Fit
  layouts (grids, rows, sets of places) from many frames with the robot masked out, keep only whole detections, drop
  outliers, and re-fit on the first execution frames. When a layout premise breaks, re-fit from several frames.
- **Visibility under the gripper.** When the gripper is low, the front view cannot tell whether a place under it is
  empty. Use the wrist view to confirm "empty" or "still there", and merge duplicate tracks of one object together
  with their belief.
- **Model-call timing.** Backend stalls of several minutes happen. Use one attempt per call with a timeout of about
  100 s and a per-episode cap, so that no call can stall control for more than the 180 s runtime limit. Fall back as
  the mechanisms section says.
- **Infrastructure errors.** Under load, the policy server can time out (handshake or keepalive errors before
  control). Count these as infrastructure failures, rerun those episodes on the same commit, and report both runs.
  Do not tune the method on them.
- **Suite variants** reach the program as `COMPASS_VARIANT` (or the legacy env var `COMPASS_VPO_VARIANT`). Read both
  that and your own variable name, or variant runs silently use the default.
- **Tooling.** `tools/plus_sim.py status` needs `$EVAL_PYTHON` (with `numpy`). Do not import or probe any forbidden
  env, not even `python -c "import ..."`. Put your own scratch files under `$RUNS_DIR`, never in shared temp dirs.
- **Framework test.** `test_registry_empty_and_template_imports` fails once your task is registered. That is
  expected; leave the framework test unchanged and say so in `FINAL.md`.
- **Framework pitfall: never share `Bump` objects between stages.** `Stage.__post_init__` sets each bump's kappa
  from that stage's goal in place, so a bump list shared by two stages gets the kappa of the stage built last. One
  dev run lost dev episodes this way: a pick stage inherited a large kappa from a retry stage, and the bump of a
  neighbouring object covered the target. Build a fresh bump list per stage.
- **Strict Demo Discipline (No Oracle Metadata).** Only inspect released demo videos, RGB-D/robot state observations,
  and the public `train_seeds.csv` index. NEVER read, print, or derive thresholds from `demos/train_plan.json`
  (`oracle_parameters` or internal sampling plans). All parameters and thresholds must come from visual/physical
  inspection of demo videos, original RoboMME, and your counted Plus training starts.
- **10-Start Budget Allocation.** Each task starts fresh with a full 10-start budget in the clean study (e.g.,
  `compass2-clean-r10`). Develop and stress-test thoroughly on original RoboMME + synthetic injection suites first,
  then use exploratory/iterative Plus starts across easy/medium/hard to diagnose and fix real Plus gaps, reserving
  the final 3 starts (easy, medium, hard) to verify the frozen final commit (`<abbr>-c3-final`).
