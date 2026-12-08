---
name: robomme-field-skill
description: Develop the fine skill of one RoboMME task: the stage templates, prompts, potential terms and transition predicates shared by all layouts of the task, the per-layout compile step, and a measured comparison against the frozen base policy.
---

# RoboMME Benchmark Layer

This is the benchmark layer of the simulation track: everything that is specific to RoboMME and shared by
all of its tasks. With it, the skill document of one task (a *fine skill*) is developed without rebuilding
the environment, the task field runtime or the evaluation protocol.

In the paper's terms (Sec. 3.3 and Supp. 7.3), a fine skill is the reusable skill document built once per
task "from the task description, a few demonstrations, and brief autonomous exploration". For every new
layout a model call compiles the targets, bindings, counts and order before execution; during control the
field tests each action chunk of the frozen policy, corrects inadmissible chunks, hands contact-rich
manipulation to the policy inside the policy workspace $W_k$, and keeps the stage ledger, with zero VLM
queries in the control loop.

## What Is Provided

| Resource | Content |
| --- | --- |
| [`references/setup.md`](references/setup.md) | Environment variables, commands, observation and action spaces of the benchmark |
| [`references/field-library.md`](references/field-library.md) | The task field runtime of this package and the interface of a task module |
| [`references/task-contracts.md`](references/task-contracts.md) | What the evaluator of each of the sixteen tasks requires, read from the source |
| [`references/practices.md`](references/practices.md) | Design practices for stages, hand-over poses, non-target bumps, ledgers and predicates |
| [`pickxtimes`](pickxtimes/SKILL.md), [`videounmaskswap`](videounmaskswap/SKILL.md), [`pickhighlight`](pickhighlight/SKILL.md) | Worked examples: counting, memory of a demonstration, an event that appears mid-episode |

## Ground Rules

- **Real-robot observations only.** The field uses what a robot would have: camera images, depth where the
  benchmark provides it as a sensor, camera calibration, proprioception and robot kinematics. Simulator
  state (object poses, joint states of scene objects, segmentation, the evaluator's stage) is never read,
  neither for control nor for calibration. `references/setup.md` lists the privileged fields of RoboMME.
- **The observation budget is the policy's.** Everything in the observations the base policy and the other
  methods on the benchmark receive may be used, including cues the benchmark renders into the camera image.
  A skill states under *Notes* when a predicate relies on such a cue.
- **Thresholds are calibrated from outcomes.** A constant a predicate needs (how low is "pressed", how high
  is "lifted") comes from the skill's own logged measurements, compared between episodes the evaluator
  scored as success and as failure.
- **Contact-rich manipulation belongs to the policy inside $W_k$.** The field steers the approach, tests and
  corrects chunks, keeps the ledger and applies the transition predicates; inside $W_k$ the policy grasps,
  presses, inserts and releases. Two settings of the workspace are evaluated side by side:
  **COMPASS (fixed $W_k$)**, and **COMPASS (adaptive $W_k$)**, in which a recovery stage may shrink $W_k$,
  first to the grasp pose and then to an empty workspace where the field's target and gripper terms complete
  the stage. A stage whose timing requirement is tighter than the policy's own timing spread may be given
  an empty $W_k$ from the start as a third setting, delivered in `opts_empty.json`.
- **The model compiles every layout.** Which region is which object, the counts, the order and the active
  in-episode predicate are decided by the model call from the instruction and the layout observations.
  Detectors and trackers prepare evidence and cross-check the decision; on a disagreement the model is asked
  once more with the disagreement shown, and its second answer is used. A layout without a model decision
  is not run. One model is used for all results of a comparison.
- **Stage prompts.** Each stage has its own prompt $\ell_k$ in the policy's training vocabulary, naming only
  the current step.
- **Development and held-out episodes are separate.** Episodes 0-11 of each task are the development set;
  episodes 12-49 are held out and run once with the final skill.

## Developing a Fine Skill

The simulator provides an automatic evaluator and unlimited resets, so the loop is closed by running: form
a hypothesis, run a few development episodes, read the run records and frames, change one thing, run again.

1. **Task contract.** Read the task's rules in the benchmark source: the evaluator's success and failure
   conditions with their thresholds, what is known at reset, what appears only during the episode.
2. **Base policy.** Run the frozen policy on the development episodes and group its failures by cause
   (wrong object, wrong count, wrong order, timing). The field is built against these causes.
3. **Compile-time versus run-time information.** What is known at reset is decided by the compile step;
   what a pre-episode demonstration shows is compiled with the help of a tracker; what changes or appears
   during control is detected by an image predicate compiled into the field.
4. **Stages.** One stage per decision the field takes over, each with a goal at the hand-over pose, a policy
   workspace, non-target bumps on everything the stage must not touch, a stage prompt and a transition
   predicate from measured feedback. Terms are added selectively, only for observed failure causes.
5. **Iterate on the development set**, then run the held-out episodes once with every arm.

## Deliverable Contract

A fine skill is a fixed set of files: its documents and declarative assets in `skills/sim/robomme/<task>/`, its
code in `sim/robomme/`. It is run from `sim/robomme` by three commands (`prepare.sh`, `compile_task.sh`, `arm.sh`):

| File | Content |
| --- | --- |
| `skills/sim/robomme/<task>/SKILL.md` | Task contract, stage-by-stage control map, compilation pipeline, deliverable format |
| `skills/sim/robomme/<task>/compile_prompt.md`, `compiled.schema.json` | The per-layout compile step |
| `skills/sim/robomme/<task>/opts.json` | Task options (`{}` if none) |
| `skills/sim/robomme/<task>/opts_empty.json` | Only for a task with an empty-$W_k$ setting |
| `skills/sim/robomme/<task>/compile.json` | Only if the model is shown more than the two reset images and the region table |
| `sim/robomme/tools/<task>/crosscheck.py` | Mechanical cross-check of the model's decision |
| `sim/robomme/tools/<task>/prepare_extra.py` | Only if a tool adds evidence to the layout dumps (demonstration tracker) |
| `sim/robomme/tasks/<task>.py` | Class `<Task>Field`; `ROBOT = "stick"` on the class for the stick robot |
| `sim/robomme/tools/<task>/` | Task-specific tools (evidence trackers, compile drivers, run summaries) |

The comparison of a skill has these arms, all on the held-out episodes: base policy, COMPASS-language,
COMPASS-waypoint, COMPASS (fixed $W_k$), COMPASS (adaptive $W_k$), and COMPASS (empty $W_k$) where
delivered. It reports, per arm, the success count, mean steps, and which side (policy or field) performed
each contact; and for the compile step, the number of layouts with a model decision, the cross-check
disagreements, and tokens and seconds per layout.
