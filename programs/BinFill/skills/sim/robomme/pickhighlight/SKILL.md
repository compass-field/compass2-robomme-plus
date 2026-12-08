---
name: pick-highlight
description: Compile a task field for RoboMME PickHighlight (press the button, then pick up every cube highlighted early in the episode) whose image predicate binds the target set during control, producing one compiled.json per layout that the frozen visuomotor policy runs under.
---

# PickHighlight

**Capability focus:** An event that appears mid-episode. The targets are shown only after control starts;
an image predicate compiled into the field binds them into the stage ledger, with zero VLM queries in the
control loop.
**Task module:** `sim/robomme/tasks/pickhighlight.py` (`PickHighlightField`)  ·  **Benchmark source:** `robomme_env/PickHighlight.py`

## Task Contract
- Instruction: "first press the button, then pick up all cubes that have been highlighteted with white areas
  on the table" (benchmark wording).
- Scene: 3 (easy), 4 (medium) or 6 (hard) cubes, colours may repeat, and a grey button; 1, 2 or 3 of the
  cubes are targets. Non-target cubes, including those of a target's colour, are the look-alike objects.
- Highlight: during episode steps 10-100 a white disk is drawn on the table under each target cube. It is
  absent from the reset frame.
- Success: every target cube has been lifted (above z = 0.05 m while grasped) at least once. The benchmark's
  subgoal list starts with the button press.
- Failure: lifting a non-target cube.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
All stages: target tolerance $\Sigma_k$ = 6 cm; $W_k$ is a vertical cylinder of radius 6 cm around the stage
goal, up to z = 0.30 m; cube bumps cover the footprint plus a 2 cm margin; corrections detour at z = 0.20 m.

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `press` | **ON** — target potential 5 cm above the button; $\mathcal{N}_z$ = every cube; gripper term keeps the current command | Above the button; the policy presses inside | Instruction | Pressed when the gripper is within 3 cm of the button axis and below its top + 1.2 cm; $\to$ `pick` once the target set is bound (see Runtime Perception) |
| `pick` (target $i$) | **ON** — target potential 5 cm above the top of target cube $i$, the unpicked target nearest to the gripper; $\mathcal{N}_z$ = every other cube and the button; gripper term open | Around the pre-grasp goal; the policy grasps and lifts inside | Instruction | Gripper commanded closed with finger opening 0.010-0.033 m for 5 steps, then a 6 cm rise: $i$ joins the picked set, the ledger records who closed the gripper $\to$ `release` |
| `release` (target $i$) | Field primitive — lowers the gripper over the cube's pick position to the grasp height + 0.6 cm, opens for 6 steps, rises 7.2 cm | — | — | Gripper opened (finger > 0.036 m, commanded open): cube $i$'s position is set to the release position; $\to$ `pick` of the next target, or `done` when every bound target is picked |

**Pick-stage retry budget** (`PickRecovery`): after two departures from $W_k$ without a grasp (a chunk
rejected as leaving $W_k$, or rejected for a potential increase right after leaving it), the field moves the
open gripper to the grasp pose (2.4 cm below the cube top) and hands over again; each further departure
repeats this. Under **COMPASS (adaptive $W_k$)** the next departure empties $W_k$: the field's target and
gripper terms close at the grasp pose and lift 8 cm.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): reset frame `front.png`, front depth, region table `regions.json` /
   `regions.txt` (id, kind raised/flat, colour, 3D centre and half extent in the robot frame, pixel centre),
   `overlay.png` (reset frame enlarged 4x with numbered regions) and `meta.json` (instruction) in
   `$O/resets/PickHighlight/ep<i>/`.
2. **Evidence:** the region table; no task-specific evidence tool. The targets are not decided here.
3. **Model decision** (`compile_prompt.md`, schema `compiled.schema.json`): one call with the instruction,
   `front.png`, `overlay.png` and the region table writes `compiled.json`:

   | Field | Meaning |
   | --- | --- |
   | `button` | region of the button: target of `press`, bump in `pick` |
   | `cubes` | regions of all cubes: candidates of the highlight predicate and bumps |
   | `notes` | one sentence on anything doubtful (for example a cube without its own region); not read by the field |
4. **Cross-check** (`crosscheck.py`): the button id exists, is not listed as a cube and has a grey, white or
   black region; every cube id is a raised region. A disputed layout gets one second call that sees the
   disagreement; its answer is used and the first is kept as `compiled_first.json`.
5. **Layout verification at run time** (`run.py`): the regions are detected again in the reset frame; a
   different region count or a centre moved by more than 5 mm stops the episode before control.

## Runtime Perception (No Model Calls)
- **Highlight predicate**, episode steps 14-96, every frame: for each cube, the base point (x, y, 0) is
  projected into the front image and the pixels within 12 px are counted that are white (saturation < 0.15,
  value > 0.8) and lie on the table (back-projected height $\le$ 0.02 m; the arm and the button are white
  but raised). 60 or more such pixels give the cube one vote. A full disk gives 140-320 pixels, the edge of
  a neighbour's disk at most about 45.
- **Target binding** (ledger update): at the first step after step 96, or at the button press if it comes
  after step 40, every cube with at least 10 votes becomes a target.
- **Target re-localisation**: before each `pick`-stage policy query, while the gripper is at least 3 cm
  above the cube top, the raised region of the target's colour (top 0.03-0.075 m) nearest to the belief
  within 5 cm in the front RGB-D frame becomes the target when it moved by more than 8 mm.

## Deliverable Format
```
skills/sim/robomme/pickhighlight/
  SKILL.md               this document
  compile_prompt.md      prompt of the per-layout model decision
  compiled.schema.json   schema of compiled.json
  opts.json              delivered task options ({}: the task has none)
sim/robomme/tools/pickhighlight/
  crosscheck.py          cross-check of the decisions
sim/robomme/tasks/pickhighlight.py  PickHighlightField: stages, highlight predicate, ledger, recovery stages

cd sim/robomme
bash prepare.sh PickHighlight 0-49                 # layout dumps in $O/resets/PickHighlight/ep<i>/
bash compile_task.sh PickHighlight 0-49            # compiled.json per layout
bash arm.sh PickHighlight 0-49 strict  <out>       # COMPASS (fixed W_k)
bash arm.sh PickHighlight 0-49 contact <out>       # COMPASS (adaptive W_k)
bash arm.sh PickHighlight 0-49 policy|language|waypoint <out>   # base policy, COMPASS-language, COMPASS-waypoint
```
Results are written to `$O/<out>/runs.jsonl`, with one record and video per episode.

## Notes
- Uses the highlight the benchmark renders in the front camera during steps 10-100; the front depth and
  camera extrinsic must be in the observation (the package requests both).
- The highlight predicate counts frames by episode step, so it runs from the first step of control in every
  arm that runs the stage machine (`language`, `waypoint`, `strict`, `contact`).
- The field takes one region per cube from the region table; the compile model reports a merged or split
  cube region in `notes`.
- Every arm except `policy` needs `compiled.json`; a layout without one is skipped.
