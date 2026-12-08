---
name: pick-xtimes
description: Compile a count-tracked task field for RoboMME PickXtimes (pick the named cube, place it on the target N times, then press the button) from the reset frame, producing one compiled.json per layout that the frozen visuomotor policy runs under.
---

# PickXtimes

**Capability focus:** Counting repetitions. The stage ledger counts confirmed placements against the
requested number $N$, so the stage prompt and the non-target set change exactly when the count is complete.
**Task module:** `sim/robomme/tasks/pickxtimes.py` (`PickXtimesField`)  ·  **Benchmark source:** `robomme_env/PickXtimes.py`

## Task Contract
- Instruction: "pick up the <colour> cube and place it on the target, repeating this action <N> times, then
  press the button to stop" (also "... repeating this pick-and-place action <N> times ..."); for $N = 1$ the
  repetition clause is absent. $N$ is a number word: 1-3 (easy, medium) or 4-5 (hard).
- Scene: one cube (easy) or one red, one green and one blue cube (medium, hard), a flat purple-and-white target
  disk and a grey button. The other cubes are the look-alike objects.
- Success: $N$ cycles in order, each a pick (target cube above z = 0.05 m while grasped) and a drop onto the disk
  (cube within 0.05 m of the disk centre in xy, not grasped, gripper above z = 0.05 m), then a button press
  (depth > 5 mm).
- Failure: lifting another cube or pressing the button before the $N$-th drop; lifting any cube after it.
- Everything is visible at reset. The only quantity that changes during the episode is the number of
  completed placements.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
All stages: target tolerance $\Sigma_k$ = 6 cm; $W_k$ is a vertical cylinder of radius 6 cm around the stage
goal, up to z = 0.30 m; non-target bumps cover the object footprint plus a 2 cm margin; corrections detour at
z = 0.20 m.

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` | **ON** — target potential 5 cm above the target cube's top; $\mathcal{N}_z$ = other cubes and the button; gripper term open | Around the pre-grasp goal; the policy grasps and lifts inside | Instruction with "repeating this action five times" | Gripper commanded closed with finger opening 0.010-0.033 m for 5 steps, then a 3 cm rise $\to$ `place`; the ledger records who closed the gripper |
| `place` | **ON** — target potential 9 cm above the disk centre (cube height + 5 cm); same $\mathcal{N}_z$; gripper term closed | Above the disk; the policy lowers and releases inside | Same as `pick` | Gripper opened (finger > 0.036 m, commanded open): count + 1 if the release is within 5 cm of the disk centre; $\to$ `press` when count = $N$, else `pick`. Gripper closed on nothing (finger $\le$ 0.010 m) $\to$ `pick` |
| `press` | **ON** — target potential 5 cm above the button; $\mathcal{N}_z$ = every cube, the target cube now included (bump at its release position); gripper term keeps the current command | Above the button; the policy presses inside | Instruction without the repetition clause | Final stage: the button press completes the task |

Recovery stages (field primitives, run under both COMPASS settings unless stated):
- **Place-stage timeout** (`dwell_release`): after 64 steps holding the cube within 3 cm of the disk axis,
  the gripper term lowers the gripper over the disk to the grasp height + 1.2 cm, opens, and rises 6 cm.
- **Pick-stage retry budget** (`escalate`): after two chunk-test rejections that leave $W_k$ without a
  grasp, the field moves the open gripper to the grasp pose (2.4 cm below the cube top) and hands over
  again; each further departure repeats this. Under **COMPASS (adaptive $W_k$)** the next departure empties
  $W_k$: the field's target and gripper terms close at the grasp pose and lift 8 cm.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): reset frame `front.png`, front depth, region table `regions.json` /
   `regions.txt` (id, kind raised/flat, colour, 3D centre and half extent in the robot frame, pixel centre),
   `overlay.png` (reset frame enlarged 4x with numbered regions) and `meta.json` (instruction) in
   `$O/resets/PickXtimes/ep<i>/`.
2. **Evidence:** the region table; no task-specific evidence tool.
3. **Model decision** (`compile_prompt.md`, schema `compiled.schema.json`): one call with the instruction,
   `front.png`, `overlay.png` and the region table writes `compiled.json`:

   | Field | Meaning |
   | --- | --- |
   | `target_cube` | region of the cube the instruction names: target of `pick` |
   | `place_target` | region of the target disk: target of `place` |
   | `button` | region of the button: target of `press`, bump in the other stages |
   | `repeat` | total number of repetitions $N$ (1 without a count): the ledger's quota |
   | `non_target_cubes` | regions of all other cubes: $\mathcal{N}_z$ |
   | `notes` | one sentence on anything doubtful; not read by the field |
4. **Cross-check** (`crosscheck.py`): ids exist; the target region's colour equals the instruction's colour
   word; `repeat` equals the instruction's count; the cube region's top is at least 0.03 m and the disk's at
   most 0.02 m; cube, disk and button are three regions. A disputed layout gets one second call that sees
   the disagreement; its answer is used and the first is kept as `compiled_first.json`.
5. **Layout verification at run time** (`run.py`): the regions are detected again in the reset frame; a
   different region count or a centre moved by more than 5 mm stops the episode before control.

## Runtime Perception (No Model Calls)
- **Target re-localisation** (`relocalise`): before each `pick`-stage policy query, while the gripper is at
  least 3 cm above the cube top, the raised region of the target colour (top 0.03-0.075 m) nearest to the
  belief within 12 cm in the front RGB-D frame becomes the target when it moved by 8 mm or more.
- After each release the target cube's position is set to the release position.

## Deliverable Format
```
skills/sim/robomme/pickxtimes/
  SKILL.md               this document
  compile_prompt.md      prompt of the per-layout model decision
  compiled.schema.json   schema of compiled.json
  opts.json              delivered task options
sim/robomme/tools/pickxtimes/
  crosscheck.py          cross-check of the decisions
sim/robomme/tasks/pickxtimes.py  PickXtimesField: stages, ledger, transition predicates, recovery stages

cd sim/robomme
bash prepare.sh PickXtimes 0-49                    # layout dumps in $O/resets/PickXtimes/ep<i>/
bash compile_task.sh PickXtimes 0-49               # compiled.json per layout
bash arm.sh PickXtimes 0-49 strict  <out>          # COMPASS (fixed W_k)
bash arm.sh PickXtimes 0-49 contact <out>          # COMPASS (adaptive W_k)
bash arm.sh PickXtimes 0-49 policy|language|waypoint <out>   # base policy, COMPASS-language, COMPASS-waypoint
```
Results are written to `$O/<out>/runs.jsonl`, with one record and video per episode.

| Option (`opts.json`) | Delivered | Effect |
| --- | --- | --- |
| `stage_prompts` | `true` | stage prompts $\ell_k$ as in the map; `false` uses the instruction in every stage |
| `escalate` | `true` | pick-stage retry budget |
| `relocalise` | `true` | target re-localisation before pick queries |
| `dwell_release` | `true` (class default) | place-stage timeout release |

## Notes
- Observations used: front RGB-D frame with its camera extrinsic, measured end-effector position, finger
  opening and the last gripper command.
- Every arm except `policy` needs `compiled.json`; a layout without one is skipped.
- The `pick` and `place` prompts use the five-repetition wording for every $N$; the ledger decides when the
  cycles end and switches to the single wording for `press`.

## Plus (RoboMME-Plus, COMPASS2)
- Entry point `sim/robomme/plus_run_px.py` (variant `plus`; `c1` runs the section above as the baseline). Field
  `tasks/pickxtimes_plus.py`, shared disk tracker `tasks/plus_target.py`, offline harness
  `tools/pickxtimes/fake_plus_px.py` (original RoboMME with a `repeat` and a moving-disk injection) and the demo check
  `tools/pickxtimes/demo_px.py`.
- Plus patterns (from the three released demonstrations): six or eight cycles ("repeating this pick-and-place action
  eight times"); easy keeps the disk still (marble table); medium and hard move the disk along a closed loop
  (~25-30 x 13-16 cm, period ~160 / ~120 steps, up to 5 / 8 mm per step) whenever the cube is not on it; it stops
  1-2 steps after the cube lands on it and moves on when the cube is lifted. The oracle releases at TCP z 0.035-0.045
  and retreats straight up ~6 cm; distractor cubes in other colours; the button stays away from the loop.
- Compile without a model call: N and the colour from the instruction (model fallback with `plus/compile_prompt.md`
  only if the wording is unclear); target cube per colour, other cubes, button (grey structure, layout-region
  fallback, later re-detection) and disk from the reset frame (Compass1 compile only if vision finds no cube or disk).
- Disk tracker: purple pixels of front and wrist RGB-D on the table plane, a three-band ring fit (wrist preferred;
  fits with too little ring coverage are dropped), jump confirmation, constant-velocity least squares for the
  prediction a few steps ahead, still / moving state.
- Field: pick (policy, gripper term closes only over the target cube and keeps a held cube closed; the field lifts a
  held cube at once; ladder re-handoff -> field grasp, the aligned yaw nearest the start orientation) -> place (field
  primitive: rise to 12 cm, feed-forward chase of the predicted disk centre, commanded descent while following,
  release at 3.8 cm when aligned within 1.4 cm, retreat straight up to 13 cm; waits high when the disk runs out of
  reach or within 10 cm of the button) -> verify (moving disk: the count goes up only when the disk stops under the
  cube; still disk: the cube lies within 4.5 cm of its centre; otherwise pick again) -> press primitive when the ledger
  holds N (or with one cycle missing when the step budget cannot hold another).
- Premises every step without model calls: target cube seen, disk seen, TCP stalled, placement confirmed; breaks
  look or run the ladder. No rebuild: the layout the model would read does not change.
