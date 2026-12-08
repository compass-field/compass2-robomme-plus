---
name: swing-xtimes
description: Compile a swing-counting task field for RoboMME SwingXtimes (pick the named cube, carry it from the right-side to the left-side target N times, put it down, press the button) once per layout, producing compiled.json that the frozen pi0.5 policy runs under.
---

# SwingXtimes

**Capability focus:** Counting repetitions: the stage ledger counts the landings on the two targets and ends
the swings after exactly N, then hands over to put-down and the button press.
**Task module:** `sim/robomme/tasks/swingxtimes.py` (`SwingXtimesField`)  ·  **Benchmark source:** `robomme_env/SwingXtimes.py`

## Task Contract
- Instruction for N > 1: "pick up the <colour> cube, move it to the top of the right-side target, then move
  it to the top of the left-side target, repeating this back-and-forth motion <N> times, finally press the
  button to stop"; for N = 1: "... then put it down on the left-side target, finally press the button".
- Evaluator: pick (named cube above z = 0.05 m and grasped); N times right then left landing (cube centre
  within 0.03 m xy of the target centre and below z = 0.12 m); put down (cube released, cube z ≤ 0.2 m,
  gripper above 0.05 m); button (depth > 0.005). A landing counts on entry, with exit hysteresis 0.04 m /
  z 0.30 m: leaving and coming back is a new landing.
- Failure, in every stage: another cube picked up, the button pressed early, more than 2N landings.
- "Right" is the robot's right, the target with the smaller world y; in the front image it is on the left.
  The benchmark draws the landed target red while the cube is on it and for 20 steps after.
- Layouts: one cube with N = 1-3, or three cubes (one per colour) with N = 1-3; cubes in x ∈ [-0.35, 0.15],
  targets near y = ±0.2, button near (-0.2, 0), between the targets. Everything is visible at reset; step
  limit 1300.

## Where Field Guidance Happens (Stage-by-Stage Control Map)

All stages: target tolerance $\Sigma_k$ = 0.06 m per axis. Cube and button bumps are boxes of half-width
0.04 m and half-height 0.07 m (0.033 m while carrying); a target-disk bump has half-width 0.06 m and
half-height 0.14 m. $\ell^{N}$ = the repeated-swing training wording with "five times" and the compiled
colour ($\ell^{N}$ = the instruction when N = 1); $\ell^{1}$ = the single-swing wording ending "put it down on
the left-side target, finally press the button to stop".

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` | **ON** — target 5 cm above the named cube; gripper term open; $\mathcal{N}_z$ = other cubes, button | Cylinder r = 0.06 m, z ≤ 0.30 m. Retry ladder: after 2 departures without a grasp the open gripper is placed 2.4 cm below the cube top; after one more, **COMPASS (adaptive $W_k$)** empties $W_k$ and the field closes and lifts 8 cm | $\ell^{N}$ | Fingers 0.010-0.033 m with a closed command for 5 steps and a rise of 3 cm → `right1` (or the swing stage a drop interrupted); ledger records who closed |
| `right<k>` | **ON** — target 0.15 m above the right target; gripper term closed (open commands replaced by close); bumps on the other cubes and the button (low), and on the left target once the gripper is 0.15 m away from it | Cylinder r = 0.06 m, z ≤ 0.30 m | $\ell^{N}$ | Landing on the right target (highlight or geometry, below) → ledger `landings` + (right, k) → `left<k>`. After 240 steps without a landing the field carries the cube over the target and lowers the gripper to z = 0.09 m (a landing by the field) |
| `left<k>` | **ON** — as `right<k>` with the sides exchanged | Cylinder r = 0.06 m, z ≤ 0.30 m | $\ell^{N}$ | Landing on the left target → `right<k+1>` if k < N, else `putdown` at the landing point |
| `putdown` | **ON** — target at the last left landing point, z = 0.09 m; gripper term closed; bumps on the other cubes and the button (low), and on the right target once the gripper has left it | Cylinder r = 0.015 m, z ≤ 0.28 m (inside the evaluator's exit hysteresis) | $\ell^{1}$ | Gripper opens → release recorded → `press`. After 64 steps holding within 3 cm of the spot the field lowers the gripper to 2.1 cm above its height at the grasp and opens |
| `press` | **ON** — target 5 cm above the button; bumps on the other cubes and on the released cube | Cylinder r = 0.06 m, z ≤ 0.30 m | $\ell^{1}$ | Episode ends on the evaluator's button stage |

Recovery in the swing stages: an open gripper (a drop) or fingers closed on nothing for 5 steps returns to
`pick` at the gripper's position and resumes the same swing; for 25 steps after a drop the target's
highlight is watched, and a lit target counts as the landing.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): `$O/resets/SwingXtimes/ep<i>/` receives `meta.json` (instruction),
   `front.png` with `depth.npy`, the regions of the reset RGB-D frame (`regions.json`, `regions.txt`: id,
   kind, colour estimate, 3D centre and half extent in the robot frame, pixel centre) and `overlay.png`.
2. **Evidence:** the region table and the two images; no further evidence tool.
3. **Model decision** (`compile_task.sh`, prompt `compile_prompt.md`, schema `compiled.schema.json`), one
   call per layout, written to `compiled.json`:
   - `target_cube` — region of the named cube; its colour estimate is the colour the field detects during
     control (−1 if the cube has no region of its own);
   - `right_target`, `left_target` — the target disks on the robot's right (smaller y) and left;
   - `button`; `repeat` — N, the number of right-to-left swings; `non_target_cubes`; `notes`.
4. **Cross-check and second call:** `crosscheck.py` compares `repeat` and the bound cube's colour with
   regular-expression readings of the instruction and the two sides with world y. A disputed layout gets
   one second model call that is shown the disagreement; its answer is used as given and the first is kept
   as `compiled_first.json`. At run time the same checks are logged in the ledger as `checks`.
5. **Layout verification at run time:** `run.py` re-detects the regions in the reset frame and runs the
   episode only if every region centre is within 5 mm of the compiled layout.

## Runtime Perception (No Model Calls)
- **Cubes** (`detect_cubes` of `tasks/binfill.py`): at the first query every cube is detected by colour at
  top-face height in the front RGB-D frame; the named cube is the one of its colour nearest to the compiled
  region, and cubes of other colours that the reset regions missed (the region detector covers x ≥ −0.28 m)
  join $\mathcal{N}_z$. Before each pick query with the gripper 4 cm or more above the cube, the cube is
  re-localised to the same-coloured cube within 0.12 m.
- **Landing by highlight:** red pixels (hue < 12° or > 345°, saturation > 0.55, value > 0.3) whose
  back-projected height is below 0.03 m within 0.045 m of the stage's target centre, counted while the
  gripper is within 0.15 m (xy); a landing is ≥ 12 such pixels after the count was below 3 in this stage.
- **Landing by geometry:** holding, gripper within 0.02 m (xy) of the target centre and below z = 0.10 m.

## Deliverable Format
```
skills/sim/robomme/swingxtimes/
  SKILL.md              this control map
  compile_prompt.md     task text of the model decision
  compiled.schema.json  output schema of compiled.json
  opts.json             delivered task options
sim/robomme/tools/swingxtimes/
  crosscheck.py         mechanical cross-check of compiled.json (called by compile_task.sh)
sim/robomme/tasks/swingxtimes.py  SwingXtimesField: stages, ledger, transitions, gripper term, field primitives

cd sim/robomme
bash prepare.sh SwingXtimes 0-49                            # layout dumps into $O/resets/SwingXtimes/ep<i>/
bash compile_task.sh SwingXtimes 0-49                       # one model decision per layout, cross-check, second call on a dispute
bash arm.sh SwingXtimes 0-49 policy   swingxtimes_policy    # frozen policy with the instruction
bash arm.sh SwingXtimes 0-49 language swingxtimes_language  # COMPASS-language
bash arm.sh SwingXtimes 0-49 waypoint swingxtimes_waypoint  # COMPASS-waypoint
bash arm.sh SwingXtimes 0-49 strict   swingxtimes_strict    # COMPASS (fixed W_k)
bash arm.sh SwingXtimes 0-49 contact  swingxtimes_contact   # COMPASS (adaptive W_k)
```
Run records go to `$O/<out>/ep<i>_<mode>.json` and `$O/<out>/runs.jsonl`.

| Option (`opts.json`) | Delivered | Meaning |
| --- | --- | --- |
| `arm_after_leaving` | `true` | Bump on the target just landed on is armed once the gripper has left it |
| `tight_putdown` | `true` | Put-down goal and 1.5 cm workspace at the last landing point |
| `low_bumps` | `true` | Bumps of half-height 0.033 m on the button and other cubes while carrying |
| `gripper_hold` | `true` | Gripper term keeps the gripper closed in the swing stages |
| `stage_prompts`, `highlight`, `recovery`, `dwell_release`, `swing_timeout` | `true` (default) | Stage prompts, highlight landing, pick ladder, put-down release, swing timeout |
| `instruction_rule` | `false` (default) | `true` takes colour, N and sides from the instruction rules instead of `compiled.json` |

## Notes
- Landing detection uses the red highlight the benchmark renders on the landed target in the front camera.
- `target_cube` must be bound to a region: without it the field has no compiled colour and the episode is
  not run.
- The gripper term is applied by wrapping `runtime.Episode.step` when `tasks/swingxtimes.py` is imported;
  it acts in every arm that builds the field (language, waypoint, strict, contact).
- An episode without `compiled.json`, or whose reset scene differs from the compiled layout, is not run.

## Plus (RoboMME-Plus, COMPASS2)
- Entry point `sim/robomme/plus_run_sx.py` (variant `plus`; `c1` runs the sections above as the baseline). Field
  `tasks/swingxtimes_plus.py`, shared disk tracker `tasks/plus_disks.py`, compile helpers
  `tools/swingxtimes/plus_check.py`, offline harness `tools/swingxtimes/fake_plus_sx.py` (original RoboMME with
  Plus wording, 4-6 swings, either start side, dodging targets, disco light and forced drops injected).
- Plus patterns (three released demonstrations): wording "move it to the <s1>-side target and then to the
  <s2>-side target, repeating this <s1>-to-<s2> swing motion <n> times, then put down the cube and press the button";
  n 4-6, start right or left; the arm starts at TCP z 0.52 and the wrist camera sees the whole table; easy has three
  cubes, medium (dark, moving coloured light spots) and hard one cube; in medium / hard the targets slide 4-7 cm away
  from an approaching cube (0-4 times per visit, >= 16 steps apart) and a visit counts once the target has settled
  with the cube over it; a counted visit draws red/white rings on a disk 1.5-2 mm higher for 20-40 steps; the expert
  carries at TCP z 0.072-0.075, puts the cube back where it was picked and presses with closed fingers.
- Compile: the scene by depth from the reset frame (two flat 8 cm disks, cubes with hue, the button on its base
  plate; `plus_check.scene`), the instruction by rule (colour, n, start side); one model call
  (`plus/compile_prompt.md`, front + wrist images, wrist region table) names the cube and the button and reads n and
  the start side; a disagreement with the rules or the scene sends one second call whose answer is used; without an
  answer the mechanical decision is used.
- Field: pick (policy, Compass1 prompt and recovery ladder; cube re-localised by depth, other cubes skipped) -> lift
  -> 2n visits alternating from the start side (field carries on `field.correction_path` channel stages with an
  empty policy workspace, around bumps on the other target, the other cubes and the button; the aim follows the
  tracked disk, so a dodging target is chased) -> put-down (rise to 0.17, carry to the pick spot or the nearest free
  spot, lower, open) -> press (closed fingers, up to 3 pushes).
- Visit count: the disk's highlight (red share >= 0.3 in either view, or in the front view the disk >= 1 mm above
  its stage baseline and >= 9.6 mm; 2 consecutive frames, after the disk was seen clear in that stage, cube within
  5 cm and held at its grasp width: a falling cube or a red cube lying on the disk is not a visit). Without a highlight after 25 steps over
  a still target: a side look (gripper 8 cm toward the table middle, z 0.12) re-measures the disk; a geometric count
  (cube within 1.2 cm of a disk still for 30 steps) only after a side look, logged as unconfirmed.
- Premises every step without model calls: target disk seen (else a look from above), cube held (fingers closing on
  nothing or opening -> pick again; the cube is searched from where it was last held, on the whole table, other
  cubes skipped, named colour preferred), cube not seen near the pick goal for 3 queries (re-aim), the policy closing on nothing during the pick
  (counted as a failed attempt of the Compass1 recovery ladder), release
  stalled, put-down timeout. Every hook is wrapped: a field error is logged and counted, never raised.
