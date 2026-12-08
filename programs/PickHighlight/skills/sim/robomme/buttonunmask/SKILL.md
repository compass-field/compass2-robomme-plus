---
name: button-unmask
description: Compile a task field for RoboMME ButtonUnmask (press the button, then lift the container hiding the named cube, two in order in hard episodes) from the reset frame, in which the containers are away and the cubes visible, producing one compiled.json per layout that the frozen pi0.5 policy runs under.
---

# ButtonUnmask

**Capability focus:** Object permanence across an event at the start of control: the cubes are visible only in
the first frames, before identical containers come down over them; compilation binds each named cube's place
once, and the field keeps the binding while the policy presses the button and lifts the containers.
**Task module:** `sim/robomme/tasks/buttonunmask.py` (`ButtonUnmaskField`)  ·  **Benchmark source:** `robomme_env/ButtonUnmask.py`

## Task Contract
- Instruction: "first press the button, then pick up the container hiding the <c1> cube", with two targets
  followed by ", finally pick up another container hiding the <c2> cube".
- Scene: a button (top at z = 0.034 m), a red, a green and a blue cube, and identical white containers (3 easy,
  5 medium; hard asks for up to 15, as many as placement fits); easy and medium have one target, hard two.
- During episode steps 0-31 the containers are away; the reset observation shows the cubes and no containers.
  At step 32 every container comes straight down on its own place, one over each cube; the others hide
  nothing. Containers rest with their top at 0.073-0.075 m (half width 0.023-0.026 m). No demonstration.
- Success, in order: the button is pressed (cap travel above 5 mm); the target container's centre rises above
  z = 0.15 m; with two targets, the first is put down (centre at most 0.07 m high, not grasped, gripper above
  z = 0.05 m) and the second lifted. Step limit 1300.
- Failure: lifting any other container (including the first target during the second pick). The press stage
  has no failure check. All containers are look-alike objects.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
All stages: target tolerance $\Sigma_k$ = 6 cm. Container bumps: half width 0.026 m + 2 cm margin, up to 7 cm
above the 0.075 m top, on the compiled cube places and on containers seen during control; corrections in the
pick, lift and put-down stages detour at z = 0.26 m.

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `press` | **ON** — target potential 5 cm above the button; $\mathcal{N}_z$ = every container place, targets included | 6 cm cylinder, z ≤ 0.30 m; the policy presses | Instruction | Tip within 3.5 cm (xy) of the button below z = 0.030 m, then above 0.06 m: `presses_by` + who → `pick0` |
| `pick` (target $i$) | **ON** — target potential 5 cm above the container on target cube $i$; $\mathcal{N}_z$ = every other container and the button; gripper term open | 6 cm cylinder, z ≤ 0.45 m; the policy grasps inside | Instruction | Closed command with the fingers apart (> 0.004 m) for 5 steps at a tip height above 0.055 m (a rim closure): `grasps` + who → `lift` |
| `lift` (target $i$) | **ON** — target potential 0.13 m above the rim closure; $\mathcal{N}_z$ as in `pick`; gripper term closed | 8 cm cylinder, z ≤ 0.45 m; the policy lifts | Instruction | Rise of 0.110 m above the closure: `lifts_by` + who → `putdown` (first of two targets); fingers shut (< 0.004 m): container lost → `pick`; for the last target the evaluator's lift completes the task |
| `putdown` (target $i$) | **ON** — target potential 5 cm above the place the container came from; $\mathcal{N}_z$ as in `pick`; gripper term closed | 6 cm cylinder, z ≤ 0.45 m; the policy lowers and releases | Instruction | Gripper commanded open with finger > 0.036 m: `releases_by` + who, the release point becomes container $i$'s place; $i \to i + 1$, → `pick` |

Ledger $m$: `presses_by` (policy, policy after re-hand-over, field), `grasps` (policy, policy at the grasp pose,
field), `lifts_by`, `releases_by`, lowest tip height over the button, containers seen during control.

Recovery stages (field primitives):
- **Press re-hand-over:** after 80 steps inside the press $W_k$, or three chunks rejected for leaving it, without a
  press, the field brings the closed gripper to 1.2 cm above the button cap and hands over; the policy presses.
  At the next timeout, under **COMPASS (adaptive $W_k$)** $W_k$ becomes empty and the field pushes the button
  (1.2 cm below the cap top); under **COMPASS (fixed $W_k$)** the re-hand-over repeats.
- **Pick retry ladder** (gripper holding nothing). An attempt is two departures from $W_k$ without a grasp (a
  chunk rejected as leaving $W_k$, or for a potential increase right after leaving it; one departure after the
  first level), or 96 steps in $W_k$ with the gripper open. Level 1: the field brings the open
  gripper to the rim grasp pose (tip z = 0.066 m) and hands over; the policy closes. Under **COMPASS (adaptive
  $W_k$)** the next level empties $W_k$: the field closes at the grasp pose and lifts 15 cm.
- **Closure below the rim:** held for 20 steps with the closure below 0.055 m, the field opens the gripper in
  place; this counts as one departure.
- **Raise of a carried container:** when `lift` has lasted 48 steps, the field raises the held container to
  0.13 m above the closure (moving a carried object).
- **Put-down release:** after 64 steps holding within 4 cm (xy) of the place, the field lowers the container to
  the closure height + 1 cm, opens for 6 steps and rises 9.6 cm.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): reset frame `front.png` (cubes visible, containers away), front depth,
   region table `regions.json` / `regions.txt`, `overlay.png` (enlarged 4x, numbered regions) and `meta.json`
   in `$O/resets/ButtonUnmask/ep<i>/`. No evidence tool: the cubes are in the reset frame.
2. **Model decision** (`compile_prompt.md`, schema `compiled.schema.json`; inputs: the instruction, the two
   reset images and the region table) → `compiled.json`:

   | Field | Meaning |
   | --- | --- |
   | `button` | region of the button: goal of `press` |
   | `targets` | cube regions named in the instruction, in order; the container over each is the target of `pick` |
   | `non_target_cubes` | every other cube region: container places in $\mathcal{N}_z$ |
   | `notes` | one sentence on anything doubtful; not read by the field |
3. **Cross-check** (`tools/buttonunmask/crosscheck.py`): ids exist; the number of targets equals the number of
   cubes the instruction names; each target's colour estimate matches the colour word in order; the button is a
   grey or white region with a top at 0.025-0.045 m; button, targets and non-targets are disjoint and cover
   every raised region. A disputed layout gets one second call that sees the disagreement; its answer is used
   and the first is kept as `compiled_first.json`.
4. **Layout verification at run time** (`run.py`): the regions are detected again in the reset frame; a
   different region count or a centre moved by more than 5 mm stops the episode before control.

## Runtime Perception (No Model Calls)
From episode step 40, before each policy query, on the front RGB-D frame:
- **Containers seen:** a raised region with a top at 0.06-0.09 m and a half extent of 1.2-4 cm, more than 10 cm
  (xy) from the gripper and more than 5 cm from every known container place, is added as a non-target.
- **Target re-localisation** (`pick`, before the rim closure): the container-shaped region nearest the believed
  target place, within 8 cm and at least 2 cm nearer to it than to any other known container, becomes the
  target place (a closure that does not lift can push the container).

## Deliverable Format
Files: `skills/sim/robomme/buttonunmask/`: `compile_prompt.md`, `compiled.schema.json`, `opts.json`;
`sim/robomme/tools/buttonunmask/crosscheck.py`.
```
cd sim/robomme
source paths.sh                                     # $O runs root, $PY interpreter
bash prepare.sh ButtonUnmask 0-49                   # layout dumps into $O/resets/ButtonUnmask/ep<i>/
bash compile_task.sh ButtonUnmask 0-49              # one model decision per layout, cross-check, second call on a dispute
bash arm.sh ButtonUnmask 0-49 <arm> <out>           # arm: policy | language | waypoint | strict | contact
$PY summary.py $O/<out> --resets $O/resets/ButtonUnmask
```
`strict` runs **COMPASS (fixed $W_k$)** (the policy makes every contact), `contact` runs **COMPASS (adaptive $W_k$)**.

| Option | Delivered | Meaning |
| --- | --- | --- |
| `press_z` | 0.030 (default) | tip height over the button that counts as the low point of a press |
| `press_wait` | 80 (default) | steps inside the press $W_k$ before the press re-hand-over |
| `detect_containers`, `relocalise` | true, true (defaults) | the two image predicates of *Runtime Perception* |
| `hold_closed` | true (default) | `lift` stage with the gripper term closed after a rim closure |
| `guard` | 0 (default) | workspace guard of the `pick` stages |

## Notes
- The compile step relies on the reset frame showing the cubes before the containers come down; the policy
  receives the same frame, and no rendered cue is used.
- The press predicate is proprioceptive: the tip height over the button, not the cap travel.
- The same `opts.json` (`{}`, every option at its default) serves both COMPASS settings; `arm.sh` sets
  `COMPASS_FIELD_CONTACT`, which decides whether the field pushes the button and closes on a container itself.
