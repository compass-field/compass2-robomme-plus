---
name: button-unmask-swap
description: Compile a task field for RoboMME ButtonUnmaskSwap (press both buttons, then lift the container hiding each named cube while identical containers are swapped during control) once per layout, producing compiled.json that the frozen pi0.5 policy runs under.
---

# ButtonUnmaskSwap

**Capability focus:** Object permanence through an event that happens during control: identical containers
cover the cubes and are swapped while the policy presses the buttons; the field binds the cubes at compile
time and follows the containers in the live front RGB-D frames.
**Task module:** `sim/robomme/tasks/buttonunmaskswap.py` (`ButtonUnmaskSwapField`)  ·  **Benchmark source:** `robomme_env/ButtonUnmaskSwap.py`

## Task Contract
- Instruction: "first press both buttons on the table, then pick up the container hiding the <c1> cube[,
  finally pick up another container hiding the <c2> cube]".
- Evaluator: press one button, then the other (a button counts once, at more than 5 mm travel); lift the
  container that first covered cube c1 until its centre is above z = 0.15 m; with two cubes, put it down
  (centre z ≤ 0.07 m, released, gripper above 0.05 m) and lift the c2 container. Lifting any other container
  above 0.15 m in a pick or put-down stage fails; the button stages have no failure check.
- Known at reset: the cubes and the two buttons, no containers. At step 32 identical containers drop onto the
  cubes (three, or four with one empty). From step 64, one to three pairwise swaps of 50 steps each move
  them; afterwards each cube is under the container that first covered it.
- Containers rest with their centre at z = 0.052 m and their top at 0.075 m (half width 0.023-0.027 m), so a
  lift is a rise of about 0.10 m. No demonstration; step limit 1300.

## Where Field Guidance Happens (Stage-by-Stage Control Map)

All stages: target tolerance $\Sigma_k$ = 0.06 m per axis; $W_k$ is a vertical cylinder of radius 0.06 m
around the goal. Container bumps are boxes of half-width 0.046 m reaching 0.145 m above the table, on the
cube slots until the tracker starts and on the tracked positions afterwards. $\ell^{press}$ = "first press
both buttons on the table"; $\ell^{pick}_i$ = "watch the video carefully, then pick up the container hiding
the <colour i> cube"; $\ell^{put}$ = the two-container form "..., finally pick up another container hiding
the <c2> cube".

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `press0` | **ON** — target 5 cm above the button nearer to the measured gripper (re-chosen every step); $\mathcal{N}_z$ = containers | z ≤ 0.30 m; the policy presses. After 64 steps inside $W_k$ without a press, **COMPASS (adaptive $W_k$)** empties $W_k$ and the field pushes the closed gripper down to z = 0.026 m and back up | $\ell^{press}$ | Gripper tip within 3.5 cm (xy) of an unpressed button and below z = 0.033 m → ledger `pressed` + button, `presses_by` + who → `press1` |
| `press1` | **ON** — target 5 cm above the remaining button; bumps on the containers and on the pressed button (centred on the table, half-height 0.09 m, so leaving it upward is downhill) | As `press0` | $\ell^{press}$ | Press of the remaining button → `wait` |
| `wait` | **Primitive** — target at z = 0.25 m over the midpoint of the buttons; the field holds the arm still while the containers move | z ≤ 0.40 m | $\ell^{press}$ | Tracker reports the containers static → containers bound (targets in instruction order) → `pick0`; after step 274 the known positions are bound |
| `pick<i>` | **ON** — target 5 cm above the tracked container of target i; gripper term open; bumps on every other container, including the other target; detours at z = 0.26 m | z ≤ 0.45 m, excluding the cores of the non-target bumps. Retry ladder: after 2 departures without a grasp the open gripper is placed 2.4 cm below the container top; after one more, **COMPASS (adaptive $W_k$)** empties $W_k$ and the field closes and lifts 15 cm | $\ell^{pick}_i$ | Closed command with the fingers apart (> 0.004 m) for 5 steps → grasp recorded; a rise of 0.115 m above the grasp height → `putdown0` (two targets); the last lift completes the task |
| `putdown0` | **ON** — target 5 cm above the place the first container came from; gripper term closed; bumps on the non-target containers | z ≤ 0.45 m, excluding the bump cores | $\ell^{put}$ | Gripper opens → release point stored → `pick1`. After 64 steps holding within 4 cm of the goal the field lowers the gripper to 1 cm above its height at the grasp and opens |

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): `$O/resets/ButtonUnmaskSwap/ep<i>/` receives `meta.json` (instruction),
   `front.png` with `depth.npy`, the regions of the reset RGB-D frame (`regions.json`, `regions.txt`: id,
   kind, colour estimate, 3D centre and half extent in the robot frame, pixel centre) and `overlay.png`.
2. **Evidence:** the region table and the two images; the containers do not exist yet, so the decision binds
   the cubes and the tracker carries the binding through the swaps.
3. **Model decision** (`compile_task.sh`, prompt `compile_prompt.md`, schema `compiled.schema.json`), one
   call per layout, written to `compiled.json`:
   - `buttons` — the two button regions;
   - `targets` — the cube regions named in the instruction, in order; their colour estimates name the colour
     in $\ell^{pick}_i$, and their number sets the number of pick stages;
   - `non_target_cubes` — all other cube regions; `notes` — one sentence on anything doubtful.
4. **Cross-check and second call:** `crosscheck.py` checks the target regions' colours against the
   instruction's colour words in order, that the buttons are two grey regions at button height, and that the
   non-target cubes are the remaining cube regions. A disputed layout gets one second model call that is
   shown the disagreement; its answer is used as given and the first is kept as `compiled_first.json`. At
   run time the colour check and the button count are logged as events.
5. **Layout verification at run time:** `run.py` re-detects the regions in the reset frame and runs the
   episode only if every region centre is within 5 mm of the compiled layout.

## Runtime Perception (No Model Calls)
- **Container tops** (`detect_containers`): pixels of the front RGB-D frame whose back-projected height is in
  0.060-0.085 m, with x ∈ (−0.15, 0.35) m and |y| < 0.35 m; components of at least 8 pixels. The arm, higher
  than the band, is excluded before labelling.
- **Tracker** (`ContainerTracker`): starts on three consecutive frames with the same count, at least the
  number of compiled cubes; each container takes the compiled cube within 3 cm of it. Each step,
  constant-velocity prediction and Hungarian assignment; frames with another count are skipped. Done when,
  after step 114, no container has moved more than 3 mm over a 10-step window for 30 steps (at the latest at
  step 244); final positions snap to the nearest initial slot within 3 cm.
- **Re-localisation:** before each pick query, with the open gripper above 0.12 m, the target container moves
  to the detected top within 8 cm that is nearer to it than to any other container.

## Deliverable Format
```
skills/sim/robomme/buttonunmaskswap/
  SKILL.md              this control map
  compile_prompt.md     task text of the model decision
  compiled.schema.json  output schema of compiled.json
  opts.json             delivered task options
sim/robomme/tools/buttonunmaskswap/
  crosscheck.py         mechanical cross-check of compiled.json (called by compile_task.sh)
sim/robomme/tasks/buttonunmaskswap.py  ButtonUnmaskSwapField, ContainerTracker; pick stages from tasks/videounmask.py

cd sim/robomme
bash prepare.sh ButtonUnmaskSwap 0-49                          # layout dumps into $O/resets/ButtonUnmaskSwap/ep<i>/
bash compile_task.sh ButtonUnmaskSwap 0-49                     # one model decision per layout, cross-check, second call on a dispute
bash arm.sh ButtonUnmaskSwap 0-49 policy   bus_policy          # frozen policy with the instruction
bash arm.sh ButtonUnmaskSwap 0-49 language bus_language        # COMPASS-language
bash arm.sh ButtonUnmaskSwap 0-49 waypoint bus_waypoint        # COMPASS-waypoint
bash arm.sh ButtonUnmaskSwap 0-49 strict   bus_strict          # COMPASS (fixed W_k)
bash arm.sh ButtonUnmaskSwap 0-49 contact  bus_contact         # COMPASS (adaptive W_k)
```
Run records go to `$O/<out>/ep<i>_<mode>.json` and `$O/<out>/runs.jsonl`.

| Option (`opts.json`) | Delivered | Meaning |
| --- | --- | --- |
| `follow` | `true` | `press0` targets the button nearer to the gripper (either order is accepted) |
| `guard` | `true` | Pick and put-down workspaces exclude the non-target bump cores |
| `relocalise` | `true` | Re-localise the target container before each pick query |
| `prompts` | `"a"` | Stage prompts above; `"b"`: press prompt "first press the button"; `"c"`: press stages keep the instruction; `"task"`: the instruction in every stage |
| `press_z`, `press_xy`, `press_dwell`, `wait_still` | 0.033, 0.035, 64, `true` (default) | Press predicate height and radius, press timeout, hold still during the swaps |
| `press_closed` | `false` (default) | `true` counts a press only with closed fingers (< 0.01 m) |

## Notes
- The press predicate is proprioceptive (gripper-tip height near a button); with open fingers the button cap
  can fit between them, which `press_closed` excludes.
- The tracker needs the front depth image at every step; the swaps happen during the press stages.
- In **COMPASS (fixed $W_k$)** the runtime refuses the "push the button" and field-grasp primitives, so every
  press and grasp is the policy's.
- An episode without `compiled.json`, or whose reset scene differs from the compiled layout, is not run.

## RoboMME-Plus Variant (COMPASS2, `plus/`)

Entry point `sim/robomme/plus_run_bus.py` (`run_plus_episode(sim, out_dir, reset_kwargs=...)`), field
`sim/robomme/tasks/buttonunmaskswap_plus.py`, shared container tracker `sim/robomme/tasks/plus_containers.py`.
Plus differs from the original task: 8-11 identical containers drop onto the cubes at the start and wander
(all at once, ~3-9 mm/step; in hard ones forever, also during picks); three ordered pickups; both presses must
register before control step 180; a pillar hides part of the table from the front camera (medium, hard).

- Compile (one model call, a second only when `tools/buttonunmaskswap/plus_crosscheck.py` disagrees): buttons,
  targets in instruction order and every cube, as WRIST region ids (the wrist camera at the reset pose sees the
  whole table top-down, also behind the pillar).
- Tracking (every step, no model calls): container top faces in the 0.062-0.084 m band from front and wrist
  depth, Hungarian assignment with coasting and re-acquisition; identities of tracks that were unseen together
  near one detection are merged (premise break, the MAP track is used).
- Presses: field primitives as soon as the containers are down, but only while no container is (predicted) in
  the front camera's pillar shadow (the wrist sees only the button during a press); latest start leaves 45 steps
  per remaining press before the deadline.
- Watch at a high pose until the containers are still for 20 steps (or step 300), then pick: while the target
  moves faster than 1.2 mm/step the field holds the TCP 13 cm over it (Plus containers stop under a hovering
  TCP); once still under the TCP, the policy (pi0.5, frozen) grasps; grasp check against the tracks (wrong
  container: release); lifted 12 cm: the field puts it down on a free spot; next target.
- Development harness: `tools/buttonunmaskswap/fake_plus_bus.py` runs original episodes through the same
  interface with injected Plus patterns (`wander`, `pillar`); its ground truth log is for offline diagnosis only.
