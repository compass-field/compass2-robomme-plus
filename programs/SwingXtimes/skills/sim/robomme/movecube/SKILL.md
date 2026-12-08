---
name: move-cube
description: Compile a manner-specific task field for RoboMME MoveCube (move the red cube onto the target disk the way the demonstration did) from the reset frame and the demonstration, producing compiled.json per layout and runs with the frozen policy.
---

# MoveCube

**Capability focus:** Memory of a demonstration: the manner (grasp and put down, push with the closed gripper,
or sweep with the peg) is shown only before control and selects one of three stage chains.
**Task module:** `sim/robomme/tasks/movecube.py` (`MoveCubeField`)  ·  **Benchmark source:** `robomme_env/MoveCube.py`

## Task Contract
- Instruction: "watch the video carefully, then move the cube to the target in the same manner as before". It
  does not name the manner; the demonstration shows it on a first layout, then cube, peg and disk are moved to
  a second layout and control starts.
- Objects, all visible at reset, nothing appears later: red cube (4 cm, top 0.04 m), purple-and-white target
  disk (8 cm across, top about 0.009 m), salmon peg (two 0.1 m links, 2 cm section, top about 0.022 m).
  Look-alikes: cube and peg both read as red; they differ in height and saturation.
- `grasp_putdown`: pick up the cube (fails if the peg is picked up or the cube reaches 0.048 m of the disk
  first), then cube within 0.05 m (xy) of the disk, released, cube z <= 0.2 m, TCP z > 0.05 m.
- `gripper_push`: cube within 0.048 m of the disk with both fingers open (> 0.02); fails if the cube or the peg
  is ever picked up.
- `peg_push`: pick up the peg first (fails if the cube is picked up or reaches the disk first), then cube
  within 0.048 m of the disk with both fingers open. Step limit 1300.
- Known at reset: instruction, reset RGB-D, every demonstration frame and the robot's own eef and finger
  readings during the demonstration.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
One chain per compiled manner. Every stage prompt $\ell_k$ is the task instruction (the policy's training
prompt). Workspaces are vertical cylinders (radius, top height).

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` (grasp_putdown) | **ON** — target 5 cm above the cube top; 6 bumps along the peg; ring of 8 low bumps 5.5 cm around the cube; gripper open | r 0.025 m, z <= 0.30, guard 0.5 | instruction | finger 0.012-0.030 while closed for 5 steps and a 3 cm rise -> `place`; `grasps` += cube with who closed |
| `place` | **ON until $W_k$** — target over the disk at z 0.099; low peg bumps; gripper closed | r 0.03 m, z <= 0.30 | instruction | gripper opens within 0.05 m of the disk -> `retreat`, elsewhere -> `pick`; cube lost -> `pick`; `releases` += step, xy error |
| `retreat` | **ON** — 10 cm above the release point; peg bumps; gripper open | r 0.04 m, z <= 0.40 | instruction | none (the evaluator ends the episode) |
| `approach` (gripper_push) | **ON** — target 6.5 cm behind the cube on the cube-disk line, z 0.025; bumps on peg and cube (detours pass over at 0.12 m); gripper term closed | r 0.03 m, z <= 0.06 | instruction | within 2.5 cm of the goal -> `push` |
| `push` | **ON** — target behind the tracked cube; low peg bumps, cube bump, rebuilt when the cube moves 1 cm; gripper term closed | corridor: centre between cube and disk, r = half their distance + 0.08 m, z <= 0.12 | instruction | tracked cube within 0.040 m of the disk -> gripper term opens (`field_opens`); no success 24 steps later or 240 steps in the stage -> `approach` |
| `pick_peg` (peg_push) | **ON** — target 5 cm above the centre of the peg link farther from the cube; bumps on cube and disk (none on a re-pick); gripper open | r 0.07 m, z <= 0.30, guard 0.5 | instruction | finger 0.004-0.015 while closed for 5 steps and a 3 cm rise -> `align`; `grasps` += peg |
| `align` | **ON** — sweep start: the far link of the held peg 7 cm behind the cube on the cube-disk line, z 0.035; bumps on cube and disk; gripper term keeps the peg | r 0.02 m, z <= 0.06 | instruction | within 3 cm of the goal -> `hook`; peg lost -> `pick_peg` |
| `hook` | **ON** — target = sweep start; bumps on cube and disk, rebuilt as the cube moves; gripper term keeps the peg | centre between cube and disk, r = half their distance + 0.18 m, z <= 0.30, guard 0.5 | instruction | tracked cube within 0.040 m -> gripper term opens; no success 24 steps later -> `pick_peg`; 96 steps without 2 cm progress -> `align`; peg let go early -> `pick_peg` |

Recovery in `pick` and `pick_peg`: two departures from $W_k$ or 48 steps in $W_k$ without a grasp move the
open gripper to the grasp pose and hand over again. **COMPASS (adaptive $W_k$)** continues with an empty $W_k$:
the field's target and gripper terms close on the object and lift 8 cm; at the `hook` timeout the field sweeps
the cube once with the carried peg along the cube-disk line. **COMPASS (fixed $W_k$)** repeats the hand-over and
re-aligns. In `place`, 64 steps held over the disk make the field lower to z 0.075 and open.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): reset frame, depth, region table and overlay, demonstration RGB-D with the
   eef and gripper rows (`demo.npz`), contact sheet `demo_sheet.png`.
2. **Evidence tool** (`tools/movecube/prepare_extra.py`, `manner.py`): `demo_proprio.txt` lists each closure
   of the gripper in the demonstration with its settled finger opening (cube about 0.018, peg about 0.009,
   nothing about 0.000) and the arm's motion while closed, plus the tool's reading of the manner.
3. **Model decision** (`compile_prompt.md`, `compiled.schema.json`; inputs: instruction, reset frame, overlay,
   region table, `demo_sheet.png`, `demo_proprio.txt`). `compiled.json`: `manner` (the model's own reading of
   the demonstration), `cube`, `peg`, `target` (region ids), `tool_agrees`, `notes`.
4. **Cross-check** (`crosscheck.py`): manner against the tool's reading, bound regions against their object
   heights, three distinct regions. A dispute writes `disagreement.txt` for one second call, whose answer is used.
5. **Layout verification**: `run.py` re-detects the regions in the reset frame and refuses a layout that moved
   by more than 5 mm. The field merges the purple and white parts of the disk within 6 cm into one target.

## Runtime Perception (No Model Calls)
- **Cube:** saturated red pixels of the front RGB-D with the top face at 0.030-0.052 m; re-localised before
  each query in `pick` / `approach` while the gripper is above 0.08 m, tracked every step in `push` / `hook`.
- **Peg on the table:** salmon pixels below 3 cm, principal axis, accepted at 0.14-0.26 m length; refined at
  the first query and after a drop.
- **Peg in the hand:** salmon pixels above 1.2 cm within 0.25 m of the gripper; the far end of their axis
  sets the sweep start of `align` / `hook`.

## Deliverable Format
`skills/sim/robomme/movecube/`: `SKILL.md`, `compile_prompt.md`, `compiled.schema.json`, `compile.json`,
`opts.json`; `sim/robomme/tools/movecube/`: `prepare_extra.py`, `manner.py`, `crosscheck.py`, `summarize.py`,
`check_field.py`.

```bash
cd sim/robomme
source paths.sh                                  # $O runs root, $PY interpreter
bash prepare.sh MoveCube 0-49                    # layout dumps + demo_proprio.txt in $O/resets/MoveCube/ep<i>/
bash compile_task.sh MoveCube 0-49               # model decision, crosscheck.py, second call on a dispute
bash arm.sh MoveCube 0-49 strict movecube_strict     # COMPASS (fixed W_k)
bash arm.sh MoveCube 0-49 contact movecube_contact   # COMPASS (adaptive W_k)
bash arm.sh MoveCube 0-49 policy movecube_policy     # frozen policy alone (also: language, waypoint)
python3 tools/movecube/summarize.py $O/movecube_strict $O/movecube_contact --resets $O/resets/MoveCube
$PY tools/movecube/check_field.py $O/resets/MoveCube 0-49   # offline: first stage of each manner per layout
```

| Option (`opts.json`) | Value | Effect |
| --- | --- | --- |
| `pick_ring` | true | low bumps around the cube in `pick` |
| `pick_timeout` | 48 | steps in a pick $W_k$ without a grasp before the retry ladder steps up |
| `hook_start` | true | `align` stage to the sweep start; the `hook` goal is the sweep start |
| `hook_bumps` | true | bumps on cube and disk while the peg is held |
| `repick_free` | true | no cube or disk bumps when the peg is picked again |
| `hold_peg` | true | gripper term keeps the peg held until the cube is on the disk |
| `open_dist` | 0.040 | tracked cube-disk distance (m) at which the gripper term opens |
| `field_contact` | true | allows the empty-$W_k$ recovery; `arm.sh strict` turns it off (`COMPASS_FIELD_CONTACT=0`) |

## Notes
- The dump must hold the demonstration proprioception (`eef`, `gripper` in `demo.npz`, written by
  `dump_reset.py`); `prepare_extra.py` reports episodes without it.
- Uses the front RGB-D and its calibration, eef position and finger opening; no simulator state.
- `run.py` skips episodes without `compiled.json`; the manner is never chosen at run time.
- Corrections turn the gripper back to its home orientation (runtime default).
