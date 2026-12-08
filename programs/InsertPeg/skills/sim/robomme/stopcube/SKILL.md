---
name: stop-cube
description: Compile a timed press field for RoboMME StopCube (press the button just as the sliding cube reaches the target for the k-th time) and run it on the frozen pi0.5 policy with a fixed, an adaptive or an empty press-stage workspace.
---

# StopCube

**Capability focus:** Timing an event that appears only during the episode: the field counts the cube's visits
to the target and reads the cube's move interval from the camera, so that the press lands at the k-th crossing.
**Task module:** `sim/robomme/tasks/stopcube.py` (`StopCubeField`)  ·  **Benchmark source:** `robomme_env/StopCube.py`

## Task Contract
- Instruction: "press the button to stop the cube just as it reaches the target for the <k-th> time", k = 2-5.
- Scene: one 4 cm cube (any colour), a flat purple-and-white target disk, a grey button near (-0.2, 0).
- Motion: the cube slides back and forth on a 0.6 m line through the target centre, starting 0.30 m from it,
  one pass per move interval mi steps with smoothstep easing; it crosses the target at clock mi*(j + 1/2).
  mi is one of 60, 80, 120 and is not in the instruction. A press freezes the cube.
- Success: the gripper reaches the button (within 0.03 m in xy, below z 0.20), then the button is pressed
  (joint depth > 5 mm) while the cube is within 0.06 m (xy) of the target centre, at a clock in [mi*(k-1), mi*k].
- Failure: a press while the cube is more than 0.06 m from the target; clock beyond mi*k without a press.
- Known at reset: k and the layout. Appears only during the episode: the move interval and the crossing times.
- Look-alikes: the cube and the button are both cube-sized raised regions in the reset frame.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
T_k is the planned press step (Runtime Perception); n is the number of 1.2 cm steps a push needs from the
current height down to z 0.024. The gripper term keeps the gripper closed in every stage.

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `wait` | **ON**: target 5 cm above the cap; non-target bump "button gate" on the button (half 5 x 5 x 4.5 cm); guard 0.5 rejects chunks that reach it | 6 cm cylinder around the target, z <= 0.30 m | instruction | schedule fitted (ledger: mi, T_k) and step >= T_k - 26 -> `arm`; empty $W_k$ setting: step >= T_k - 30 -> `push` |
| `arm` | **ON**: target the pre-contact pose 0.050 m over the cap; no bumps | 6 cm cylinder around the pre-contact pose, z <= 0.30 m: the policy makes the press | press-first prompt (`press_prompt`) | press detected -> `done` (ledger: pressed by policy); step >= T_k - 3 -> `press`; adaptive $W_k$: step >= T_k + 1 - n while the policy is not descending -> `push` |
| `press` | **ON**: as `arm` | as `arm` | as `arm` | press detected -> `done`; adaptive $W_k$: step >= T_k + 1 - n -> `push` |
| `push` (adaptive $W_k$) | **ON**: recovery stage; the target term pushes the cap at 1.2 cm per step to z 0.024 and holds 6 steps | policy not queried during the push | - | press detected -> `done` (ledger: pressed by field); push ended -> `done` |
| `push` (empty $W_k$) | **ON**: target the pre-contact pose; the field moves there at 1.2 cm per step, holds, and pushes 3 points to z 0.024 starting at T_k - 3 | **empty** (radius 0): the field's target and gripper terms complete the press | - | press detected -> `done` (ledger: pressed by field) |
| `done` | **ON**: lift to at least 5 cm above the cap and hold | - | - | episode ends |

Ledger $m$: visit k, fitted schedule (mi, fit residual), planned press step T_k, detected press step and
height, who pressed, field actions, and the compile cross-check differences (`checks`).

The three COMPASS settings differ only in the press stage:
- **COMPASS (fixed $W_k$)** (arm `strict`): `wait` -> `arm` -> `press` -> `done`; every press is the policy's.
- **COMPASS (adaptive $W_k$)** (arm `contact`): as fixed, plus the `push` recovery stage when the policy has
  not pressed by step T_k + 1 - n.
- **COMPASS (empty $W_k$ for press)** (`empty_press` true): `wait` -> `push` with an empty $W_k$ -> `done`; the field's
  target and gripper terms time and complete the press at T_k.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump:** `prepare.sh` writes `front.png`, `overlay.png` (regions boxed and numbered), `regions.txt`
   / `regions.json` (id, colour, 3D centre, extent, pixel centre) and `meta.json` (instruction) to
   `$O/resets/StopCube/ep<i>/`. The task has no demonstration and needs no evidence tool.
2. **Model decision** (`compile_prompt.md`, schema `compiled.schema.json`) -> `compiled.json`:
   `button`, `cube`, `target` (region ids), `visit` (k, from the instruction's ordinal word), `notes` (merged or
   missing regions). The line of motion follows from the cube and target: cube start -> target centre.
3. **Cross-check** (`crosscheck.py`): the ordinal word of the instruction and a geometric binding (target = the
   low wide region with the most pixels; cube = the cube-sized raised region closest to 0.30 m from it; button =
   the remaining cube-sized region nearest (-0.2, 0)). A difference is written to `disagreement.txt` and shown
   to the model in one second call, whose answer is used.
4. **Layout verification at run time:** the runner re-detects the regions at reset and refuses the episode if
   any centre moved by more than 5 mm; the field refuses an episode without a model decision and records any
   difference from the geometric binding in the ledger `checks`.

## Runtime Perception (No Model Calls)
- **Cube tracker** (front RGB-D frame, every step): pixels with world z in 0.020-0.045 m within 3.5 cm of the
  line of motion and more than 5 cm from the button; their median position along the line, relative to the first
  measurement.
- **Schedule fit:** after 10 measurements, least squares of the measured positions against the motion law for
  mi = 60, 80, 120 with episode clock = control step + 1. The fit is used once the cube has moved more than 5 cm,
  the residual is below 2 cm and the next interval's residual is more than twice as large; then
  T_k = mi*(k - 1) + mi/2 - 1 (the control step at which the clock reaches the k-th crossing).
- **Press detection** (proprioception): TCP within 0.035 m (xy) of the button and below z 0.036.

## Deliverable Format
Files: `skills/sim/robomme/stopcube/`: `compile_prompt.md`, `compiled.schema.json`, `compile.json` (no extra
inputs), `opts.json`, `opts_empty.json` (empty $W_k$ for press); `sim/robomme/tools/stopcube/`: `crosscheck.py`,
`press_summary.py` (press timing per episode from run records).
```
cd sim/robomme
source paths.sh                                       # $O runs root, $PY interpreter
bash prepare.sh StopCube 0-49                         # layout dumps into $O/resets/StopCube/ep<i>/
bash compile_task.sh StopCube 0-49                    # one model decision per layout, cross-check, second call on a dispute
bash arm.sh StopCube 0-49 policy   <out>              # frozen policy alone
bash arm.sh StopCube 0-49 language <out>              # stage prompts only
bash arm.sh StopCube 0-49 waypoint <out>              # stage goal as a waypoint, then the policy
bash arm.sh StopCube 0-49 strict   <out>              # COMPASS (fixed W_k)
bash arm.sh StopCube 0-49 contact  <out>              # COMPASS (adaptive W_k)
bash arm.sh StopCube 0-49 empty    <out>              # COMPASS (empty W_k for press): opts_empty.json
python3 tools/stopcube/press_summary.py $O/<out>      # fitted interval, T_k, press step, who pressed
```

| Option | Delivered | Meaning |
| --- | --- | --- |
| `arm_lead` | 26 | steps before T_k at which `arm` starts and the press-first prompt is given |
| `lead` | 3 | steps before T_k at which `press` starts |
| `field_lead` | -1 | the adaptive push starts at T_k - field_lead - n |
| `floor` | false | no floor bump on the cap in `arm` |
| `press_prompt` | press-first instruction | stage prompt of `arm` and `press` |
| `empty_press`, `empty_lead`, `empty_shift` | true, 30, 0 | empty $W_k$ for press: `push` from T_k - 30, the push itself from T_k - 3 + empty_shift |

## Notes
- The workspace setting follows the arm: the `push` recovery stage exists under `contact` and `empty` only.
- `press_prompt` is a press-first instruction from the policy's training set ("first press the button, then pick
  up all cubes that have been highlighteted with white areas on the table"); it is passed verbatim, spelling
  included, exactly as it appears in the training instructions.
- The cube tracker needs the front depth image and the camera extrinsic; StopCube renders no visual cue and none
  is used.
- The schedule fit assumes the benchmark's motion law (0.6 m line, start 0.30 m from the target, smoothstep,
  mi in {60, 80, 120}).
