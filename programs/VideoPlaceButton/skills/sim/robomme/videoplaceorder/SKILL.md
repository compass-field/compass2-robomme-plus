---
name: video-place-order
description: Compile a placement-order field for RoboMME VideoPlaceOrder (place the named cube on the disk it was put on k-th in the demonstration video, wherever that disk is now) from the demonstration and the reset layout, and run it on the frozen pi0.5 policy.
---

# VideoPlaceOrder

**Capability focus:** Memory of a demonstration (the order in which one cube was put on several identical disks,
followed through an exchange of two disks after the placements) bound to one target disk before control.
**Task module:** `sim/robomme/tasks/videoplaceorder.py` (`VideoPlaceOrderField`)  ·  **Benchmark source:** `robomme_env/VideoPlaceOrder.py`

## Task Contract
- Instruction: "watch the video carefully, then place the <colour> cube on the <first|second|third|fourth> target
  it was previously placed on".
- Scene: four identical purple disks (radius 4 cm), a white button, one cube (easy) or three cubes of different
  colours (medium, hard).
- Demonstration (before control): the robot picks the cube, puts it on 2-4 distinct disks in turn (each at most
  once) with a button press somewhere in between, then puts it down on the bare table and returns home. Hard: two
  disks then exchange places while the arm holds still at about 0.2 m.
- Success, in order: the named cube is picked; it is put down within 5 cm (xy) of the centre of the disk that
  received it k-th. Step limit 1300.
- Failure: picking up any other cube; putting the cube down within 5 cm of any other disk.
- Known at reset: the instruction, the reset frame and every demonstration frame. Nothing new appears later.
- Look-alikes: the four disks are identical; only the demonstration tells them apart.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` | **ON**: target 5 cm above the cube top; non-target bumps on every other cube (half 4 cm in xy, 7 cm in z); gripper term open | 6 cm cylinder around the target, z <= 0.30 m | instruction | fingers hold a cube (opening 0.010-0.033, gripper closed) for 5 steps and the gripper rose 3 cm -> `place`; ledger: grasp and who closed |
| `place` | **ON**: target 5 cm above a cube resting on the target disk (z 0.099 m); bumps on the other cubes and on every other disk (half 6 cm in xy, 7 cm in z); gripper term closed, kept closed outside $W_k$ | 5 cm cylinder (the evaluator's radius), z <= 0.30 m, guard 0.5 | instruction | opening command over a held cube: ledger records who opened and the xy error; fingers open (> 0.036) within 5 cm of the target -> `done`, farther -> `pick` (cube believed at the release point); closed on nothing -> `pick` |
| `done` | **ON**: target 5 cm above the `place` target; same bumps; gripper term open | 6 cm cylinder, z <= 0.30 m | instruction | episode ends at the evaluator's placement check |

Ledger $m$: stage, grasps (closed by the policy, by the policy at the grasp pose, or by the field), releases
(opened by the policy or the field) and the xy error of each release to the target. The release is recorded at
the opening command, because the evaluator ends the episode on that step.

Recovery stages:
- **Pick retry ladder:** after two departures from $W_k$ without a grasp, the field brings the open gripper to the
  grasp pose (2.4 cm below the cube top) and hands over again (the policy closes). With adaptive $W_k$ the next
  level is an empty $W_k$ in which the field closes the gripper and lifts 8 cm.
- **Pick timeout:** 160 steps inside the pick workspace without a grasp count as two departures.
- **Release timeout:** after 64 steps holding the cube within 3 cm (xy) of the target, the field lowers it to
  1.2 cm above the grasp height over the target, opens and rises 7.2 cm.
- **Release retreat:** in `done`, while the open gripper is below 0.09 m, the field lifts it to 0.14 m.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump:** `prepare.sh` writes the reset frame, `overlay.png`, the region table and the demonstration
   (`demo.npz` with RGB-D frames and the robot's own finger opening and end-effector readings, `demo_sheet.png`)
   to `$O/resets/VideoPlaceOrder/ep<i>/`.
2. **Evidence tool** (`tools/videoplaceorder/prepare_extra.py` -> `demo_order.py`, demonstration readings and
   front RGB only):
   - releases: the finger opening goes from holding a cube (0.010-0.033 m for at least 8 frames; shorter holds
     are the button press) to open (> 0.036 m); the gripper xy in the last holding frame is the put-down point;
   - matching: a release within 5 cm of a disk region is a placement on that disk; a swap exchanges two
     positions, so the final disk regions serve for matching;
   - swap: after the last release, in frames where the arm stands still above 0.12 m, a disk position without
     purple in a 9 x 9 pixel window for at least 5 frames (and with purple in at least 5 others) was vacated; two
     vacated positions exchanged their disks.
   Writes `order.txt`, `order.json` and `order_sheet.png` (the scene after each release, three swap frames, the
   final frame with the region ids and the tool's order).
3. **Model decision** (`compile_prompt.md`, schema `compiled.schema.json`; extra inputs in `compile.json`:
   `demo_sheet.png`, `order_sheet.png`, `order.txt`) -> `compiled.json`: `cube` (region of the named cube),
   `other_cubes`, `placement_order` (disk regions in the order the cube was placed on them, final positions),
   `ordinal` (k), `target` (`placement_order[k-1]`), `other_targets` (every other disk), `tracker_agrees` (the
   model's reading of the frames matches the tool's), `notes`.
4. **Cross-check** (`crosscheck.py`): ids exist in the region table, the cube's colour and the ordinal match the
   instruction, `target` is entry k of the decision's own `placement_order` and not among `other_targets`, and
   `target` equals entry k of the tracker's order. A difference goes to `disagreement.txt` and one second model
   call, whose answer is used.
5. **Layout verification at run time:** the runner re-detects the regions at reset and refuses the episode if any
   centre moved by more than 5 mm.

## Runtime Perception (No Model Calls)
- **Cube re-localisation** (front RGB-D frame, before each `pick` query while the gripper is at least 3 cm above
  the cube top): the raised region of the cube's colour (top 0.03-0.075 m) nearest the believed position, within
  12 cm; the `pick` target follows it when it moved by 8 mm or more.

## Deliverable Format
Files: `skills/sim/robomme/videoplaceorder/`: `compile_prompt.md`, `compiled.schema.json`, `compile.json`,
`opts.json`; `sim/robomme/tools/videoplaceorder/`: `prepare_extra.py`, `demo_order.py` (evidence tool),
`crosscheck.py`.
```
cd sim/robomme
source paths.sh                                       # $O runs root, $PY interpreter
bash prepare.sh VideoPlaceOrder 0-49                  # layout dumps + placement-order tracker into $O/resets/VideoPlaceOrder/ep<i>/
bash compile_task.sh VideoPlaceOrder 0-49             # one model decision per layout, cross-check, second call on a dispute
bash arm.sh VideoPlaceOrder 0-49 <arm> <out>          # arm: policy | language | waypoint | strict | contact
$PY summary.py $O/<out>
```
`strict` runs **COMPASS (fixed $W_k$)** (the policy makes every contact), `contact` runs **COMPASS (adaptive $W_k$)**.

| Option | Delivered | Meaning |
| --- | --- | --- |
| `place_radius` | 0.05 (default) | radius of the `place` workspace |
| `dwell_max` | 64 (default) | steps holding over the target before the release timeout |
| `pick_dwell_max` | 160 (default) | steps in the pick workspace without a grasp before the retry ladder steps up |

`opts.json` is `{}`: the defaults are delivered. The task has no empty-$W_k$ setting.

## Notes
- The tracker needs the demonstration frames and the robot's own readings that `prepare.sh` stores in `demo.npz`.
- Every stage uses the instruction as its prompt $\ell_k$: the policy's training vocabulary has no words that name
  one of the identical disks, so the binding to the target disk is carried by the field.
- The swap rule of the tracker expects at most one exchanged pair; with more vacated positions it reports the swap
  as unclear and the model reads the frames itself.
- The same `opts.json` serves both COMPASS settings; `arm.sh` sets `COMPASS_FIELD_CONTACT`, which decides whether
  the field may close the gripper on the cube.
