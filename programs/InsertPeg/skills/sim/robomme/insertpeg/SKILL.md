---
name: insert-peg
description: Compile a peg-insertion field for RoboMME InsertPeg (grasp the end of the peg that was grasped in the demonstration video and insert the other end into the box from the demonstrated side) from the demonstration and the reset layout, and run it on the frozen pi0.5 policy with a fixed, an adaptive or an empty insert-stage workspace.
---

# InsertPeg

**Capability focus:** Memory of a demonstration (which end of which of three identical pegs was grasped, and
from which side of the box it was inserted) and the approach of a carried object to a narrow entrance: the
field aligns the carried peg with the hole axis measured from the camera and turns it so that the right end
points into the box.
**Task module:** `sim/robomme/tasks/insertpeg.py` (`InsertPegField`)  ·  **Benchmark source:** `robomme_env/InsertPeg.py`

## Task Contract
- Instruction: "watch the video carefully, then grasp the same end of the same peg you've picked before and
  insert it into the same side of the box".
- Scene: three identical 10 cm pegs (2 x 2 cm section), each made of two 5 cm halves ("ends") of two different
  colours shared by all pegs; one box (8 cm cube, top at 0.08 m) with a 3.4 cm square hole along its local x
  axis, yawed so that the hole axis lies within 20 deg of world y.
- Demonstration (before control): the robot grasps one end of one peg, lifts it, turns it and inserts the other
  end into the box from one side; then every peg is put back where it started.
- Success, in order: the grasped end's centre is above 0.10 m and closer to the gripper than the other end; then
  the other end's centre is within 5 cm of the box centre, closer than the grasped end, with the gripper on the
  demonstrated side ("left" = larger world y = the robot's left). Step limit 1300.
- Failure: grasping the other end or another peg; inserting the grasped end; inserting from the other side.
- Known at reset: the instruction, the reset frame and every demonstration frame. Nothing new appears later.
- Look-alikes: the three pegs and the two ends of each peg differ only in position and colour order.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
s is the demonstrated side (+1 left, -1 right); the hole axis u and the box centre are measured at the first
query (Runtime Perception). Distances "out" are along s*u from the box centre.

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` | **ON**: target 5 cm above the grasp end; non-target bumps on the other end of the same peg (half 3 cm in xy), on both ends of the other pegs (half 3.5 cm) and on the box (half 6.5 x 6.5 x 9 cm); gripper term open, and kept open when the policy closes below 0.05 m nearer a non-target end than the grasp end | 3.5 cm cylinder around the target, z <= 0.30 m, guard 0.5 | instruction | gripper closed below 0.04 m within 4.5 cm (xy) of the grasp end, then fingers holding (0.003-0.033) above 0.07 m -> `insert`; ledger: grasp and who closed; the side of the hand on which the insert end lies is kept for the yaw term |
| `insert` | **ON**: target 0.22 m out along world y on side s at z 0.15 m; bump on the box (half 6 cm, centre z 0.04) outside $W_k$, so a low approach from the other side detours over it; gripper term closed | the whole demonstrated side: a 1 m cylinder whose boundary runs 4.5 cm past the box centre, z <= 0.40 m | instruction | gripper below 0.11 m, 0.05-0.30 m out and within 0.10 m of the axis -> `align` (ledger: aligns); fingers below 0.002 for 5 steps -> `pick` (ledger: lost) |
| `align` | **ON**: target on the hole axis 0.13 m out at z 0.045 m, tolerance diagonal in the hole-axis frame (across 2 cm, along 15 cm, z 1.5 cm); yaw term; gripper term closed | the entrance: a box in the hole-axis frame, from 0.10 m inside to 0.145 m out, 2.5 cm to each side of the axis, z <= 0.055 m; empty while the insert end points more than 30 deg away from the box | instruction | leaves the corridor (0.03-0.34 m out, within 0.12 m of the axis, below 0.16 m) -> `insert`; peg lost -> `pick`; episode ends at the evaluator's insertion |

**Orientation term of the carried peg.** In `insert` and `align`, field corrections keep the gripper orientation
the policy has given the peg rather than turning back toward the home orientation. **Yaw term** (field
primitive, no contact): in `align`, outside the entrance and at least 0.12 m out, when the insert end points more
than 6 deg off the axis into the box, the field turns the gripper about world z in place, at most 90 deg per
primitive and 2 deg per step, in the direction that keeps the wrist joint within +-2.85 rad (no turn when neither
direction fits), at most 6 turns per episode. The insert end's direction is the hand x axis after the grasp (the
closing fingers square the peg up), on the side taken from the compiled end positions.

Ledger $m$: stage, grasps (closed by the policy, by the policy at the grasp pose, or by the field), recovery
level, gripper closures kept open near a non-target end, lost pegs, entries into `align`, yaw turns, the measured
hole axis, the steps at which the peg was aligned at the entrance (direction within 10 deg, within 1.5 cm of the
axis, within 1 cm of hole height), and field insertions.

Recovery stages:
- **Pick retry ladder:** after two departures from $W_k$ without a grasp (160 steps in the pick workspace with the
  gripper open count as one), the field brings the open gripper to the grasp pose (z 0.012 m) and hands over
  again (the policy closes). With adaptive $W_k$ the next level is an empty $W_k$ in which the field closes the
  gripper and lifts 10 cm.
- **Lost peg:** back in `pick`, the field opens the gripper and rises to 0.25 m so that the camera sees the
  table, then re-localises the peg (Runtime Perception).

The three COMPASS settings differ in the workspace of the contact steps:
- **COMPASS (fixed $W_k$)** (arm `strict`): the policy grasps and pushes the peg into the hole.
- **COMPASS (adaptive $W_k$)** (arm `contact`): as fixed, plus the empty-$W_k$ level of the pick retry ladder.
- **COMPASS (empty $W_k$ for insert)** (arm `empty`, `insert_empty` true): `align` has an empty $W_k$; once the
  insert end points into the box within 6 deg, the field's target and gripper terms bring the peg to the standoff
  0.13 m out on the axis at hole height and push it to 0.06 m out at 4 mm per step, at most three times
  (ledger: inserted by the field). The pick retry ladder is the adaptive one.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump:** `prepare.sh` writes the reset frame, `overlay.png`, the region table (each peg end is its own
   region), the reset depth and the demonstration (`demo.npz` with RGB-D frames and the robot's own finger
   opening and end-effector readings, `demo_sheet.png`) to `$O/resets/InsertPeg/ep<i>/`.
2. **Evidence tool** (`tools/insertpeg/prepare_extra.py` -> `demo_evidence.py`, the robot's own demonstration
   readings): the grasp is the first frame in which the open fingers close below 0.036 m; the end-effector there
   is the grasp point, matched to the nearest peg-end region, and the nearest region of the other colour within
   8 cm is the other end. The insertion is the closed-gripper frame below 0.08 m nearest the box; its sign of
   (y - box y) is the side. When the grasp point is more than 3 cm from every region (peg merged into the box
   region or hidden), the other end is estimated from peg-height pixels of the reset depth. Writes
   `demo_evidence.txt`, `demo_evidence.json` and `demo_keyframes.png` (grasp and insertion frames, marked).
3. **Model decision** (`compile_prompt.md`, schema `compiled.schema.json`; extra inputs in `compile.json`:
   `demo_sheet.png`, `demo_keyframes.png`, `demo_evidence.txt`) -> `compiled.json`: `grasp_end`, `insert_end`
   (region ids, 0 when that end is not in the table), `grasp_xy`, `insert_xy` (end centres), `box`,
   `other_peg_ends`, `side`, `evidence_agrees` (the model's reading of the frames matches the tool's), `notes`.
4. **Cross-check** (`crosscheck.py`): ids exist and are distinct, `grasp_xy` / `insert_xy` are the region centres,
   the two ends are 3-8 cm apart and of different colours, `grasp_xy` is within 3 cm of the recorded grasp point
   (and `grasp_end` is the tool's region), `side` is the recorded side. A difference goes to `disagreement.txt` and
   one second model call, whose answer is used.
5. **Layout verification at run time:** the runner re-detects the regions at reset and refuses the episode if any
   centre moved by more than 5 mm.

## Runtime Perception (No Model Calls)
- **Hole axis** (front depth, first query): points at 0.07-0.095 m within 7.5 cm of the box region; the
  minimum-area rectangle of the top face (1 deg steps) gives the box centre and, as the edge closest to world y,
  the hole axis.
- **Entrance gate and alignment** (before each query in `insert` / `align`): insert-end direction error from the
  gripper yaw, offsets along and across the axis from the measured end-effector position.
- **Peg re-localisation** (front RGB-D frame, after a lost peg, before up to four queries): peg-end regions (top
  0.012-0.04 m) within 0.25 m of the loss point and away from the other pegs; the nearest pair of the grasp and the
  insert colour 3-8 cm apart, otherwise the nearest grasp-colour region with an insert-colour region within 9 cm.

## Deliverable Format
Files: `skills/sim/robomme/insertpeg/`: `compile_prompt.md`, `compiled.schema.json`, `compile.json`, `opts.json`,
`opts_empty.json` (empty $W_k$ for insert); `sim/robomme/tools/insertpeg/`: `prepare_extra.py`, `demo_evidence.py`
(evidence tool), `crosscheck.py`, `box_axis.py` (hole axis), `report.py`, `events.py`, `primitives.py`,
`approach.py` (run summaries).
```
cd sim/robomme
source paths.sh                                       # $O runs root, $PY interpreter
bash prepare.sh InsertPeg 0-49                        # layout dumps + demonstration evidence into $O/resets/InsertPeg/ep<i>/
bash compile_task.sh InsertPeg 0-49                   # one model decision per layout, cross-check, second call on a dispute
bash arm.sh InsertPeg 0-49 <arm> <out>                # arm: policy | language | waypoint | strict | contact | empty
$PY tools/insertpeg/report.py $O/<out>                # per episode: stage durations, alignment, turns, losses, who acted
$PY tools/insertpeg/primitives.py $O/<out>            # field primitives by name and episode
```

| Option | Delivered | Meaning |
| --- | --- | --- |
| `early_turn` | false | no yaw turn in `insert` (a reversed peg high on the demonstrated side is turned only in `align`) |
| `insert_empty` | false; true in `opts_empty.json` | empty $W_k$ for `align`, the field pushes the peg in |
| `keep_orientation`, `yaw_term`, `box_axis`, `align` | true (defaults) | orientation term of the carried peg, yaw term, measured hole axis, `align` stage |
| `reversed_gate`, `axis_ws`, `insert_box_bump`, `wrong_end_open` | true (defaults) | entrance gate, entrance workspace in the hole-axis frame, box bump in `insert`, wrong-end gripper term |
| `tight_z` | false (default) | entrance workspace top 0.05 m with a small margin |
| `side_off`, `goal_z`, `r_pick` | 0.22, 0.15, 0.035 (defaults) | `insert` target offset and height, pick workspace radius |

## Notes
- The evidence tool needs the demonstration frames and the robot's own readings that `prepare.sh` stores in
  `demo.npz`, and the reset depth for a grasped end that is not in the region table.
- The hole axis needs the front depth image and the camera extrinsic; the top face gives the axis modulo 90 deg,
  resolved by the task rule that it lies within 20 deg of world y.
- The orientation term of the carried peg is applied by wrapping `runtime.cartesian_to_joint` in the task module
  for the `insert` and `align` stages.
- The box renders a red disk when an insertion counts; it is not used.
- `arm.sh` sets `COMPASS_FIELD_CONTACT` (0 for `strict`, 1 for `contact` and `empty`), which decides whether the
  field may close the gripper on the peg or push it into the hole.

## RoboMME-Plus (COMPASS2, `plus_run_ip.py`, tag `ip-plus-final`)

The Plus runner does not use the compile above. Per episode: box from the front depth (`tools/insertpeg/plus_hole.py
box_top`), video evidence (`tools/insertpeg/plus_ip_video.py`: grasp event, insert direction, side from the hand's
nearest approach to the box), peg section from the reset depth, then `tasks/insertpeg_plus.py`
(`InsertPegPlusField`). No model call unless the video gives no grasp or side (then this skill's compile fills it).

- Pick (policy, workspace at the video's grasp point): wrong-end closures are kept open; a closure more than 6 mm
  above the peg centre is kept open (a shallow grip pivots on the hole edge); a grip reading > 0.013 (peg on its
  diagonal or across its corners) is released; after two such grips, or a stalled pick, the field re-hands over at
  the video's grasp pose and yaw (waiting above until the hand has turned), then closes itself.
- Lift, carry, look (field channel stages): the hand looks at the entrance face turned 90 deg from the insert yaw
  (the held peg hides the face otherwise); per view the face gap (`hole_face`) and the held peg (`peg_held`, wrist
  and front depth) are measured.
- Insertion line: hole centre from the face gap (median of views, bias-corrected), the peg's height and in-hand yaw
  from the wrist (yaw kept up to 8 deg, up to 16 deg if the front camera agrees within 4 deg); no lateral
  correction (the jaws centre the peg); TCP - peg centre range -8..+25 mm.
- Push (channel stage with an empty workspace): fast to the face, 1 mm/action inside; at the first jam a slide
  search (tip pressed 1.2 mm on the face, 0.3 mm-pitch spiral to 2 mm), then a grid search of (across, z, yaw)
  offsets; hold, then one deeper push.
- Known limit: holes with ~0.2 mm clearance (Plus hard, 20.4 mm) were not entered in 3 starts.
