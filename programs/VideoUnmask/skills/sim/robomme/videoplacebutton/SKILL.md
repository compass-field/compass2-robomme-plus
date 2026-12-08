---
name: video-place-button
description: Compile a placement field for RoboMME and RoboMME-Plus VideoPlaceButton (place the named cube on the disk it was dropped on before or after the button press in the demonstration video) from the demonstration and the reset layout, check its premise during execution, and run it on the frozen pi0.5 policy.
---

# VideoPlaceButton

**Capability focus:** Memory of a demonstration: which of several identical disks received the cube before or
after the button press, followed through every exchange of disk places that comes after it.
**Task module:** `sim/robomme/tasks/videoplacebutton.py` (`VideoPlaceButtonField`)

## Task Contract
- Instruction: "watch the video carefully, then place the <colour> cube on the target right <before|after> the
  button was pressed" (original); RoboMME-Plus: "... on the target where it was first placed after the button was
  pressed" (all 3 released Plus demonstrations).
- Public task statement: the instruction above, and "Release the object and retreat upward after placement".
- Scene (measured in our 50 layout dumps): purple-and-white ring disks (region top at 9 mm), red / green / blue
  cubes (one per colour), a button. Easy: 1 cube, 3 disks; medium: 3 cubes, 4 disks; hard: as medium, plus one
  exchange of two disks.
- Demonstration (before control; as observed in the layout dumps): pick the cube -> drop it on a first disk ->
  press the button -> pick -> drop it on a second disk -> pick -> put it down on the bare table -> (hard) two
  disks exchange places by sliding. "Before" names the first disk, "after" the second.
- Release outcomes (measured on the original RoboMME from our own rollouts and release probes, TCP xy at the
  release vs our disk estimate): within 0.044 m of the named disk every release ended the episode in success;
  0.044-0.055 m mixed; from 0.056 m on none ended it. Releases up to about 0.05 m from another disk ended the
  episode in failure. The runner (`runtime.py`) sets the step limit.
- RoboMME-Plus (measured on the 3 released demonstrations, easy / medium / hard): 4 / 6 / 7 disks; the ring colour
  can vary (magenta instead of purple in the easy one); red, green and blue cubes in every layout; the video is
  longer (955-2005 frames) and other cubes are moved too; the named cube can be dropped on several disks; at
  almost every step of the demonstration one or two pairs of disks exchange places by a half turn about the pair
  midpoint (about 30 frames each; the path across the pair axis reaches about 0.155 m), also after the last drop.
  No disk moved during the expert's execution. Step limit `ceil(1.5 * oracle steps) + 200` (Plus README); the
  oracle used 192-216 steps.
- Known at reset: the instruction, the reset frame and every demonstration frame. Premise checked during
  execution: the disks stay on the places seen at the reset frame (see Runtime Perception).
- Look-alikes: the disks, which are identical.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` | **ON**: target 5 cm above the named cube; non-target bumps on the other cubes (cube + 2 cm, half-height 7 cm) and the button (half 4 x 4 x 7 cm); gripper term open | 6 cm cylinder around the target, z <= 0.30 m | instruction | fingers hold a cube (opening 0.010-0.033) for 5 steps and the gripper rose 3 cm -> `place`; ledger: grasp and who closed |
| `place` | **ON**: target over the compiled disk at z 0.099; low bumps on the other disks (half 5.6 x 5.6 x 5 cm at table height: the largest failing release offset measured near another disk, 0.051 m, plus 5 mm), bumps on the other cubes and the button; gripper term closed | 3 cm cylinder around the target, z <= 0.30 m, guard 0.5: every release the policy made inside it in our rollouts ended in success (TCP offset at most 0.047 m) | instruction | gripper opened within 0.044 m (measured) of the disk -> `retreat` (ledger: release); opened elsewhere -> `pick` at the release point; closed on nothing -> `pick` |
| `retreat` | **ON**: target 10 cm above the release point; bumps on the other cubes and the button; gripper term keeps the gripper open | 4 cm cylinder, z <= 0.40 m | instruction | until the episode ends |

Ledger $m$: grasps (closed by the policy, by the policy at the grasp pose, or by the field) and releases (xy
error to the disk, distance to the nearest other disk, released by the policy or the field).

Recovery stages:
- **Pick retry ladder:** after two departures from $W_k$ without a grasp, the field brings the open gripper to the
  grasp pose and hands over again (the policy closes). With adaptive $W_k$ the next level is an empty $W_k$ in which
  the field closes the gripper and lifts 8 cm.
- **Place timeout:** after 64 steps holding the cube within 3 cm (xy) of the disk, the field lowers it over the
  disk to its grasp height plus 1.2 cm and opens (release over the placement goal).

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump:** `prepare.sh` writes the reset frame, `overlay.png`, the region table and the demonstration
   (`demo.npz` with RGB-D frames, `demo_sheet.png`) to `$O/resets/VideoPlaceButton/ep<i>/`.
2. **Evidence tool** (`tools/videoplacebutton/prepare_extra.py` -> `place_tracks.py`, demonstration RGB-D and
   robot readings only): disks are flat raised regions below 2 cm of any non-neutral colour, fragments within 3 cm
   merged, sizes normalised by the squared camera distance. Places = disk positions at the first frame showing
   all disks. Motion windows = runs of frames with a disk more than 2 cm from every place; in each window pairs
   of places are chosen greedily by the frames they explain (a detection in the band between the two places whose
   mirror image about the midpoint is also seen, or lies on the pair's path while the mirror point is hidden),
   and the swept angle about the midpoint tells an exchange (half turn) from other motion. Disk identities follow
   the exchanges. Button presses from the robot readings (TCP within 3 cm of the button, below 5 cm, gripper
   closed). Rests of the named cube (still at cube height for at least 6 frames) and the disk under each. The
   instruction is read against the press ("before": last drop starting before it; "after" / "first placed
   after": first drop starting after it). Writes `vpb_tracks.txt` / `vpb_tracks.json` and `vpb_track_sheet.jpg`.
   On the 50 original dumps it gives the same final disk as the earlier tracker in all 50 (49 answers, 1 none);
   on the 3 Plus demonstrations it gives the expert's release disk.
3. **Model decision** (`tools/videoplacebutton/model_compile.py`; prompt `compile_prompt.md`, schema
   `compiled.schema.json`, extra inputs in `compile.json`: `demo_sheet.png`, `vpb_track_sheet.jpg`,
   `vpb_tracks.txt`): `target_cube`, `place_target` (the disk to place on, after the exchange), `other_targets`,
   `non_target_cubes`, `button` (region ids), `tracker_agrees`, `notes`.
4. **Cross-check and second call** (same driver): the target region has the instruction's colour, the disks bound
   are the disk regions of the table, the other cubes and the button are regions of their kind, `place_target`
   equals the tracker's choice (when it has one), `tracker_agrees` is true. Any difference goes to
   `disagreement.txt` and one second model call, whose answer is used.
5. **Disk positions** (`attach_xy.py`): `place_xy` is the tracker's disk centre nearest the model's
   `place_target` region (within 4 cm, else that region's centre), `other_disk_xy` the other tracker disks;
   `compiled.json` also records `decided_by: "model"` and the cross-check. Positions only: the disk is the model's.
6. **Layout verification at run time:** the runner refuses the episode if any reset region moved by more than 5 mm;
   the field refuses a decision not made by the model.

## Runtime Perception and Premise Check
- **Premise check** (`tasks/vpb_premises.py`, every control step, front RGB-D, no model call): the disks of the
  frame (same detector as the tracker) must stand on the compiled places. A disk more than 2 cm from every place
  is in transit: the premise is broken. The field then holds the cube (gripper term closed, no place-timeout
  release) and keeps the frames until the disks settle (8 steps without transit with every place occupied, or
  40 steps without transit). The tracker's exchange reading runs on the kept frames and the target follows the
  exchanges (no model call). Only a well-supported non-exchange motion (mirrored in at least 5 frames) asks for a
  **model rebuild**: one call (`rebuild/compile_prompt.md`) on a contact sheet of the kept frames, which names
  the region the chosen disk now occupies.
- **Cube re-localisation** (front RGB-D frame, before each `pick` query while the gripper is at least 3 cm above
  the cube top): the raised region of the cube's colour nearest the believed position; the belief moves when the
  region is at least 8 mm away. After a release off the disk the belief is the release position.

## Deliverable Format
Files: `skills/sim/robomme/videoplacebutton/`: `compile_prompt.md`, `compiled.schema.json`, `compile.json`,
`opts.json`, `rebuild/` (rebuild prompt); `sim/robomme/tools/videoplacebutton/`: `prepare_extra.py`,
`place_tracks.py` (evidence tool), `model_compile.py` and `attach_xy.py` (compile driver), `plus_h5_dump.py`
(layout dumps of the released Plus demonstrations), `fake_plus_sim.py` (PlusSim-like wrapper of the original
environment for offline tests); `sim/robomme/plus_run.py` + `plus_episode.py` (one RoboMME-Plus episode through
a PlusSim-like interface: reset, video, dump, tracker, compile, field run).
```
cd sim/robomme
source paths.sh                                       # $O runs root, $PY interpreter
bash prepare.sh VideoPlaceButton 0-49                 # layout dumps + demonstration tracker into $O/resets/VideoPlaceButton/ep<i>/
COMPILE_MODEL=gpt-6.1-sol python3 tools/videoplacebutton/model_compile.py $O/resets/VideoPlaceButton 0-49
                                                      # model decision, cross-check, second call on a dispute, disk positions
bash arm.sh VideoPlaceButton 0-49 <arm> <out>         # arm: policy | language | waypoint | strict | contact
```
`strict` runs **COMPASS (fixed $W_k$)** (the policy makes every contact), `contact` runs **COMPASS (adaptive $W_k$)**.

| Option | Delivered | Meaning |
| --- | --- | --- |
| `field_contact` | true (default) | allows the field-closing level of the retry ladder; with a fixed $W_k$ the runtime stops the ladder at the re-hand-over either way |
| `place_radius`, `guard` | 0.03, 0.5 | radius and guard of the place workspace |
| `relocalise_cube`, `retreat` | true, true | cube re-localisation; `retreat` stage after a release on the disk |

## Notes
- Compile with `model_compile.py`, not `compile_task.sh`: the field runs only decisions that carry
  `decided_by: "model"` and the tracker's disk positions.
- The tracker needs the demonstration frames (`demo.npz`) and, for the press, the robot's TCP and gripper
  readings; without them it falls back to the original order (first rest = before, second = after).
- `model_compile.py` takes the model, parallel calls, timeout and retries from `COMPILE_MODEL`, `COMPILE_JOBS`,
  `COMPILE_TIMEOUT`, `COMPILE_RETRIES`, as `compile_task.sh` does.
