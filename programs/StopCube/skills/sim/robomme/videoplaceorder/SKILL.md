---
name: video-place-order
description: Compile a placement-order field for RoboMME and RoboMME-Plus VideoPlaceOrder (place the named cube on the disk it was put on k-th in the demonstration video, wherever that disk is now) from the demonstration and the reset layout, check its premise during execution, and run it on the frozen pi0.5 policy.
---

# VideoPlaceOrder

**Capability focus:** Memory of a demonstration: the order in which the named cube was put on several identical
disks, with each disk followed through every exchange of disk places that comes after its placement.
**Task module (delivered, Plus):** `sim/robomme/tasks/videoplaceorder_plus.py` (`VideoPlaceOrderPlusField`, the
VideoPlaceButton field on the VideoPlaceOrder decision) · **Runner:** `sim/robomme/plus_run_vpo.py`
(`run_plus_episode`).
**Compass1 baseline (kept for comparison, not delivered):** `tasks/videoplaceorder.py`,
`tools/videoplaceorder/demo_order.py` + `crosscheck.py`, `compile_prompt.md` / `compiled.schema.json` /
`compile.json` / `opts.json` in this directory; `plus_run_vpo.py --variant c1`.

## Task Contract
- Instruction: "watch the video carefully, then place the <colour> cube on the <first|second|third|fourth|...>
  target it was previously placed on".
- Public task statement (Plus README): longer sequences and more target motion; "Release the object and retreat
  upward after placement". Step limit `ceil(1.5 * oracle steps) + 200` (Plus README), read from the reset reply
  (`max_control_steps`).
- Scene (measured): purple-and-white ring disks (region top 9 mm), red / green / blue cubes, a button. Original
  RoboMME: 4 disks, 1-3 cubes, hard episodes add one exchange of two disks after the placements. RoboMME-Plus
  (the 3 released demonstrations, easy / medium / hard): 4 / 6 / 8 disks, three cubes in every layout,
  conditioning video 1312 / 1401 / 2702 frames, the named cube placed on 4 / 5 / 5 disks before it is put down on
  the bare table, 11 / 21 / 44 motion windows in which one or two pairs of disks exchange places by a half turn
  about the pair midpoint (about 30 frames each, throughout the video, also while the cube rests on a disk and
  after the last placement); other cubes are moved too (hard: the red cube is put on 5 disks after the blue
  cube's placements); hard has a coloured spotlight (`light_static_color`). No disk moved during the expert's
  execution in any of the three (work/ana/exec_motion.py); the expert released at TCP z 0.017-0.020 m and rose to
  0.062-0.066 m in the 20-22 frames before the episode ended.
- Release outcomes (measured on the original RoboMME, VideoPlaceOrder release probe `measure/probe_release_vpo.py`
  on dev episodes 0-7 plus 100 rollouts through the Plus pipeline): every release within 0.044 m (TCP xy at the
  release vs our disk estimate) of the named disk ended the episode in success; 0.045-0.051 m mixed; from 0.052 m
  on none ended it (47 target probes). Every release up to 0.045 m from another disk ended the episode in failure,
  0.047 m mixed, from 0.050 m on none ended it (32 wrong-disk probes; `work/probe/summary.txt`). These agree with the VideoPlaceButton measurements the field uses (DROP_RADIUS 0.044,
  DISK_BUMP_HALF 0.056).
- Known at reset: the instruction, the reset frame and every conditioning-video frame. Premise checked during
  execution: the disks stay on the places seen at the reset frame.
- Look-alikes: the disks, which are identical.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
As VideoPlaceButton (`skills/sim/robomme/videoplacebutton/SKILL.md`), with the VideoPlaceOrder decision; no
button bump (the button is not bound).
| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` | **ON**: target 5 cm above the named cube; bumps on the other cubes; gripper term open | 6 cm cylinder, z <= 0.30 m | instruction | cube held (opening 0.010-0.033) for 5 steps and lifted 3 cm -> `place` |
| `place` | **ON**: target over the compiled disk at z 0.099; low bumps (half 5.6 x 5.6 x 5 cm) on the other disks, bumps on the other cubes; gripper term closed (also while a premise break is unresolved) | 3 cm cylinder, z <= 0.30 m, guard 0.5 | instruction | opened within 0.044 m -> `retreat`; elsewhere -> `pick` at the release point; closed on nothing -> `pick` |
| `retreat` | **ON**: target 10 cm above the release point; gripper term open | 4 cm cylinder, z <= 0.40 m | instruction | until the episode ends |

Recovery stages: pick retry ladder (re-hand-over at the grasp pose, then the field closes and lifts 8 cm) and the
place timeout (64 steps holding within 3 cm of the disk: the field lowers the cube to grasp height + 1.2 cm and
opens).

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`plus_episode.write_layout_dump`): conditioning-video frames from `frames()` (front RGB-D, TCP,
   finger opening) + the reset frame, region table, overlay, `demo_sheet.png`.
2. **Evidence tool** `tools/videoplaceorder/order_tracks.py`: the VideoPlaceButton disk tracker
   (`tools/videoplacebutton/place_tracks.py`: disks of any non-neutral ring colour, places, exchange reading per
   motion window, disk identities followed to their final positions, rests of the named cube) plus the
   VideoPlaceOrder reading: placements = rests of the named cube on a disk (consecutive rests on one identity
   merged) and releases of the named cube on a disk where no rest was seen (finger opening: holding 0.010-0.033 m
   for >= 8 frames, then > 0.036 m; a release is the named cube's unless that cube is seen resting elsewhere
   before the next release); the ordinal word of the instruction; placement k -> identity -> final region.
   Writes `vpo_tracks.txt/json`, `vpo_track_sheet.jpg`.
3. **Model decision** (`plus/compile_prompt.md`, schema `plus/compiled.schema.json`, extra inputs `plus/compile.json`)
   -> `cube`, `other_cubes`, `placement_order`, `ordinal`, `target`, `other_targets`, `tracker_agrees`, `notes`.
4. **Cross-check** (`tools/videoplaceorder/vpo_compile.py`): colour, one region per disk (regions within 3 cm are
   one disk), other cubes, ordinal, `target = placement_order[ordinal-1]`, target = the tracker's choice,
   `tracker_agrees`. Any difference -> `disagreement.txt` and one second call, whose answer is used. Disk
   positions are attached from the tracker (`attach_xy`).

## Runtime Perception (No Model Calls)
- Cube re-localisation by colour before each pick query while the gripper is high.
- Premise monitor (`tasks/vpb_premises.py`, VideoPlaceButton v3 rules) on every step: a disk off every place
  opens a motion window and holds the release; at the close: exchange reading (target follows) -> target seen
  standing -> target hidden but all motion explained by other exchanges -> clean single relocation -> otherwise one
  model rebuild (`plus/rebuild/compile_prompt.md`); holds end RESERVE = 130 steps before the step limit (the place
  stage needed at most 104 steps from the grasp to the release in 50 VideoPlaceOrder runs, plus about 20 for the
  retreat); at most 3 rebuilds.

## Deliverable Format
Files: `plus/` (compile and rebuild prompts, schemas, `compile.json`, `opts.json` = `{}`), `sim/robomme/plus_run_vpo.py`,
`sim/robomme/tasks/videoplaceorder_plus.py`, `sim/robomme/tools/videoplaceorder/{order_tracks.py, vpo_compile.py}`.
```
cd sim/robomme
PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \
  $PY plus_run_vpo.py --seed <seed> --revision <commit> --out <dir>
# library: from plus_run_vpo import run_plus_episode; run_plus_episode(sim, out_dir, reset_kwargs={...})
# original RoboMME through the same pipeline: tools/videoplacebutton/fake_plus_sim.py <ep> <out> 500 --task VideoPlaceOrder [--inject '<json>']
```
