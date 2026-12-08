---
name: video-unmask-swap
description: Compile a task field for RoboMME VideoUnmaskSwap (lift the container hiding the named cube, one or two in order, after a demonstration in which identical containers swap places) from the demonstration and the reset frame, producing one compiled.json per layout that the frozen visuomotor policy runs under.
---

# VideoUnmaskSwap

**Capability focus:** Memory of a demonstration. Which identical container hides which cube is visible only
in the demonstration delivered at reset; compilation binds it to the containers' final positions once, so the
field carries the identities through control.
**Task module:** `sim/robomme/tasks/videounmask.py` (`VideoUnmaskField`)  ·  **Benchmark source:** `robomme_env/VideoUnmaskSwap.py`

## Task Contract
- Instruction: "watch the video carefully, then pick up the container hiding the <colour> cube", with two
  targets followed by ", finally pick up another container hiding the <colour> cube".
- Scene: 3 (easy) or 4 (medium, hard) identical white containers on the table, each over one cube or nothing.
- Demonstration, delivered at reset before the first action: the cubes are visible, the containers come down
  over them, then container pairs swap places 1-2 (easy, medium) or 2-3 (hard) times. Control starts from the
  last frame of the demonstration.
- Targets: 1-2 (easy), 1 (medium), 2 (hard).
- Success: the target container's centre rises above z = 0.15 m; with two targets, the first is then put down
  (centre at most 0.07 m high, not grasped, gripper above z = 0.05 m) and the second lifted.
- Failure: lifting any other container above z = 0.15 m. All containers are look-alike objects.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
All stages: target tolerance $\Sigma_k$ = 6 cm; $W_k$ is a vertical cylinder of radius 6 cm around the stage
goal, up to z = 0.45 m; a container bump covers the container footprint (mean target half extent) plus a
2 cm margin, up to 7 cm above its top; corrections detour at z = 0.26 m.

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` (target $i$) | **ON** — target potential 5 cm above the top of target container $i$; $\mathcal{N}_z$ = every non-target container and the other target; gripper term open | Around the pre-grasp goal; the policy grasps and lifts inside | "watch the video carefully, then pick up the container hiding the <colour $i$> cube" | Gripper commanded closed with finger opening > 4 mm for 5 steps: the ledger records who closed the gripper. A rise of 0.115 m above the grasp height $\to$ `putdown` (first of two targets); for the last target this lift completes the task |
| `putdown` (target $i$) | **ON** — target potential 5 cm above the place container $i$ was lifted from; $\mathcal{N}_z$ = every non-target container; gripper term closed | Above that place; the policy lowers and releases inside | Instruction | Gripper opened (finger > 0.036 m, commanded open): container $i$'s position is set to the release position; $i \to i + 1$, $\to$ `pick` |

Recovery stages (field primitives):
- **Pick-stage retry budget** (`PickRecovery`, while the gripper holds nothing): after two departures from
  $W_k$ without a grasp (a chunk rejected as leaving $W_k$, or rejected for a potential increase right after
  leaving it), the field moves the open gripper to the grasp pose (2.4 cm below the container top) and hands
  over again; each further departure repeats this. Under **COMPASS (adaptive $W_k$)** the next departure
  empties $W_k$: the field's target and gripper terms close at the grasp pose and lift 15 cm.
- **Put-down timeout**: after 64 steps holding within 4 cm of the goal axis, the gripper term lowers the
  gripper to the grasp height + 1 cm, opens for 6 steps and rises 9.6 cm.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): last reset frame `front.png`, front depth, region table `regions.json` /
   `regions.txt` (id, kind, colour, 3D centre and half extent in the robot frame, pixel centre),
   `overlay.png` (enlarged 4x, numbered regions), `meta.json` (instruction, camera extrinsic), the full
   demonstration `demo.npz` (front RGB and depth, robot readings) and `demo_sheet.png` (24 evenly sampled
   frames labelled with their index) in `$O/resets/VideoUnmaskSwap/ep<i>/`.
2. **Evidence tool** (`prepare_extra.py` runs `video_tracks.py`): in every demonstration frame, raised regions
   with a top above 0.06 m are containers. Tracks start at the first frame that shows the largest number of
   containers; frames with fewer detections (containers passing each other) are skipped, and each complete
   frame is assigned to the tracks by minimum-cost matching against constant-velocity predictions. A track
   covers the coloured cube (top 0.03-0.055 m, seen before the containers come down) within 3.5 cm of its
   start and ends at the final region within 3 cm of its end. Writes `tracks.json`, `tracks.txt` and
   `track_sheet.png` (sampled frames with each track's number drawn above its container).
3. **Model decision** (`compile_prompt.md`, schema `compiled.schema.json`, extra inputs in `compile.json`): one
   call with the instruction, `front.png`, `overlay.png`, `demo_sheet.png`, `track_sheet.png`, the region
   table and `tracks.txt`. The model follows the containers through the sampled frames itself and compares
   its reading with the tracker's table. It writes `compiled.json`:

   | Field | Meaning |
   | --- | --- |
   | `targets` | regions (final positions) of the containers to lift, in instruction order: targets of `pick` |
   | `non_targets` | regions of all other containers: $\mathcal{N}_z$ |
   | `tracker_agrees` | whether the model's own reading of the demonstration matches the tracker for the targets |
   | `notes` | one sentence on anything doubtful; not read by the field |
4. **Cross-check** (`crosscheck.py`): ids exist; the number of targets equals the number of containers the
   instruction names; the targets equal the tracker's final regions for the named colours; no region is both
   target and non-target. A disputed layout gets one second call that sees the disagreement; its answer is
   used and the first is kept as `compiled_first.json`.
5. **Layout verification at run time** (`run.py`): the regions are detected again in the reset frame; a
   different region count or a centre moved by more than 5 mm stops the episode before control.

## Deliverable Format
```
skills/sim/robomme/videounmaskswap/
  SKILL.md               this document
  compile_prompt.md      prompt of the per-layout model decision
  compiled.schema.json   schema of compiled.json
  compile.json           extra inputs of the model call (demo_sheet.png, track_sheet.png, tracks.txt)
  opts.json              delivered task options ({}: class defaults)
sim/robomme/tools/videounmaskswap/
  prepare_extra.py       runs the demonstration tracker after the layout dump
  crosscheck.py          cross-check of the decisions against the instruction and the tracker
sim/robomme/video_tracks.py  demonstration tracker
sim/robomme/tasks/videounmask.py  VideoUnmaskField: stages, ledger, transition predicates, recovery stages

cd sim/robomme
bash prepare.sh VideoUnmaskSwap 0-49               # layout dumps + tracks in $O/resets/VideoUnmaskSwap/ep<i>/
bash compile_task.sh VideoUnmaskSwap 0-49          # compiled.json per layout
bash arm.sh VideoUnmaskSwap 0-49 strict  <out>     # COMPASS (fixed W_k)
bash arm.sh VideoUnmaskSwap 0-49 contact <out>     # COMPASS (adaptive W_k)
bash arm.sh VideoUnmaskSwap 0-49 policy|language|waypoint <out>   # base policy, COMPASS-language, COMPASS-waypoint
```
Results are written to `$O/<out>/runs.jsonl`, with one record and video per episode.

| Option | Default | Effect |
| --- | --- | --- |
| `stage_prompts` | `true` | one single-container prompt per target as in the map; `false` uses the instruction in every stage |
| `ladder` | `false` | `true` builds the VideoUnmask stage set (`VideoUnmaskLadderField`, see [`videounmask`](../videounmask/SKILL.md)) instead of this map |

## RoboMME-Plus Variant (COMPASS2, `plus/`)

Entry point `sim/robomme/plus_run_vus.py` (same CLI as the other Plus runners: `--seed --revision --out`;
`run_plus_episode(sim, out_dir, reset_kwargs=..., variant="plus"|"c1")`), field
`sim/robomme/tasks/videounmaskswap_plus.py` (the ButtonUnmaskSwap Plus stage set without presses), shared container
tracker `sim/robomme/tasks/plus_containers.py`, evidence `tools/videounmaskswap/plus_video.py`, compile
`tools/videounmaskswap/vus_compile.py`. Plus differs from the original task (measured on the three demos):
7 (easy) or 10 (medium, hard) cubes, each under its own container; the conditioning video (robot still at the
reset pose) shows the cubes, the containers dropping at frame ~37, then all containers wandering (median
3.4 mm/step, >= 8 cm apart) until ~65 steps into control; goals of 3-5 ordered pickups, including
"all containers hiding green cubes"; a pillar at (0.20, 0.024) hides part of the table from the front camera.

- Evidence (no model call, ~5 s): cube inventory from front and wrist RGB-D before the drop (colour classes,
  same-colour parts within 5 cm are one cube), numbered by (x, y); the container tracker starts on the drop
  frame with one track per cube and runs through the whole video and on into control (video frame t is step
  t - len(video)), so identities are never re-derived at the start of control.
- Compile (one model call, ~10 s, a second only when the colour-name cross-check disagrees): the instruction and
  the numbered inventory sheet give the ordered cube ids ("all <colour>" = every cube of that colour).
- Control: wait until the tracks are still, then per target: the field follows a moving target 13 cm over it, the
  policy (pi0.5, frozen) grasps once it is still under the TCP; grasp check against the tracks; lifted 12 cm: the
  field puts it down on a free spot; next target.
- Premises every step, no model calls: target unseen (look from the reset pose), wrong container grasped
  (release), a track sitting on a completed container's put-down spot while that container's track left it
  (keys swapped), no gripper closing above TCP z 0.08 in a pick stage, a closed gripper stopped below 0.0365
  holds a container across its diagonal.
- Rebuild (model call): only when a target's identity was merged by the tracker; a contact sheet of kept front |
  wrist frames with candidate letters (`plus/rebuild/`), used only when the answer is confident.
- Development harness: `tools/videounmaskswap/fake_plus_vus.py` (also `tools/videoplacebutton/fake_plus_sim.py
  --task VideoUnmaskSwap`, the pool regression entry) runs original episodes through the same interface with
  injected Plus patterns (`video` wander, `exec` wander, `pillar`); its ground truth log is for offline diagnosis.

## Notes
- Requires the demonstration in the reset observation (front RGB-D frames); the tracker runs only on layouts
  whose dump has `demo.npz`.
- Region ids refer to the last reset frame; the tracker matches every track end to these regions.
- No perception runs during control: the targets are fixed at compile time and followed through the ledger.
- Every arm except `policy` needs `compiled.json`; a layout without one is skipped.
