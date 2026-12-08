---
name: video-repick
description: Compile a repeat-counting field for RoboMME VideoRepick (pick up and put down the cube that was picked in the demonstration video N times, then press the button) from the demonstration and the reset layout, and run it on the frozen pi0.5 policy.
---

# VideoRepick

**Capability focus:** Memory of a demonstration (which of several identical cubes was picked, followed through
the exchanges that come after the pick) and counting of pick / put-down cycles in the stage ledger.
**Task module:** `sim/robomme/tasks/videorepick.py` (`VideoRepickField`)  ·  **Benchmark source:** `robomme_env/VideoRepick.py`

## Task Contract
- Instruction: N > 1: "watch the video carefully, then repeatedly pick up and put down the same block that was
  previously picked up for <two|three> times, finally put it down and press the button to stop"; N = 1: "... pick
  up the same block that was previously picked up again, finally put it down and press the button to stop".
- Scene: a button near (-0.2, 0). Easy / medium: three cubes of one colour; hard: 15 cubes, five per colour.
- Demonstration (before control): the robot picks the target cube and puts it down where it was; then, in easy
  and medium episodes, pairs of cubes exchange places by sliding (1-3 exchanges, the first involves the target).
- Success, in order for each cycle: the target is picked (centre above 0.05 m, grasped), then put down (not
  grasped, TCP above 0.05 m); after the last cycle the button is pressed. Step limit 1300.
- Failure: picking up any other cube; pressing the button during the cycles (checked 50-500 steps after the first
  pick and put-down stages begin); any pickup, the target included, in the final press stage.
- Known at reset: the instruction, the reset frame and every demonstration frame. Nothing new appears later.
- Look-alikes: every cube of the target's colour.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` | **ON**: target 5 cm above the target cube; non-target bumps on every other cube (cube or region extent + 2 cm, half-height 7 cm) and on the button; gripper term open | 6 cm cylinder around the target, z <= 0.30 m, guard 0.5 | "pick up the <colour> cube and place it on the target[, repeating this action <N> times], then press the button to stop" | fingers hold a cube (opening 0.010-0.033) for 5 steps and the gripper rose 4.5 cm -> `place`; ledger: grasp and who closed |
| `place` | **ON**: target 5 cm above the cube top at the xy of the grasp; low bumps on the other cubes (active below about 0.075 m) and a bump on the button; gripper term closed, then open after a release | 6 cm cylinder, z <= 0.30 m, guard 0.5 | VideoRepick wording, "for three times" form (N > 1) or "again" form (N = 1) | gripper opened, then TCP above 0.07 m with open fingers -> count + 1 -> `pick` (count < N) or `press`; ledger: put-down and who opened; closed on nothing -> `pick` |
| `press` | **ON**: target 5 cm above the button; bumps on every cube, the released target included (centred at its release height) | 6 cm cylinder, z <= 0.30 m, guard 0.5 | VideoRepick "again" form | episode ends at the evaluator's press |

Ledger $m$: count of completed cycles, repeat N, grasps (closed by the policy, by the policy at the grasp pose,
or by the field) and put-downs (opened by the policy or the field). The ledger counts a grasp only after a
4.5 cm rise and a put-down only above 0.07 m, both beyond the evaluator's thresholds, so it never runs ahead of
the evaluator.

Recovery stages:
- **Pick retry ladder:** after two departures from $W_k$ without a grasp, the field brings the open gripper to the
  grasp pose and hands over again (the policy closes). With adaptive $W_k$ the next level is an empty $W_k$ in which
  the field closes the gripper and lifts 8 cm.
- **Release retreat:** after the gripper opens in `place`, the gripper term keeps it open and the field lifts it
  to at least 0.09 m if the policy stays below 0.07 m, so the released cube is not grasped again.
- **Put-down timeout:** after 64 steps holding the cube inside the place workspace, the field lowers it to 1.2 cm
  above the grasp height and opens over the put-down goal.
- **Press timeout** (adaptive $W_k$ only): after 120 steps inside the press workspace, the field pushes the button.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump:** `prepare.sh` writes the reset frame, `overlay.png`, the region table and the demonstration
   (`demo.npz` with RGB-D frames, `demo_sheet.png`) to `$O/resets/VideoRepick/ep<i>/`.
2. **Evidence tool** (`tools/videorepick/prepare_extra.py` -> `repick_tracks.py`, demonstration RGB-D only):
   segments saturated red / green / blue pixels into standing (top 0.03-0.06 m) and lifted (top above 0.065 m)
   cubes; the picked colour is the lifted one; the cubes of that colour are tracked frame by frame (global
   assignment, gate 2.5 cm); the picked track is the one nearest the first lift; its end is matched to a reset
   region. Writes `vr_tracks.txt` / `vr_tracks.json` and `vr_track_sheet.jpg`.
3. **Model decision** (`compile_prompt.md`, schema `compiled.schema.json`; extra inputs in `compile.json`:
   `demo_sheet.png`, `vr_track_sheet.jpg`, `vr_tracks.txt`) -> `compiled.json`: `target_cube` (region of the
   picked cube now), `button`, `repeat` (N), `non_target_cubes`, `tracker_agrees` (the model's reading of the
   frames matches the tool's), `notes` (merged or missing regions, a disagreement).
4. **Cross-check** (`crosscheck.py`): repeat count from the instruction, button and cubes from the region table,
   target from the tracker (when it has an answer). A difference goes to `disagreement.txt` and one second
   model call, whose answer is used.
5. **Layout verification at run time:** the runner re-detects the regions at reset and refuses the episode if any
   centre moved by more than 5 mm.

## Runtime Perception (No Model Calls)
- **Target re-localisation** (front RGB-D frame, before each `pick` query while the gripper is at least 3 cm
  above the cube top): the raised region of the target's colour nearest the believed position, within 3 cm
  (same-colour neighbours stand at least 6 cm away). After a put-down the belief is the release position.

## Deliverable Format
Files: `skills/sim/robomme/videorepick/`: `compile_prompt.md`, `compiled.schema.json`, `compile.json`,
`opts.json`; `sim/robomme/tools/videorepick/`: `prepare_extra.py`, `crosscheck.py`, `repick_tracks.py`
(evidence tool), `vr_summary.py` (run summary).
```
cd sim/robomme
source paths.sh                                       # $O runs root, $PY interpreter
bash prepare.sh VideoRepick 0-49                      # layout dumps + demonstration tracker into $O/resets/VideoRepick/ep<i>/
bash compile_task.sh VideoRepick 0-49                 # one model decision per layout, cross-check, second call on a dispute
bash arm.sh VideoRepick 0-49 <arm> <out>              # arm: policy | language | waypoint | strict | contact
python3 tools/videorepick/vr_summary.py $O/<out> --resets $O/resets/VideoRepick
```
`strict` runs **COMPASS (fixed $W_k$)** (the policy makes every contact), `contact` runs **COMPASS (adaptive $W_k$)**.

| Option | Delivered | Meaning |
| --- | --- | --- |
| `pick_prompt` | `"pickx"` | `pick` prompt in the PickXtimes training wording with the compiled colour and N (`"task"`: VideoRepick wording) |
| `release_retreat` | true | release retreat recovery in `place` |
| `extent_bumps` | true | a region wider than one cube (half extent above 3 cm, several touching cubes) gets a bump sized from its extent |
| `stage_prompts` | true (default) | stage prompts as in the table (false: the instruction in every stage) |
| `guard`, `relocalise_cube`, `place_low_bumps` | 0.5, true, true (defaults) | workspace guard, target re-localisation, low bumps in `place` |

## Notes
- The tracker needs the demonstration frames that `prepare.sh` stores in `demo.npz`.
- The `pick` goal is the centre of the target's region in the reset frame: the target must be detected as a region
  of its own.
- The same `opts.json` serves both COMPASS settings; `arm.sh` sets `COMPASS_FIELD_CONTACT`, which decides whether
  the field's contact recoveries (closing on the cube, pushing the button) run.

## RoboMME-Plus (COMPASS2, `vr-plus-final`)
Plus VideoRepick: a ~940-frame video in which the robot picks one of 6-10 identical small objects (one colour: green
"C" arcs, violet stars, green shapes), puts it back, waits at TCP (0, 0, 0.2) while every object wanders for ~600
frames (medium / hard: on into the first ~60 control steps); hard adds a 0.30 m pillar, medium moving pink light.
The task asks for "pick up and place down the same object twice, finally press the button".

Entry point: `sim/robomme/plus_run_vr.py` (`run_plus_episode`, same CLI as the other Plus runners). Files:
`sim/robomme/tasks/plus_objects.py` (detector + tracker of identical objects), `sim/robomme/tools/videorepick/plus_vr_video.py`
(button / pillar, video tracking, the picked object), `sim/robomme/tasks/videorepick_plus.py` (field),
`skills/sim/robomme/videorepick/plus/` (opts, model prompts used only on a parse failure).

- Evidence, no model call: grey structures give the button cap and a pillar (exclusion discs); saturated blobs in the
  table band, split by the measured one-object area and gated by the objects' hue (per colour in a mixed scene), are
  tracked by a likelihood assignment (an object nobody touched stays put; touched or released objects may be pushed
  or slide; long-unseen objects spread only while the scene wanders). The picked object is the track nearest the TCP
  when the fingers stop closed below 7 cm. N is parsed from the instruction ("twice").
- Field: `watch` (hold the start pose until the objects are still), `pick` (policy, PickXtimes wording with the
  measured colour; goal over the tracked target, bumps on the other objects / button / pillar; the gripper closes only
  over the target), `putdown` (field: lower at the grasp spot, open, rise), `press` (field, closed gripper, cap centre
  then +-8 mm), `look` (back to the watch pose when the target is unseen or the TCP stalls). The pick stage keeps the
  orientation the policy gives the gripper; a field grasp (ladder after failed closures or a repeated stall) turns
  the fingers onto the object's edges seen by the wrist camera.
- Premises every step without model calls: target seen, identity not merged (a merge keeps the tracker's most likely
  track: a model rebuild on a contact sheet disagreed 12 times on original-RoboMME injections and was wrong every
  time, so it is off; opts `"rebuild": true` turns it on).
- Original-RoboMME checks (`tools/videorepick/fake_plus_vr.py`, pool `--task VideoRepick`): plain eps 0-49 50/50
  (Compass1 skill through the same pipeline 47/50); with Plus-pattern injection (600-frame wander at 3.6 mm/step,
  60 wander steps into execution, release slide, pillar or pink patches) 43-45/50. Plus training seeds: 3/3.
