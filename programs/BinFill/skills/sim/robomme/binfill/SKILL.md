---
name: bin-fill
description: Compile a per-colour quota-tracked task field for RoboMME BinFill (put the requested number of red, green and blue cubes into the bin, then press the button) once per layout, producing compiled.json that the frozen pi0.5 policy runs under.
---

# BinFill

**Capability focus:** Per-colour quota memory over a long horizon, with cubes that appear on the table only
during the episode and a final button press that is allowed only once every quota is met.
**Task module:** `sim/robomme/tasks/binfill.py` (`BinFillField`)  ·  **Benchmark source:** `robomme_env/BinFill.py`

## Task Contract
- Instruction, e.g. "put two red cubes, one blue cube and two green cubes into the bin, then press the button
  to stop": one to five cubes in total over red, green and blue; same-coloured cubes are interchangeable.
- Evaluator, per requested cube: pick (a cube above z = 0.05 m and grasped), then put (a released cube within
  0.05 m xy of the bin centre, gripper above z = 0.05 m); the benchmark removes a counted cube from the scene
  and increments its colour count. Last stage: the button is pressed (joint depth > 0.005).
- Failure: pressing the button before the button stage; in the button stage, any per-colour count that
  differs from the request, or another cube dropped in.
- Bin: square board 0.10 m wide with a 0.08 m hole, 0.05 m high, yaw within ±20°. Button near (-0.2, 0).
- Known at reset: instruction, bin, button, visible cubes. In dynamic episodes only one cube of each colour
  is on the table at reset; the k-th further cube of a colour appears at its spawn place at step 50k.
- Look-alikes: cubes of colours that are not requested (medium and hard layouts: 2-3 colours, 8-12 cubes).
  Step limit 1300; the policy sees the front and wrist images and the 8-D robot state.

## Where Field Guidance Happens (Stage-by-Stage Control Map)

All stages: target tolerance $\Sigma_k$ = 0.06 m per axis; $W_k$ is a vertical cylinder of radius 0.06 m
around the stage goal up to z = 0.30 m; $\ell_k$ is the task instruction. Cube and button bumps are boxes of
half-width 0.04 m and half-height 0.07 m; the bin bump has half-width 0.07 m and half-height 0.08 m.

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` | **ON** — target 5 cm above the chosen cube (nearest cube of a colour with remaining count > 0, penalised when a cube of a complete colour stands within 8 cm); gripper term open; non-target set $\mathcal{N}_z$ = cubes of complete colours, the bin, the button | Cylinder around the goal; the policy grasps and lifts inside it. Retry ladder: after 2 departures without a grasp the field hands over again with the open gripper 2.4 cm below the cube top; after one more, **COMPASS (adaptive $W_k$)** empties $W_k$ and the field closes and lifts 8 cm | Instruction | Fingers 0.010-0.033 m with a closed command for 5 steps and a rise of 3 cm → the carried colour is read; still needed → `place`, complete → `discard` (`discards` + 1). Ledger records who closed the grasp. After 360 steps without a grasp → another cube of a needed colour |
| `wait` | **Primitive** — no cube of a needed colour is detected: the field holds the arm at z ≥ 0.25 m | — | Instruction | A cube of a needed colour is detected → `pick` |
| `place` | **ON** — target at the bin centre, z = bin top + 0.04 + 0.05 m (about 0.14 m); gripper term closed; bumps on the other detected cubes and the button | Cylinder over the bin; the policy lowers and releases | Instruction | Gripper opens within 4.5 cm (xy) of the bin centre → `remaining[colour]` − 1, drop recorded, drop check due 14 steps later; farther away → not counted. Then `press` if every count is complete, else `pick`. Fingers fully closed → back to `pick`. After 64 steps holding within 3 cm of the bin centre the field lowers and releases |
| `discard` | **Primitive** — the field puts a cube of a complete colour back where it was lifted and opens | — | Instruction | Gripper opens → `pick` |
| `press` | **ON** — target 5 cm above the button; bumps on every detected cube and the bin | Cylinder over the button; the policy presses | Instruction | Episode ends on the evaluator's button stage. An unconfirmed drop (see below) restores the count and returns to `pick` |

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): `$O/resets/BinFill/ep<i>/` receives `meta.json` (instruction), the reset
   front image `front.png` with `depth.npy`, the regions detected in the reset RGB-D frame (`regions.json`,
   `regions.txt`: id, kind, colour estimate, 3D centre and half extent in the robot frame, pixel centre) and
   the numbered overlay `overlay.png`.
2. **Evidence:** the region table and the two images; BinFill needs no further evidence tool.
3. **Model decision** (`compile_task.sh`, prompt `compile_prompt.md`, schema `compiled.schema.json`), one
   call per layout, written to `compiled.json`:
   - `counts` — cubes of each colour (red, green, blue) the instruction asks for; initialises the ledger;
   - `bin`, `bin_hole` — rim region and hole region (−1 if none); the bin centre is the mean of their
     centres, the bin top is the rim top (at least 0.05 m);
   - `button` — button region; `cubes` — cube regions visible at reset (recorded; during control the
     cubes are detected in the front frame); `notes` — one sentence on anything doubtful.
4. **Cross-check and second call:** `crosscheck.py` compares `counts` with a regular-expression reading of
   the instruction. A disputed layout gets one second model call that is shown the disagreement; its answer
   is used as given and the first is kept as `compiled_first.json`. At run time the same comparison is
   logged in the ledger as `count_check`.
5. **Layout verification at run time:** `run.py` re-detects the regions in the reset frame and runs the
   episode only if every region centre is within 5 mm of the compiled layout.

## Runtime Perception (No Model Calls)
- **Cube detector** (`detect_cubes`): pixels of the front RGB-D frame whose back-projected height is that of
  a cube top (0.030-0.056 m), saturation > 0.55, value > 0.25, hue red [0°, 14°) ∪ [340°, 360°], green
  [80°, 160°), blue [200°, 265°); components of at least 6 pixels, touching cubes of one colour split by
  k-means until each cluster fits a 6.2 cm footprint. Pixels within 3.5 cm (xy) of the gripper while it is below 0.12 m
  and cubes within 6 cm of the bin centre are ignored. Runs at the start of every pick stage and before each pick query while
  the gripper is 4 cm or more above the cube; the target is re-localised to the same-coloured cube within
  5 cm.
- **Carried colour** (`carried_colour`): saturated pixels within 4 cm of the gripper tip in 3D at the lift,
  voted by hue (at least 8 pixels).
- **Drop check:** 14 steps after a counted release, the cubes of the carried colour within 10 cm of the bin
  (tops up to 0.10 m) are counted again; more than before the release means the cube rests on the rim or
  beside the bin, and the count is restored.

## Deliverable Format
```
skills/sim/robomme/binfill/
  SKILL.md              this control map
  compile_prompt.md     task text of the model decision
  compiled.schema.json  output schema of compiled.json
  opts.json             delivered task options
sim/robomme/tools/binfill/
  crosscheck.py         mechanical cross-check of compiled.json (called by compile_task.sh)
sim/robomme/tasks/binfill.py  BinFillField: stages, ledger, transitions, field primitives

cd sim/robomme
bash prepare.sh BinFill 0-49                        # layout dumps into $O/resets/BinFill/ep<i>/
bash compile_task.sh BinFill 0-49                   # one model decision per layout, cross-check, second call on a dispute
bash arm.sh BinFill 0-49 policy   binfill_policy    # frozen policy with the instruction
bash arm.sh BinFill 0-49 language binfill_language  # COMPASS-language
bash arm.sh BinFill 0-49 waypoint binfill_waypoint  # COMPASS-waypoint
bash arm.sh BinFill 0-49 strict   binfill_strict    # COMPASS (fixed W_k)
bash arm.sh BinFill 0-49 contact  binfill_contact   # COMPASS (adaptive W_k)
```
Run records go to `$O/<out>/ep<i>_<mode>.json` and `$O/<out>/runs.jsonl`.

| Option (`opts.json`) | Delivered | Meaning |
| --- | --- | --- |
| `verify_drop` | `true` | Drop check after each counted release |
| `dwell_release` | `true` | Field releases over the bin after 64 steps of holding there |
| `recovery` | `true` | Pick retry ladder (re-hand-over at the grasp pose, then field grasp in the adaptive setting) |
| `instruction_rule` | `false` (default) | `true` takes the counts from the instruction's regular expression instead of `compiled.json` |

## Notes
- The field reads the front RGB-D frame with its camera extrinsics; cubes are strongly saturated red, green
  or blue.
- The drop check uses the benchmark's removal of a counted cube from the scene.
- When fewer than 8 saturated pixels are near the gripper at the lift, the colour of the pick target is
  used (logged as "assumed").
- An episode without `compiled.json`, or whose reset scene differs from the compiled layout, is not run.

## Plus (RoboMME-Plus, COMPASS2)
- Entry point `sim/robomme/plus_run_bf.py` (variant `plus`; `c1` runs the section above as the baseline). Field
  `tasks/binfill_plus.py`, shared tracker `tasks/plus_conveyor.py`, offline harness `tools/binfill/fake_plus_bf.py`
  (original RoboMME with a conveyor injection; Plus-like layout moves the bin and the button off the band).
- Plus patterns (from the three released demonstrations): easy keeps the static table (cubes appear during the
  episode, dim light, yellow and magenta distractors); medium and hard put the cubes on a slatted board that moves
  every cube at one constant velocity (+y, 2.5 / 3.2 mm per step) without stopping, cubes arrive and leave at the
  board ends, distractor colours mixed in; the bin is raised beside the board, the button off the board.
- Compile without a model call: counts from the instruction (model fallback with `plus/compile_prompt.md` only if the
  wording is unclear); bin rim, button and board from the reset frame.
- Field: one tracker for all cubes (per-class blobs on front and wrist RGB-D; a common board velocity from the median
  track displacement), a ledger (confirmed / pending drops), stages watch -> pick -> place (or discard) -> press.
  On a moving board executed chunks are carried with the board (`transform_chunk`, lead 3 steps), the field aligns the
  TCP over the target before the hand-over, the policy grasps, the gripper term closes only over a needed cube seen
  recently, a held cube stays closed until lifted. The carried colour is read at the lift; the place primitive releases
  at 17 cm over the bin (wrist hole refines the bin within 1.2 cm); the drop counts after a vision check (no new cube
  of that colour near the bin). The press primitive runs only when every count is confirmed.
- Premises every step without model calls: target time left on the board, target seen (occlusion allowance
  bounded), TCP stalled, target out of reach; breaks retarget or look.
- v2 (robustness beyond the three demonstration scenes; `bf-plus-v2`):
  - Colour reading adapts to the scene: a colour cast is corrected from the robot's own white base (front camera),
    the brightness floor follows the light level, the saturation floor follows the cubes' own saturation (washed-out
    colours). Geometry gates every detection (height band, top area); colour only tells cubes apart.
  - Evidence self-checks: bin rim must have a hole (else shape-only search, else a model call), button and bin
    candidates of similar size are a doubt, cube hues far from their class centres are a doubt, a drop-check hit must
    be stable over 8 steps, a release over a doubtful bin first looks for the hole in the wrist image, a press that
    does not end the episode re-perceives the button.
  - Look-and-answer model calls (`tasks/binfill_ask.py`, capped per episode and kind, cached, never when the evidence
    is clear): layout (numbered regions, the answer arbitrates a disagreeing reading), label (current front frame with
    every track numbered, hidden ones dashed, plus the key frame where a doubtful track was last seen), carried colour
    (wrist + front crop at the lift), drop (release frame, current frame, blend), button choice after failed presses.
  - Fallbacks keep memory: a field exception resets the stage to watch with the ledger and tracker kept; after three,
    the policy gets the prompt rewritten from the ledger (only the missing cubes). Retries change approach: a pick cap
    hands a target to the ladder, two failed attempts re-verify the target, three set it aside.
  - Order of work: deadline (the feasible cube leaving soonest) and scarcity (few candidates for the remaining need);
    the pick duration is measured at run time; with fewer than 200 steps left an unneeded cube is dropped in place.
  - Offline checks: `tools/binfill/stress_bf.py` (demo replays under light, colour, occlusion, crop, timing, noise
    perturbations; zero exceptions required), `tools/binfill/fake_plus_bf.py` `perturb` and `opts` in suite specs.

