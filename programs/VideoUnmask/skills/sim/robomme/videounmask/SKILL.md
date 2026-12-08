---
name: video-unmask
description: Compile a task field for RoboMME VideoUnmask (after a demonstration in which the containers are lifted away and dropped back over the cubes, lift the container hiding the named cube, two in order in hard episodes) from the demonstration and the reset frame, producing one compiled.json per layout that the frozen pi0.5 policy runs under.
---

# VideoUnmask

**Capability focus:** Memory of a demonstration. Which identical container hides which cube is visible only
in the demonstration delivered at reset; compilation binds each named cube to a container region of the reset
frame once, and the field carries that binding through control.
**Task module:** `sim/robomme/tasks/videounmask.py` (`VideoUnmaskField` with option `ladder`, which builds
`VideoUnmaskLadderField`)  ·  **Benchmark source:** `robomme_env/VideoUnmask.py`

## Task Contract
- Instruction: "watch the video carefully, then pick up the container hiding the <c1> cube", with two targets
  followed by ", finally pick up another container hiding the <c2> cube".
- Scene: identical white containers (3 easy, 5 medium; hard asks for 15, as many as placement fits); a red, a
  green and a blue cube stand under the first three, the others hide nothing. Easy and medium: one target;
  hard: two.
- Demonstration, delivered at reset before the first action (64 steps): the containers are away for frames
  0-31 and the cubes are visible; at frame 32 every container comes straight down on its own place. Control
  starts from the last frame of the demonstration.
- Success: the target container's centre rises above z = 0.15 m (no grasp check); with two targets, the first
  is then put down (centre at most 0.07 m high, not grasped, gripper above z = 0.05 m) and the second lifted.
- Failure: lifting any other container. All containers are look-alike objects. Nothing new appears during
  control.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
All stages: target tolerance $\Sigma_k$ = 6 cm; $W_k$ is a vertical cylinder of radius 6 cm around the stage
goal, up to z = 0.45 m; a container bump covers the container footprint (median half extent of the compiled
containers, clipped to 2-3.5 cm) plus a 2 cm margin, up to 7 cm above its top; corrections detour at z = 0.26 m.

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `pick` (target $i$) | **ON** — target potential 5 cm above the top of target container $i$; $\mathcal{N}_z$ = every non-target container, later targets and the places where earlier targets were put down; gripper term: a close command with the tip below 0.11 m and more than 5 cm (xy) from the target becomes open | Around the pre-grasp goal, guard 0.5; the policy grasps and lifts inside | "watch the video carefully, then pick up the container hiding the <colour $i$> cube" | Gripper commanded closed with finger opening 0.006-0.034 m for 5 steps: grasp recorded with who closed. A rise of 0.12 m above the grasp height: `lifts_by` + who → `putdown` (first of two targets); for the last target the evaluator's lift completes the task |
| `putdown` (target $i$) | **ON** — target potential above the place container $i$ came from, at the grasp height + 0.12 m; $\mathcal{N}_z$ as in `pick`; gripper term: an open command more than 6 cm (xy) from the place becomes closed | Around the carry goal; the policy lowers and releases inside | Instruction | Gripper commanded open with finger > 0.036 m: `releases_by` + who, the release position becomes a bump; $i \to i + 1$, → `pick` |

Ledger $m$: target index, grasps (closed by the policy, by the policy at the grasp pose, or by the field),
`lifts_by`, `releases_by`, ladder level, empty closures, grasp height and highest rise.

Recovery stages (field primitives):
- **Pick retry ladder** (gripper holding nothing). An attempt is two departures from $W_k$ without a grasp (a
  chunk rejected as leaving $W_k$, or for a potential increase right after leaving it), an empty closure
  (fingers shut to 6 mm or less, counted as two departures), or 100 steps inside $W_k$ with the gripper open.
  Level 1: the field brings the open gripper above the target and down to the grasp pose (tip z = 0.064 m) and
  hands over; the policy closes. From then on one departure, an empty closure or the hover limit is an
  attempt: under **COMPASS (fixed $W_k$)** it repeats level 1; under **COMPASS (adaptive $W_k$)** it empties
  $W_k$: the field's target and gripper terms close at the grasp pose and lift 14 cm.
- **Lift of a held container:** held for 80 steps without the 0.12 m rise, the field lifts what the policy
  holds to 0.14 m above the grasp height (moving a carried object).
- **Put-down release:** after 64 steps holding inside the put-down $W_k$, the field lowers the container to the
  grasp height + 8 mm, opens for 6 steps and rises 10 cm.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): last reset frame `front.png`, front depth, region table `regions.json` /
   `regions.txt`, `overlay.png` (enlarged 4x, numbered regions), `meta.json`, the demonstration `demo.npz`
   (front RGB-D) and `demo_sheet.png` (sampled frames labelled with their index) in
   `$O/resets/VideoUnmask/ep<i>/`.
2. **Evidence tool** (`tools/videounmask/prepare_extra.py` → `cube_map.py`, demonstration RGB-D and calibration
   only): in every demonstration frame, red, green and blue raised regions with a top at 0.02-0.055 m are
   cubes; the median world xy of each colour is matched to the nearest container region of the reset frame
   (raised, top above 0.06 m), with the next nearest and both distances. Writes `cube_map.txt`,
   `cube_map.json` and `cube_sheet.png` (a demonstration frame with the cubes ringed | the reset frame with
   region ids and rings where the cubes stood).
3. **Model decision** (`compile_prompt.md`, schema `compiled.schema.json`, extra inputs in `compile.json`:
   `demo_sheet.png`, `cube_sheet.png`, `cube_map.txt`) → `compiled.json`:

   | Field | Meaning |
   | --- | --- |
   | `targets` | container regions to lift, in instruction order: targets of `pick` |
   | `non_targets` | every other container region: $\mathcal{N}_z$ |
   | `tool_agrees` | whether the model's own reading of the images gives the same targets as the tool |
   | `notes` | one sentence on anything doubtful; not read by the field |
4. **Cross-check** (`tools/videounmask/crosscheck.py`): ids exist; the number of targets equals the number of
   cubes the instruction names; no region listed twice or as both target and non-target; every container
   region is classified; the targets equal the tool's nearest containers when the tool placed every named
   cube within 3 cm of one. A disputed layout gets one second call that sees the disagreement; its answer is
   used and the first is kept as `compiled_first.json`.
5. **Layout verification at run time** (`run.py`): the regions are detected again in the reset frame; a
   different region count or a centre moved by more than 5 mm stops the episode before control.

## Deliverable Format
Files: `skills/sim/robomme/videounmask/`: `compile_prompt.md`, `compiled.schema.json`, `compile.json`,
`opts.json`; `sim/robomme/tools/videounmask/`: `prepare_extra.py`, `cube_map.py` (evidence tool),
`crosscheck.py`, `actors.py` (run summary: statuses, field primitives, who grasped, lifted and released).
```
cd sim/robomme
source paths.sh                                     # $O runs root, $PY interpreter
bash prepare.sh VideoUnmask 0-49                    # layout dumps + cube positions into $O/resets/VideoUnmask/ep<i>/
bash compile_task.sh VideoUnmask 0-49               # one model decision per layout, cross-check, second call on a dispute
bash arm.sh VideoUnmask 0-49 <arm> <out>            # arm: policy | language | waypoint | strict | contact
python3 tools/videounmask/actors.py $O/<out>
```
`strict` runs **COMPASS (fixed $W_k$)** (the policy makes every contact), `contact` runs **COMPASS (adaptive $W_k$)**.

| Option | Delivered | Meaning |
| --- | --- | --- |
| `ladder` | true | the stage set of this map (`VideoUnmaskLadderField`); false gives the VideoUnmaskSwap stage set |
| `stage_prompts` | true (default) | one single-container prompt per target; false uses the instruction in every stage |
| `hover_max`, `lift` | 100, 0.12 (defaults) | steps inside $W_k$ with the gripper open that count as an attempt; rise that counts as a lift |

## Notes
- Requires the demonstration in the reset observation (front RGB-D frames); the evidence tool runs only on
  layouts whose dump has `demo.npz`.
- `tasks/videounmask.py` also serves VideoUnmaskSwap and the pick stages of ButtonUnmaskSwap; their options
  leave `ladder` off.
- No perception runs during control: the targets are fixed at compile time and followed through the ledger.
- The same `opts.json` serves both COMPASS settings; `arm.sh` sets `COMPASS_FIELD_CONTACT`, which decides
  whether the field closes the gripper itself at the top of the ladder.

## RoboMME-Plus Variant (COMPASS2, `plus/`)

Entry point `sim/robomme/plus_run_vu.py` (same CLI as the other Plus runners: `--seed --revision --out`;
`run_plus_episode(sim, out_dir, reset_kwargs=..., variant="plus"|"c1")`; `c1` runs this Compass1 skill through
the same pipeline), field `sim/robomme/tasks/videounmask_plus.py` (`VideoUnmaskPlusField`, the VideoUnmaskSwap
Plus stage set), shared tracker `tasks/plus_containers.py` (`StaticContainerTracker`), evidence
`tools/videounmask/vu_video.py`, compile `tools/videounmaskswap/vus_compile.py` with `plus/compile_prompt.md`.
Plus differs from the original task (measured on the three released demonstrations, no Plus code read):
- conditioning video of 144 (easy) or 232 (medium, hard) frames, robot still at TCP (0, 0, 0.2); the cubes appear
  in waves (2-3 per wave) and a container drops onto each wave ~30 frames later (drops at frames ~45, 89, 133, 177,
  221); 5 (easy), 14 and 16 (medium, hard) containers, the extra ones over nothing; distractor colours (orange,
  yellow, purple, black, white); containers never move after landing;
- three ordered steps with "all containers hiding X cubes" steps (count not stated): 3 or 5 pickups;
- two grey pillars (x 0.20, y +-0.045, 0.30 m tall) in front of the front camera (medium, hard); bright moving ring
  patterns of light (hard); control starts at TCP (-0.06, 0, 0.52), from where the wrist camera sees every container.

Pipeline (one model call per episode):
1. Evidence (no model call, ~10 s): in every video frame, coloured components in the cube band (top 0.012-0.055 m)
   of front and wrist RGB-D, minus walls of landed containers (within 4 cm of a top seen in the same frame) and the
   pillar footprints, clustered over time; a cube is seen in >= 3 frames; its colour is the capped per-frame pixel
   vote over the frames before a container covered it (ring lights change single frames only). Container tops of
   the first control frame (plus the last video frames) are bound one-to-one to the cubes (within 4.5 cm); the
   others are "empty" (their place was seen bare before the drop) or "unseen". `inventory.png`: one crop per cube
   from the frame where it was seen best.
2. Compile: the model maps the instruction to inventory numbers (`plus/compile_prompt.md`); a mechanical colour-name
   reading cross-checks it, a second call only on disagreement.
3. Control: `StaticContainerTracker` keyed by cube id (moves a track only when the field holds or puts down its
   container, a small local correction, and the relocation of a displaced container to the one unexplained top
   nearby, including a container knocked onto its side: its upward face at z ~0.06 lies below the top band and is
   detected separately, away from upright tops; the ladder grasps it 1.3 cm lower); per target: pick (target potential above the container, bumps on the others, stage prompt "watch the
   video carefully, then pick up the container hiding the <colour> cube"), grasp check against the tracks, lift
   12 cm, field put-down on a free spot, next target.
- Premises every step, no model calls: wrong container grasped (release), a hold below TCP z 0.035 is an uncovered
  cube, not a container (release), gripper closing above TCP z 0.08 blocked,
  wide hold, a displaced target (its spot seen empty) -> look from the start pose, TCP stalled for 40 steps in any
  pick state -> look; after the last lift the field keeps lifting to z 0.30.
- Offline checks without starts: `tools/videounmask/plus_demo_sim.py` (DemoSim, replays a released demonstration
  through the PlusSim interface), `demo_evidence.py`, `demo_compile.py`, `demo_track.py`;
  `tools/videounmaskswap/fake_plus_vus.py --task VideoUnmask` (also `tools/videoplacebutton/fake_plus_sim.py
  --task VideoUnmask`, the pool entry) runs original episodes with injected `pillars`, `rings` and `tip` (the
  first target knocked onto its side at a control step), `extra` (phantom containers and cubes: other counts),
  `goal` (3-step, "all" and reworded instructions) and `split` (the original train / val episodes).
- Degradation (v2, never raise out of an episode; `tools/videounmask/vu_fallback.py`, `tasks/safe_field.py`):
  compile without an answer -> colour-name mapping; a target cube without a bound container -> nearest unbound
  container within 10 cm; a named colour no inventory object has, or an "all" step while some containers came down
  where no camera saw the table -> one model rebuild on a contact sheet (sampled video frames + the first control
  frame with numbered containers, `plus/rebuild_prompt.md`); nothing resolved, a preparation failure or any
  exception in the field or the control loop -> the policy acts on the task instruction until the step limit.
  Every fallback is listed in `record.json` (`fallbacks`). (A ladder re-grasp right after a slip, `slip_ladder`, is off: no step saving.)
- Stress test: `tools/videounmask/stress_demo.py <code> <h5> <out> <demo> [variants]` replays a demonstration with
  perturbations (occlusion, crop, dropped / trimmed / resampled frames, colour jitter, ring lights, moved or wider
  pillars, extra containers, rewritten goals) and a holding dummy policy; `stress_report.py` counts exceptions,
  fallbacks and targets against the oracle grasps.
- v3 (meta-skill mechanisms; merges `plus-shared-v1`):
  - Geometry first: pillar faces are dropped by footprint (any colour), a cluster never covered and still seen at
    the end of the video is a structure, not a cube (any colour); colours are named after a light correction
    measured on the white container tops (`vu_video.light_gain`); the inventory table shows the corrected median
    RGB and flags split colour votes; the compile prompt tells the model to judge colours relative to the containers.
  - Evidence self-checks before anything is built (`vu_fallback.self_checks`, shared `evidence_check`): an object of
    a named colour under no container or seen in too few frames, more objects than containers, implausible sizes.
    A failed check -> the rebuild call (key frames: the last video frame before each wave of containers came down
    with each landing spot numbered, plus sampled frames; containers that landed on unseen table named; the tool's
    own reading as a hint). A cube without a bound container is bound to the nearest free one only when that is
    unambiguous; otherwise the rebuild call decides.
  - Fallbacks keep memory: a target displaced and not re-found after two looks goes to a look-and-answer call
    (shared `answer_sheet`, `plus_run_vu.make_ask`: numbered candidates = its own spot, unexplained tops / tipped
    faces and other tracks near it; key frames before/after its covering, robot-work frames since it was last seen,
    a blend and crops; key frames unmarked). No answer -> the best remembered estimate; never the policy alone.
  - Retries change approach: after 2 failed attempts on one target (empty closure, slip, wrong or too-low hold,
    stall) a look re-perceives it, and the next attempts cycle ladder-to-grasp-pose / field-close / policy; after 4
    a look-and-answer call verifies the target.
  - Step budget: steps per stage in `ledger.stage_steps`; when the remaining steps fall below the measured cost of
    the remaining picks, guard looks are skipped and a stall goes straight to the ladder.
  - Variant `plus_nocall` (ablation): no self-check rebuilds and no lost-target calls. Stress variants added:
    recoloured targets (grey, white, black, pink), tinted / spot / dim / low-contrast light, denser rendered cubes.
