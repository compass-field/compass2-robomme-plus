---
name: pattern-lock
description: Compile a node-sequence task field for RoboMME PatternLock (retrace with a held stick the node pattern shown in the demonstration) from the reset frame and the demonstration, producing a merged compiled.json per layout and runs with the frozen policy on the stick robot.
---

# PatternLock

**Capability focus:** Memory of a demonstration: the node sequence is shown only before control, and the
nodes are identical, so the ledger carries the sequence and the progress through it.
**Task module:** `sim/robomme/tasks/patternlock.py` (`PatternLockField`, `ROBOT = "stick"`)  ·  **Benchmark source:** `robomme_env/PatternLock.py`

## Task Contract
- Instruction: "watch the video carefully, then use the stick attached to the robot to retrace the same
  pattern". The text does not describe the pattern.
- Scene: an n x n grid of identical flat grey disks (nodes, radius 0.02 m, spacing 0.10 m); n = 3 / 4 / 5 for
  easy / medium / hard. The robot holds a vertical stick and has no gripper (7-D joint actions).
- Pattern: 2-8 nodes, consecutive nodes are neighbours (diagonals included), no node repeats. The
  demonstration moves the stick tip node to node at z 0.07 m; afterwards the tip is put back on the first node.
- Touch: stick tip within 0.01 m (xy) of a node centre and z < 0.10 m (no contact needed). Touching any node
  other than the expected and the previous one fails at once. Success: every node touched in order. Step
  limit 1300.
- A touched node is drawn red for 40 steps (rendered cue). Everything the decision needs is known at reset.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
One stage per remaining node, k = 1 .. len(seq) - 1, with target T = seq[k] and previous node P = seq[k-1].

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `move<k>:<P>-><T>` | **ON** — target 0.03 m short of T on the line P -> T at z 0.07 (demonstration height); a bump on every node except T and P (half 0.025 / 0.025 / 0.065 m at z 0.05: the touch zone plus 1.5 cm); detours at 0.20 m; under fixed $W_k$ every correction point within 0.02 m (xy) of a node other than P is lifted to z 0.11 | r 0.045 m around T, z <= 0.095, guard 0.5: the policy makes the last centimetres and the touch | instruction (the policy's training prompt) | touch of T -> stage k+1; `touches` += node, step, executing source (policy chunk, correction, primitive), measured distance, signal; a touch of another node -> `wrong` |

Recovery after two chunks rejected inside $W_k$ or 64 steps in the stage: **COMPASS (fixed $W_k$)** hands
over again at the stage goal, travelling above z 0.12, and holds 8 steps; **COMPASS (adaptive $W_k$)** runs the stage
with an empty $W_k$: the field's target term moves the tip onto T. The ledger also keeps the tip path length
by executing source, the primitives and the compile checks.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): reset frame, depth, region table and overlay, demonstration RGB-D
   (`demo.npz`), contact sheet.
2. **Evidence tools** (`tools/patternlock/prepare_extra.py` -> `pattern.py`): grid fit (smallest n whose
   0.10 m grid explains every detected disk, offset fitted); start node under the tip at reset
   (proprioception); tracker A = stick tip from depth (lowest raised point over the grid, visit within
   1.5 cm); tracker B = order of red highlight onsets (>= 10 red pixels at disk height). Writes
   `pattern.json`, `pattern.txt`, `grid_overlay.png` (node ids), `demo_sheet.jpg`.
3. **Model decision** (`tools/patternlock/compile_pl.sh` -> `model_compile.py`; `compile_prompt.md`,
   `compiled.schema.json`; inputs: instruction, reset frame, overlay, region table, `grid_overlay.png`,
   `demo_sheet.jpg`, `pattern.txt`): `sequence` (node ids from the reset node on), `tracker_agrees`, `notes`.
4. **Cross-check and second call** (`model_compile.py`): the sequence against trackers A and B, neighbours,
   no repeat, ids in range, start on the reset node. Any difference writes `disagreement.txt` for one second
   call, whose answer is used. `compiled.json` = the model's sequence with `decided_by: "model"`, the tracker
   readings, `start_node`, `n` and the cross-check record (calls kept as `compiled_model1.json`, `...2.json`).
5. **Layout verification**: `run.py` refuses a reset that moved by more than 5 mm; the field refits the grid
   from the region table and refuses a decision not made by the model.

## Runtime Perception (No Model Calls)
- **Touch (geometry):** measured tip within 0.007 m (xy) of the fitted node centre and z < 0.095.
- **Touch (highlight, option `highlight`):** at least 10 red pixels at disk height within 2.6 cm of T in the
  front RGB-D, checked while the tip is within 0.035 m of T. T is never touched earlier in an episode, so red
  on T marks the evaluator's touch.

## Deliverable Format
`skills/sim/robomme/patternlock/`: `SKILL.md`, `compile_prompt.md`, `compiled.schema.json`, `opts.json`;
`sim/robomme/tools/patternlock/`: `prepare_extra.py`, `pattern.py`, `model_compile.py`, `compile_pl.sh`.

```bash
cd sim/robomme
source paths.sh                                  # $O runs root, $PY interpreter
bash prepare.sh PatternLock 0-49                    # layout dumps + tracker output in $O/resets/PatternLock/ep<i>/
bash tools/patternlock/compile_pl.sh 0-49           # model decision, cross-check, second call, merged compiled.json
bash arm.sh PatternLock 0-49 strict  patternlock_strict    # COMPASS (fixed W_k)
bash arm.sh PatternLock 0-49 contact patternlock_contact   # COMPASS (adaptive W_k)
bash arm.sh PatternLock 0-49 policy patternlock_policy     # frozen policy alone (also: language, waypoint)
python3 summary.py $O/patternlock_strict $O/patternlock_contact --resets $O/resets/PatternLock
```

| Option (`opts.json`) | Value | Effect |
| --- | --- | --- |
| `highlight` | true | the red highlight on T is a second touch signal |

Defaults kept: hand-over 0.03 m (`handoff`), workspace radius 0.045 m (`ws_radius`), 2 departures (`ladder`),
64 steps (`stage_timeout`).

## Notes
- `ROBOT = "stick"` makes `run.py` drive the stick robot (`stick_runtime.StickEpisode`: kinematics of the
  stick tip, 7-D joint actions) in every arm.
- The workspace setting follows the arm: `strict` runs COMPASS (fixed $W_k$) with touch-free corrections and
  re-hand-over recovery, `contact` runs COMPASS (adaptive $W_k$), in which the field may move the tip onto T.
- Compile with `compile_pl.sh`: the field accepts only the merged decision (`decided_by: "model"`).
- The `highlight` option uses the red highlight the benchmark renders on a touched node in the front camera.
