---
name: route-stick
description: Compile a route-and-side task field for RoboMME RouteStick (move a held stick from target to neighbouring target around the sticks, along the route and on the sides shown in the demonstration) from the reset frame and the demonstration, producing a merged compiled.json per layout and runs with the frozen policy on the stick robot.
---

# RouteStick

**Capability focus:** Memory of a demonstration: the route and the side on which each move passes a stick are
shown only before control; the ledger carries the route and the progress through it.
**Task module:** `sim/robomme/tasks/routestick.py` (`RouteStickField`, `ROBOT = "stick"`)  ·  **Benchmark source:** `robomme_env/RouteStick.py`

## Task Contract
- Instruction: "watch the video carefully, then use the stick attached to the robot to navigate around the
  sticks on the table, following the same path". The text does not describe the route.
- Scene: 9 slots in one straight row (spacing 0.07 m, rotated by up to 30 deg). Even slots: flat grey disks,
  the targets T0..T4 (radius 0.02 m). Odd slots: upright box sticks (0.10 m tall, 0.03 x 0.06 m footprint) of
  random colour. Slot index grows toward world +y (image right). The robot holds a stick and has no gripper.
- Route: 2-7 moves between neighbouring targets (a move back is allowed); each move passes the stick between
  the two targets on one side. The demonstration moves the tip at z 0.07 m along a quadratic Bezier whose
  control point is 0.20 m off the chord; its last frame is the start pose on the first target.
- Reach of B in a move A -> B: tip within 0.03 m (xy) of B and z < 0.15 m. At the reach, the mean of
  l x (tip_xy - A) (l = B - A) over the tip trace since the previous reach must have the demonstrated sign,
  otherwise the episode fails. The tip within 0.01 m and z < 0.10 m of any other target also fails. Success:
  every move in order. Step limit 1300.
- A target is drawn red while the tip is within 0.03 m and z < 0.10 m (rendered cue). Everything the decision
  needs is known at reset.

## Where Field Guidance Happens (Stage-by-Stage Control Map)
One stage per move k, A = route[k-1], B = route[k], v = unit normal of A -> B on the compiled side.

| Stage | Field Active & Terms in $V_z$ | Policy Workspace $W_k$ | Stage Prompt $\ell_k$ | Transition Predicate $E_k$ & Ledger Update |
| --- | --- | --- | --- | --- |
| `move<k>:T<a>->T<b> <side>` | **ON** — target 0.045 m short of B on the end tangent of the demonstrated arc (Bezier, control point 0.20 m along v), z 0.07; bumps on the stick between A and B (half 0.05 / 0.05 / 0.07 m at z 0.05), on the middle of the other side's arc (0.09 m off the chord, half 0.05 / 0.05 / 0.07) and on every other target (half 0.025 / 0.025 / 0.065); corrections follow the demonstrated arc toward the hand-over, at most 0.06 m each, from the wrong side back to A's end first | r 0.05 m around B, z <= 0.13, guard 0.5: the policy makes the reach | instruction (the policy's training prompt) | reach of B: measured tip within 0.027 m of the fitted centre of B and z < 0.15 -> next move; `reaches` += target, step, executing source, rejections; tip within 0.012 m of another target -> `wrong` |

Recovery after two chunks rejected inside $W_k$ or 150 steps in the move: **COMPASS (fixed $W_k$)** hands
over again at the stage goal along the remaining arc and holds 8 steps; **COMPASS (adaptive $W_k$)** runs the move with
an empty $W_k$: the field's target term moves the tip along the arc onto B. The ledger also keeps the tip path
length by executing source, the primitives and the compile checks.

## Compilation Pipeline (Once per Layout, Before Control)
1. **Layout dump** (`prepare.sh`): reset frame, depth, region table and overlay, demonstration RGB-D
   (`demo.npz`), contact sheet.
2. **Evidence tools** (`tools/routestick/prepare_extra.py` -> `route.py`): row fit (sticks on odd slots, disks
   on even slots, spacing 0.07 m); start target under the tip at reset (proprioception); tracker A = stick tip
   from depth (largest foreground component against the per-pixel farthest depth of the demonstration, its
   lowest points), visits within 2 cm, side of each move from the sign of the mean cross product; tracker B =
   order of red highlight onsets. Writes `route.json`, `route.txt`, `route_sheet.jpg` (target and stick ids,
   decoded tip path), `demo_sheet.jpg`.
3. **Model decision** (`tools/routestick/compile_rs.sh` -> `compile_codex.py`; `compile_prompt.md`,
   `compiled.schema.json`; inputs: instruction, reset frame, overlay, region table, `route_sheet.jpg`,
   `demo_sheet.jpg`, `route.txt`): `route` (target ids from the start target on), `sides` (one per move:
   `far` = toward the robot, image top; `near` = toward the camera), `notes`.
4. **Merge and cross-check** (`merge_rs.py`): adds the fitted row `slots`, `tracker_tip`, `tracker_sides`,
   `tracker_red`, `start` and `checks` (number of sides, neighbours, start target, route and sides against
   tracker A, route against tracker B, A against B). A non-empty check writes `crosscheck.txt` for one second
   call, whose answer is used (the first one if that call fails), and the episode is merged again. The model's
   route and sides are executed as given.
5. **Layout verification**: `run.py` refuses a reset that moved by more than 5 mm.

## Runtime Perception (No Model Calls)
With the delivered options the reach predicate uses proprioception only (measured tip against the fitted
target centres). Option `highlight` adds the red highlight of B (at least 10 red pixels at disk height in the
front RGB-D while the tip is within 0.04 m of B) as a second reach signal.

## Deliverable Format
`skills/sim/robomme/routestick/`: `SKILL.md`, `compile_prompt.md`, `compiled.schema.json`, `opts.json`;
`sim/robomme/tools/routestick/`: `prepare_extra.py`, `route.py`, `merge_rs.py`, `compile_rs.sh`, `analyse.py`,
`table.py`.

```bash
cd sim/robomme
source paths.sh                                  # $O runs root, $PY interpreter
bash prepare.sh RouteStick 0-49                     # layout dumps + tracker output in $O/resets/RouteStick/ep<i>/
bash tools/routestick/compile_rs.sh 0-49            # model decision, merge, cross-check, second call on a dispute
bash arm.sh RouteStick 0-49 strict routestick_strict     # COMPASS (fixed W_k)
bash arm.sh RouteStick 0-49 contact routestick_contact   # COMPASS (adaptive W_k)
bash arm.sh RouteStick 0-49 policy routestick_policy     # frozen policy alone (also: language, waypoint)
python3 tools/routestick/table.py $O/routestick_strict $O/routestick_contact --resets $O/resets/RouteStick
$PY tools/routestick/analyse.py $O/routestick_policy $O/resets/RouteStick   # reaches and sides per episode
```

| Option (`opts.json`) | Value | Effect |
| --- | --- | --- |
| `field_contact` | true | allows the empty-$W_k$ recovery; `arm.sh strict` turns it off (`COMPASS_FIELD_CONTACT=0`) |

Defaults kept: hand-over 0.045 m (`handoff`), 2 departures (`ladder`), 150 steps (`stage_timeout`), 0.06 m of
arc per correction (`corr_budget`), `highlight` off.

## Notes
- `ROBOT = "stick"` makes `run.py` drive the stick robot (`stick_runtime.StickEpisode`: kinematics of the
  stick tip, 7-D joint actions) in every arm.
- Compile with `compile_rs.sh`: the field needs the merged `slots`; an unmerged answer stops the episode with
  an error record.
- `far` / `near` become the evaluator's sign through the fitted row direction (slot index toward world +y).
- Uses the front RGB-D and its calibration and the measured tip position; no simulator state.
