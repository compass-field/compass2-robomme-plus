# PickXtimes (`px`) Fine Skill

## Task Structure
`PickXtimes` specifies a target cube colour, a repeat count $N$ (1..20, parsed from the instruction via `parse_instruction`), a flat purple target disc (stationary or moving along an ellipse), optional non-target distractor cubes/boxes, and a grey stop button. Zero demonstration video frames are provided; execution starts immediately from the front/wrist RGB-D reset frame.

The robot must pick the matching-colour cube, carry and release it onto the target disc $N$ times (`is_obj_pickup`: $z > 0.05\,\mathrm{m}$; `is_obj_dropped_onto`: horizontal distance $\le 0.05\,\mathrm{m}$ at release), and then press the button (`depth > 0.005\,\mathrm{m}`). Touching/lifting a non-target cube, pressing the button prematurely before $N$ placements, or lifting a cube during the button stage triggers immediate episode failure.

## Geometry-First Scene Parsing & Edge Cases
- Primary object extraction uses `plus_geo.detect(fr, white_balance=True)` and classifies objects by height/area (`_is_target_cand`, `_is_button_cand`, `_is_cube_cand`).
- If grazing perspective at far table coordinates merges adjacent cubes into a single blob (`0.024 <= top <= 0.075`, `0.0033 < area <= 0.0075`), `detect_and_classify` runs a secondary pass with `h_min=0.015` to split touching cubes cleanly by neck without model calls.
- When colour/size evidence is still uncertain (e.g., `recolour` grey-out with multiple cubes), `build_plus` invokes `ctx.compile` / `AnswerSheet` via `FallbackLadder` before falling back to heuristic selection.

## Field Architecture (`PickXtimesField`)
Six sequential stages guide the policy and protect against premature/wrong interactions:
1. `pick_k`: guides above `cube_xy` ($z=0.11\,\mathrm{m}$, $r=0.060\,\mathrm{m}$) with `non_target` + `button` bumps, requiring $z > 0.078\,\mathrm{m}$ with $0.009 < f < 0.034$ to count a pick. If the policy grasps and lifts past $z=0.050\,\mathrm{m}$ then dips back down (or stalls closed below $0.078\,\mathrm{m}$), `_make_lift_plan` (`lift_held`, gripper kept closed) immediately clears the chunk and lifts smoothly to $z=0.120\,\mathrm{m}$.
2. `pregrasp_k`: lowers to $z=0.019\,\mathrm{m}$ ($r=0.018\,\mathrm{m}$) with `transit_z=0.14\,\mathrm{m}$, transitioning to `pick` on close (`d <= 0.014, z <= 0.025`) or launching `_make_grasp_lift_plan` (smooth open-close-lift ramp up to $z=0.108\,\mathrm{m}$) after dwell/retry.
3. `place_k` / `place_lower_k`:
   - Stationary target: carries cube with gripper locked until $d \le 0.040\,\mathrm{m}$ and $z \le 0.068\,\mathrm{m}$, with `place_lower` fallback on hover stall.
   - Moving target: `TargetTracker` records full-disc observations into an `orbit` buffer (ignoring occluded/partial splits and resetting post-pick velocity history), latches a stationary wait point on the observed orbit (`pick_wait_point`), and executes a predictive intercept-settle-release-retreat plan (`_make_release_retreat_plan`, settling closed to $z=0.039\,\mathrm{m}$, opening for 6 steps, and climbing to $z=0.138\,\mathrm{m}$) once `predict(n_desc + 2)` passes within $0.040\,\mathrm{m}$.
4. `retreat_k`: opens cleanly and retreats upward past $z \ge 0.112\,\mathrm{m}$ with $f > 0.037$ (matching demo expert release+retreat clearance), re-checking if the cube missed the target disc before incrementing `cycle_idx`.
5. `button`: guards `target_cube` + `non_target` cubes as bumps and guides onto `button_xy`, triggering `_make_button_press_plan` (closed press to $z=0.032\,\mathrm{m}$) immediately on hover stall.

## Dynamic Bump Clearance & Premise Recovery
- `_fresh_bumps(..., clear_xy=...)` clamps `r_z=0.055\,\mathrm{m}$ and shrinks/skips bumps overlapping `clear_xy` ($d < 0.026\,\mathrm{m}$ skipped; $d < r_{\mathrm{xy}} + 0.026$ shrunk) so a distractor near a newly dropped cube never traps `pick`/`pregrasp` in a barrier deadlock.
- `PremiseMonitor([TargetCubePresent, TargetPlaceValid, ButtonValid])` watches for missing/bumped objects across a settle window, resolving via geometry evidence (`verify_moved`) before falling back to `ctx.rebuild`.
