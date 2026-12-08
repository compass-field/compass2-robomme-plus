# RoboMME Task Contracts

A survey of the sixteen RoboMME tasks read from the benchmark source: what the evaluator requires, what is
known at reset, and what appears only during the episode. Line numbers refer to
`robomme_benchmark/src/robomme/robomme_env/` unless another file is named. **V** = confirmed in code,
**I** = inferred. Confirm the lines for a task in the source before relying on them.

## Common Mechanics (V)
- Each task has an ordered list of stages; success = every stage completed in order
  (`utils/subgoal_evaluate_func.py:33-233`). Only the current stage's failure check runs.
- `terminated = success | fail` (`env_record_wrapper/DemonstrationWrapper.py:679-688`); timeout at
  max_steps + 2 non-demonstration steps (`:646`).
- "Video" demonstrations are executed by a motion planner inside the same environment during `reset()`; all their
  frames come back as the observation lists at reset (`:159-183, 815-865`).
- Reveals, swaps and highlights are keyed on `elapsed_steps`, which also counts demonstration steps.
- The pi0.5 baseline gets the current front and wrist image, an 8-D state and the first instruction
  paraphrase; it never sees demonstration frames (`robomme_policy_learning/examples/robomme/eval.py`).
- Distances below assume `cube_half_size` = 0.02 m (I).

## Tasks
1. **BinFill** (`BinFill.py:357-408, 485-503`). "put two red cubes and one blue cube into the bin, then
   press the button to stop"; counts and colours vary. The pick stage accepts any cube. A drop counts when
   the cube is within 5 cm (xy) of the bin and the gripper has opened and moved more than 2 cm away; the cube
   is then teleported away and its colour counter increments (`subgoal_evaluate_func.py:695-719`). After N
   total drops the button stage starts; it fails if any per-colour count is wrong or another cube is dropped
   in (`:403`). Pressing the button earlier fails. In about half the episodes (`self.dynamic`, `:156`) the
   k-th cube of each colour is hidden until step 50k and appears mid-episode. Same-colour cubes are
   interchangeable. Easy: 1 colour, 4-6 cubes, target 1-3; medium: 2 colours, 8-10 cubes, 2-4; hard: 3
   colours, 10-12 cubes, 3-5.
   Details (V): the drop also needs gripper z > 0.05, cube
   z <= 0.2 and both finger joints > 0.02 (`subgoal_evaluate_func.py:313-330, 368-385`). Per-colour counts
   are checked only when the button stage begins, so a wrong colour fails at the last requested drop; a cube
   dropped outside the bin neither counts nor fails. Only one cube of each colour is visible at reset in
   dynamic episodes (`statechange.py:892-985`): cubes must be detected during control. The bin is a 0.10 m
   board with a 0.08 m hole, 0.05 m high, light brown, rotated up to 20 degrees (`BinFill.py:208-224`);
   perception reports it as an orange rim plus a black hole.
2. **PickXtimes** (`PickXtimes.py:305-339`). N cycles of picking the named cube (z > 5 cm and grasped) and
   dropping it within 5 cm of the target disk, then the button. Picking another cube fails; pressing early
   fails; any pickup in the button stage fails; an off-target drop does not count. One cube per colour.
3. **SwingXtimes** (`SwingXtimes.py:345-406, 506-604`). Pick the cube, then N times bring it within 3 cm
   (xy) and below z = 0.12 m of the right target, then the left; then put it down and press the button. A
   landing counter with hysteresis fails the episode above 2N (`:570`). The target disk turns red for 20
   steps after each landing.
   Details (V): "right" is the robot's right, the smaller
   world y, which is the image's left (`SwingXtimes.py:296-307`). A cube that leaves a target by 0.04 m or
   rises above z 0.30 and returns counts as a new landing. The failure checks run in every stage. The
   N > 1 instruction never mentions putting the cube down, but the evaluator requires it. The disk is
   refreshed red every step while the cube is on it. Easy: 1 cube, N 1-3; medium: 3 cubes, N 1-2; hard: N = 3.
4. **StopCube** (`StopCube.py:226-312, 320-370, 397-423`). A cube slides along a 0.6 m line through the
   target, each pass `move_interval` in {60, 80, 120} steps. "for the k-th time", k in [2, 5]. The button
   must be pressed while the cube is within about 6 cm of the target, in step window [mi(k-1), mi k].
   `move_interval` is not in the instruction. Acceptance window about +-4 steps at 60, +-8 at 120 (I).
5. **VideoUnmask** (`VideoUnmask.py:203-253, 352-371`). Demonstration: 64 steps, containers removed for
   steps 0-31 then dropped back. Lift the container hiding colour 1 (a height check of about 0.11 m on the
   container, no grasp check); with two picks, put it down (container height back to 0.07 m or lower) and
   lift the one hiding colour 2. Lifting any other container fails. Three to six containers.
6. **VideoUnmaskSwap** (`VideoUnmaskSwap.py:302-349, 501-634`). As 5 plus 1-3 container swaps of 50 steps
   each from step 64, during the demonstration.
7. **ButtonUnmask** (`ButtonUnmask.py:262-305, 404-423`). No demonstration; containers are removed during
   episode steps 0-31. The reset frame already shows the cubes (I). Press the button, then the lift rules of 5.
8. **ButtonUnmaskSwap** (`ButtonUnmaskSwap.py:430-494, 661-733`). Press both buttons (either order), then
   lift. Reveal during steps 0-31; then 1-3 swaps at steps 64 + 50i **during control**.
9. **PickHighlight** (`PickHighlight.py:271-327, 354-478`). White disk under each target cube during
   steps 10-100, not at reset. 3/4/6 cubes, colours may repeat, 1/2/3 targets. Success when every target
   has been picked once (`:420`). The button stage's failure check is evaluated once at build time, so the
   button is not enforced. Picking a non-target after the button stage fails.
10. **VideoRepick** (`VideoRepick.py:333-436, 610-669`). Demonstration: pick one cube and drop it; easy and
    medium have three same-colour cubes followed by swaps; hard has 15 cubes and no swaps. Then N = 1-3
    pick/put cycles of the same cube and the button. Picking another cube fails; pressing the button between
    50 and 500 steps after the pick stage started fails.
11. **VideoPlaceButton** (`VideoPlaceButton.py:349-624, 713-742`). Demonstration: cube onto target_0,
    button, cube onto target_1; in hard two targets then swap. Instruction says "before" or "after" the
    press. Pick the named cube and drop it within 5 cm of the right target; another target fails. Targets
    are identical purple disks.
12. **VideoPlaceOrder** (`VideoPlaceOrder.py:390-509`). Cube placed on 2-4 of 4 targets in sequence;
    instruction gives the ordinal k. Otherwise as 11.
13. **MoveCube** (`MoveCube.py:396-589, 633-657`). Demonstration shows one of three manners (peg hook,
    closed-gripper push, grasp and place); the scene is then rearranged. Each manner has its own failure
    rules (lifting the wrong thing, reaching the goal the wrong way).
14. **InsertPeg** (`InsertPeg.py:340-485`). Three identical pegs; demonstration grasps one end and inserts
    the other from one side. Wrong end, wrong side or another peg fails.
15. **PatternLock** (`PatternLock.py:277-520`). Grid of identical disks; the tool tip must come within 1 cm
    of each demonstrated node in order; touching any other node fails. Stick tool, no gripper.
16. **RouteStick** (`RouteStick.py:340-560`). Targets and stick obstacles in a row; reach each next target
    within 3 cm passing the stick on the demonstrated side.

## Reference Numbers from the RoboMME Paper (Success %, 50 Episodes per Task)
| Task | $\pi_{0.5}$ | Best non-oracle method |
|---|---|---|
| BinFill | 30.0 | 77.6 |
| PickXtimes | 42.9 | 95.3 |
| SwingXtimes | 35.6 | 94.7 |
| StopCube | 6.7 | 42.0 |
| VideoUnmask | 20.4 | 88.7 |
| ButtonUnmask | 22.2 | 72.0 |
| VideoUnmaskSwap | 18.7 | 38.0 |
| ButtonUnmaskSwap | 6.7 | 26.7 |
| PickHighlight | 11.3 | 70.7 |
| VideoRepick | 0.4 | 30.4 |
| VideoPlaceButton | 31.1 | 60.0 |
| VideoPlaceOrder | 25.8 | 36.0 |
| MoveCube | 26.0 | 87.6 |
| InsertPeg | 1.6 | 7.6 |
| PatternLock | 2.9 | 53.6 |
| RouteStick | 4.7 | 66.7 |
