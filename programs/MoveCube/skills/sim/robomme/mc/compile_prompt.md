You are verifying the manipulation method and execution-scene tool binding for RoboMME-Plus MoveCube.

Inspect the supplied images carefully and independently from raw visual evidence BEFORE consulting any derived summary:
1. `mc_evidence_sheet.png`: chronological key frames from the conditioning demonstration video showing how the expert moved the cube to the target (front and wrist views around grasp, contact, main action, and outcome).
2. `mc_reset_annotated.png`: the CURRENT execution scene (front view on the left, top-down wrist view on the right) with numbered candidate markers on every detected tool handle / ball / cue grip (`#1`, `#2`, ...), plus markers for the detected cube (`C`) and target (`T`).

Identify which of the 8 manipulation methods was demonstrated in the conditioning video:
- `hook`: robot grasps a long tool with a wide U/C-shaped open hook head and PULLS the cube onto the target.
- `poke`: robot grasps a long straight rod with a small round ball-tip and PUSHES the cube onto the target.
- `scoop`: robot grasps a short dustpan/scoop tool, pushes the cube against the inclined ramp so the cube slides into the pan, lifts the cube off the table, carries it over the target, and tilts/dumps it out.
- `ball`: robot grasps a sphere/ball, lifts it onto the inclined ramp, opens the gripper to release it so it rolls down the ramp and knocks the cube onto the target.
- `cue`: robot grasps the elevated vertical handle on a pivoting billiard-cue fixture (~11-14 cm above the table), rotates it to aim at the cube, and strikes the cube forward at high speed.
- `peg_push`: (original setup, single short orange peg, no ramp/ball/cue) robot picks up the peg and pushes the cube to the target.
- `gripper_push`: (original setup) robot closes an empty gripper and pushes the cube directly without picking up any tool or the cube.
- `grasp_putdown`: (original setup) robot directly picks up the cube with its gripper and places it onto the target.

Then, on `mc_reset_annotated.png` (the CURRENT execution scene — layout and distractors may differ from the video!), identify:
- `tool_candidate_id`: the integer candidate number (`1, 2, ...`) in the CURRENT execution scene corresponding to the demonstrated tool/ball/cue-grip (or `null` for `gripper_push` / `grasp_putdown`). Pay special attention to distinguishing `hook` (wide open U-shaped head) vs `poke` (narrow round ball tip) vs `scoop` (short flat solid pan) vs `ball` (sphere) vs `cue` (elevated vertical fixture handle).
- `cube_ok`: `true` if marker `C` is on the movable cube, `false` otherwise.
- `target_ok`: `true` if marker `T` is on the flat bullseye target disc, `false` otherwise.
- `confidence`: `"high"`, `"medium"`, or `"low"`.
- `reason`: concise factual justification referencing visual features of both the video and execution scene.

Do NOT blindly agree with any heuristic hint in `mc_summary.txt`; verify independently from the images.
