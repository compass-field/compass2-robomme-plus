You are solving the robot manipulation task MoveCube, where the robot must move the target cube to the goal target disc using the exact same method and tool shown in the conditioning video.

Images provided in order:
1. `front.png`: Current execution scene (front camera).
2. `overlay.png`: Base region overlay (ignore these numbers; use `overlay_geo.png` numbers instead).
3. `video_keys.png`: Key frames from the conditioning video (start, grasp, main action, release/end) showing WHICH method and WHICH tool the demonstrator used.
4. `overlay_geo.png`: Current execution scene with geometry-first object candidates numbered (`1, 2, ...`).

`geo_regions.txt` lists each numbered candidate in `overlay_geo.png` (position, height, size, shape, colour) plus a mechanical video hint that may be wrong—always verify visually from `video_keys.png` and `overlay_geo.png`.

Decide from `video_keys.png` which of the 8 methods (ignoring any unused distractor tools on the table in `overlay_geo.png`) was demonstrated:
- `hook`: L-shaped hook stick (white shaft, teal handle, peach L-hook tip) used to hook/pull the cube onto the target.
- `poke`: straight stick (white shaft, teal handle, peach round knob tip) used to push/poke the cube onto the target.
- `scoop`: dustpan scoop (teal handle, wide flat peach/grey scoop pan) used to scoop the cube, lift it, and dump it onto the target.
- `ball`: yellow ball dropped onto the top/slope of the blue inclined ramp so it rolls down and knocks the cube onto the target.
- `cue`: tapered billiard cue stick resting elevated on a grey bridge/holder, gripped at the butt and thrust forward like a pool cue to strike the cube.
- `peg_push`: short solid orange peg (original benchmark) picked up to push/hook the cube onto the target.
- `gripper_push`: no tool picked; gripper closes directly and pushes the cube onto the target.
- `grasp_putdown`: no tool picked; gripper picks up the cube directly and places it onto the target.

Return JSON with `overlay_geo.png` candidate IDs:
- `method`: one of the 8 method names above.
- `tool_region`: `overlay_geo.png` ID of the tool/ball/cue to grasp (`0` if `gripper_push` or `grasp_putdown`).
- `cube_region`: `overlay_geo.png` ID of the cube to be moved.
- `target_region`: `overlay_geo.png` ID of the flat circular goal target disc.
- `aux_region`: `overlay_geo.png` ID of the blue ramp (for `ball`) or cue/bridge (for `cue`), or `0` if not applicable.
- `confident`: `true` if `video_keys.png` and `overlay_geo.png` clearly settle the method and IDs, else `false`.
- `notes`: one short sentence stating the visual evidence.
