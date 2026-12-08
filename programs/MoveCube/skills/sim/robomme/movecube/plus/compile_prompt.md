# MoveCube (RoboMME-Plus): which method did the video demonstrate?

The robot watched a conditioning video in which it moved a red cube onto a purple target disk with ONE of five
methods, then the scene was rearranged (the execution layout). It must now move the cube to the target "in the same
manner shown in the video", i.e. with the same tool and method. The five methods:

- **hook**: grasp the teal handle of the hook tool (a grey shaft ending in a salmon L-shaped bar), reach past the
  cube, lower the bar behind it and drag the cube toward the target.
- **poke**: grasp the teal handle of the poke stick (a long grey shaft ending in a small salmon ball) and push the
  cube slowly with the ball tip.
- **scoop**: grasp the teal handle of the scoop (a short grey shaft ending in a salmon pan with a grey rim), get the
  cube into the pan (often using the blue ramp) and carry/tip it onto the target.
- **ball**: pick up the yellow ball, put it on the blue ramp and let it go; it rolls down and knocks the cube.
- **cue**: grasp the raised dark grip of the pivoted cue stick (a tan stick with a light-blue tip turning about a
  pivot block on the table), turn it to aim and strike the cube with a fast stroke.

Inputs:
- `plus_sheet.jpg`: video frames (label v<frame>) shortly before the robot's grasp and over the rest of the video.
- `demo_overlay.png`: the first video frame with the objects the scene reader found (demonstration layout).
- `exec_overlay.png` / `front.png`: the execution layout (reset frame) with labels; hand tools are T0, T1, ...
- The evidence text: gripper closures in the video with the nearest object, a mechanical reading of the method,
  measurements, and the objects of both layouts (hand tools with the shape their head reads as).

Decide:
1. `method`: what the video shows, from the frames themselves (which object the gripper takes and what it does
   with it). Use the mechanical reading as evidence, not as the answer; set `evidence_agrees` accordingly.
2. `exec_tool`: for hook / poke / scoop, the label (e.g. "T1") of the same kind of tool in the EXECUTION layout
   (match by head shape: L bar = hook, small ball tip = poke, pan = scoop); "none" for ball and cue, or if the
   demonstrated tool cannot be found in the execution layout.
3. `confident`: false if the frames do not let you tell the method apart.
4. `notes`: one or two sentences: what you saw.
