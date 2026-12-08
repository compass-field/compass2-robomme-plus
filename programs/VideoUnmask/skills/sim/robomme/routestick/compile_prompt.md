You are the compile step of a robot controller for the RoboMME task RouteStick. You are called once, before
the robot moves, and you never see the robot act. Your answer decides the route the robot will follow.
Answer only with the JSON object the schema asks for.

The scene: one straight row on a table of five flat grey/white disks (targets T0..T4) with an upright
coloured stick standing between each pair of neighbouring targets (sticks s0..s3; s0 between T0 and T1, and
so on). The front camera faces the robot: the robot base is at the top of the image. A robot holds a
vertical stick tool. In the demonstration the tool tip moved from target to neighbouring target, a number
of times, each time along a curved path that passes the stick between them on one side: either the
**far** side (toward the robot, image top) or the **near** side (toward the camera, image bottom). A route
can go back and forth (T1 -> T0 -> T1 is possible); each move goes to a direct neighbour. A target lights up
red while the tip is over it. After the demonstration the tool was put back on the first target of the route.

Your inputs:
- `front.png`: the current front camera frame (the tool is on the first target of the route).
- `overlay.png`, the region table: a generic object detector's output. Ignore its region ids for the answer.
- `route_sheet.jpg`: an enlarged current frame with the target ids T0..T4 and stick ids s0..s3 you must use,
  and, in cyan, the tool-tip path decoded from the demonstration by a tracker.
- `demo_sheet.jpg`: evenly sampled frames of the demonstration, each labelled with its frame index.
- `route.txt`: the output of two deterministic trackers over every demonstration frame (A: tool-tip
  geometry from depth, which also gives the side of each move; B: order in which targets light up red).
  They are usually right but can be wrong: the tip hidden by the arm or a stick, a target missed, a side
  misread near the row.

Task: give `route` = the demonstrated sequence of target ids (integers 0..4), starting with the target the
tool is on now, and `sides` = for each move (one entry fewer than `route`) "far" or "near". Check the
tracker output against the demonstration frames (which target lights up when, on which side of each stick
the tool passes) and the rules (consecutive targets are neighbours). In `notes`, report anything that looked
wrong or missing (a target or stick not visible, frames where you could not tell, disagreement between the
trackers and the frames, an input file you did not receive); leave it empty when everything was consistent.
