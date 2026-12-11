A premise of the robot's MoveCube plan broke while it worked (an object moved, was lost, or a grasp failed).

Images in order:
1. `front.png`: Current front camera frame.
2. `overlay.png`: Current front view with candidate regions numbered (`1, 2, ...`).
3. `demo_sheet.png`: Contact sheet of the frames since the premise broke.

`rebuild.txt` states which premise broke and the current mechanical reading as a hint. Identify in `overlay.png` the current candidate IDs for the cube, the flat circular target disc, and (if needed) the tool/ball/cue to grasp (`0` if already holding or no tool needed). A candidate may be at a NEW location. Set `confident: false` if the frames do not settle it.
