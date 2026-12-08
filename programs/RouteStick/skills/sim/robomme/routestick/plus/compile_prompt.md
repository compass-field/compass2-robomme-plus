You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: RouteStick (RoboMME-Plus). A robot holds a drawing stick. On the table, five flat target disks and four
standing coloured boards alternate on one straight row: T0, board, T1, board, T2, board, T3, board, T4. The
conditioning video shows the stick tip going to a starting target and then moving from target to a NEIGHBOURING
target ("hops"), each time circling around the board between the two targets on one side. The robot must reproduce
the same start and the same sequence of hops, each on the same side.

Direction words (the benchmark's convention): for a hop from A to B, "clockwise" means the tip passes the board on the
LEFT of the travel direction A -> B when seen from above (world frame, z up); "counterclockwise" means it passes on the
right. Work it out from where the tip goes relative to the row in the video frames, not from the image orientation.

Images, in order:
1. the front camera view at the start of the execution (the camera faces the robot)
2. the same view enlarged with detected regions boxed and numbered (ignore it if unhelpful)
3. a contact sheet of the conditioning video (front camera), frames in time order, with the targets labelled
   T0..T4 on every tile

The text after "route_reading.txt" is a mechanical reading of the video from the robot's recorded tip positions (it
found where the tip stopped at targets and on which side it passed each board). It is usually right; it is shown
because it was not sure (for example a hop with a small side margin, or missing stops). Correct it where the video
clearly shows otherwise; keep it where the video agrees or does not show.

Reply: {"start": <target index 0-4>, "hops": [{"from": a, "to": b, "direction": "clockwise"|"counterclockwise"}, ...],
"notes": "<one line>"}. Hops must chain (each "from" is the previous "to") and go between neighbouring targets
(|a - b| = 1); a move across several targets in one direction is several hops.
