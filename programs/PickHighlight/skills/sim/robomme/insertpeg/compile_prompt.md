You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: InsertPeg (RoboMME). The table holds three identical pegs and one box with a square hole running
through it horizontally (the hole axis points roughly along the world y axis, i.e. left-right in the image).
Each peg is 10 cm long and has two differently coloured halves ("ends"); all pegs share the same two colours.
The region table lists every peg end as its own region (about 5 x 2 cm), and the box as the large orange region.
Before the robot may move, a demonstration video was recorded: the robot grasped one end of one peg, lifted it,
turned it and inserted the other end into the box from one side. Afterwards every peg was put back exactly where
it started, so the reset frame shows the same layout as the start of the video. The robot must now grasp the
same end of the same peg and insert the other end into the box from the same side. Grasping the other end,
another peg, or inserting from the other side fails.

Camera and directions: the robot base is at the top of the image. Image right is world +y, which is the robot's
LEFT; image left is world -y, the robot's RIGHT. Image down is world +x (away from the robot).
"side" is the side of the box the gripper is on while inserting: "left" = the gripper at larger world y than the
box (image right of the box), "right" = the gripper at smaller world y (image left of the box).

Images, in order:
1. the front camera view now (the robot starts from this)
2. the same view enlarged 4x with every detected region boxed and numbered
3. a contact sheet of sampled video frames, each labelled with its frame index
4. two enlarged video frames: the moment the gripper closed (grasp) and the moment the held peg was nearest to
   the box at hole height (insertion); a red cross marks the end-effector position the robot itself recorded

A tool matched the robot's own recorded end-effector positions in the video to the region table (text
"demo_evidence.txt" below). It can be wrong: check it against the images and say so if you disagree.

Decide:
- grasp_end: region id of the peg end the robot grasped in the video, or 0 if that end is not in the region
  table (for example merged into the box region or hidden)
- insert_end: region id of the other end of that same peg (the end that goes into the box), or 0 if not in the table
- grasp_xy: world [x, y] of the grasped end's centre: the region centre, or, when grasp_end is 0, the recorded
  grasp point of the tool
- insert_xy: world [x, y] of the other end's centre: the region centre, or, when insert_end is 0, the tool's
  estimate
- box: region id of the box
- other_peg_ends: region ids of the ends of the two other pegs (those that are in the table)
- side: "left" or "right" as defined above
- evidence_agrees: true if your own reading of the video matches the tool's grasp end and side
- notes: one short sentence on anything doubtful (empty string if nothing)

Use only ids that appear in the region table.
