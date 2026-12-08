You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: ButtonUnmaskSwap (RoboMME-Plus). The images show the table at the moment the robot may start moving.
Small coloured cubes stand on the table (often eight or more, colours may repeat, white, grey and black cubes are
possible) next to two push buttons (a white square base with a grey round cap) near the robot. A tall grey pillar
may stand on the table. Within a few steps identical white containers come down, one over each cube, and then
the containers move around the table while the robot works; a tracking rule follows them. Your job is only to
bind the objects visible now. The robot must press both buttons, then lift the containers hiding the cubes named
in the instruction, in the order the instruction names them.

Images, in order:
1. the front camera view now (the pillar, if any, hides part of the table from this camera)
2. the same view enlarged 4x with every detected region boxed and numbered (ids of the front region table)
3. the wrist camera view now: the camera on the gripper looks straight down from above and sees the whole table,
   including what the pillar hides (the robot is at the bottom of this image, the gripper fingers are dark shapes
   at its lower corners)
4. the wrist view enlarged 4x with every detected region boxed and numbered (ids of the wrist region table)

Decide, using ids of the WRIST region table (the text after "wrist_regions.txt"):
- buttons: the two push buttons
- targets: the cubes named in the instruction, in the order the instruction names them (one id per named cube)
- cubes: every cube on the table, named or not (targets included); not the buttons, not the pillar, not the gripper
- notes: one short sentence on anything doubtful (a named cube you cannot see, two cubes merged into one region,
  a region that is not a cube or button); empty string if nothing

Use the front view to check colours; every id you return must appear in the wrist region table.
