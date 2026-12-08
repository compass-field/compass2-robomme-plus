You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: ButtonUnmask (RoboMME-Plus). The images show the table at the moment the robot may start moving.
There is one push button on the table (a square base with a round cap, near the robot). A tall grey pillar may
stand on the table. Coloured cubes may be on the table already or may appear only later; identical white
containers then come down over the cubes. The robot must press the button, then lift the containers hiding the
cubes named in the instruction, in the order the instruction names them. A later step remembers where each cube
stood; your job is to name the button now and to read the instruction into an ordered list of target entries.

Images, in order:
1. the front camera view now (the pillar, if any, hides part of the table from this camera)
2. the same view enlarged 4x with every detected region boxed and numbered (ids of the front region table)
3. the wrist camera view now: the camera on the gripper looks straight down from above and sees the whole table
   (the robot is at the bottom of this image, the gripper fingers are dark shapes at its lower corners)
4. the wrist view enlarged 4x with every detected region boxed and numbered (ids of the wrist region table)

Decide:
- button: the id of the push button in the WRIST region table (the text after "wrist_regions.txt")
- targets: one entry per target phrase of the instruction, in instruction order:
  {"colour": "<colour word>", "all": false} for "the container hiding the <colour> cube" (exactly one container),
  {"colour": "<colour word>", "all": true} for "all containers hiding <colour> cubes" (every such container)
  Use the colour word as written in the instruction, lower case.
- notes: one short sentence on anything doubtful (no button visible, an unusual instruction); empty string if
  nothing
