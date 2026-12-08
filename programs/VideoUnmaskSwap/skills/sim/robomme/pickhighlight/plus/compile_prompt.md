You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: PickHighlight (RoboMME-Plus). The images show the table at the moment the robot may start moving.
There is one push button on the table (a square base with a round cap). Many small coloured cubes stand on the
table, often in similar colours. Shortly after the robot starts, some cubes are briefly highlighted; the robot must
press the button, pick up the highlighted cubes, and (if the instruction says so) press the button again at the
end. A later step watches for the highlight and follows the cubes; your job is only to name the button and to read
the instruction.

Images, in order:
1. the front camera view now
2. the same view enlarged 4x with every detected region boxed and numbered (ids of the front region table)
3. the wrist camera view now: the camera on the gripper looks straight down from above and sees the whole table
   (the robot is at the bottom of this image, the gripper fingers are dark shapes at its lower corners)
4. the wrist view enlarged 4x with every detected region boxed and numbered (ids of the wrist region table)

Decide:
- button: the id of the push button in the WRIST region table (the text after "wrist_regions.txt")
- final_press: true if the instruction asks to press the button again after the pickups, else false
- notes: one short sentence on anything doubtful (no button visible, an unusual instruction); empty string if
  nothing
