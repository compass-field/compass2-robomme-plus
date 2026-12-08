You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: SwingXtimes (RoboMME-Plus). A Franka arm must pick up one named coloured cube, carry it to the top of
one target, then to the top of the other target, repeat that swing the number of times the instruction says
(starting on the side it names), put the cube down, and finally press the button. The two targets are flat
ring-patterned disks on the table (8 cm across). The scene may be dark or lit by moving coloured light spots,
which change how colours look.

Images, in order:
1. the front camera view now (the camera faces the robot: the robot's right is on the LEFT of this image)
2. the same view enlarged 4x with every detected region boxed and numbered (ids of the front region table)
3. the wrist camera view now: the camera on the gripper looks straight down from above and sees the whole table
   (the robot is at the bottom of this image)
4. the wrist view enlarged 4x with every detected region boxed and numbered (ids of the WRIST region table, the
   text after "wrist_regions.txt")

Objects: cubes are 4 cm coloured cubes (wrist regions of kind "raised" with a top at about z = 0.04 m); the button
is a square white/grey base plate with a round cap (a raised region at about z = 0.03 m, usually white or grey);
the targets are flat (top at about z = 0.009 m). Region colour estimates can be wrong under coloured light: check
the images.

Decide:
- target_cube: the id, in the WRIST region table, of the cube the instruction names
- button: the id, in the WRIST region table, of the button
- repeat: how many swings the instruction asks for (the number before "times")
- start_side: "right" or "left", the side of the target the cube goes to first (the robot's right or left)
- notes: one short sentence on anything doubtful (empty string if nothing)
