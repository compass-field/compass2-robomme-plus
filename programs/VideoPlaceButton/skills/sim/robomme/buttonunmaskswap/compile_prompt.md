You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: ButtonUnmaskSwap (RoboMME). The images show the table at the moment the robot may start moving.
Coloured cubes stand on the table next to two grey push buttons. A few steps after the robot starts, identical
white containers come down, one over each cube (plus possibly one empty container), and then pairs of
containers trade places while the robot is busy pressing the buttons. A tracking rule follows the containers
during the episode; your job is only to bind the objects visible now. The robot must press both buttons
(either order), then lift the container hiding the cube named first in the instruction, and, if a second cube
is named, put that container down and lift the container hiding the second cube.

Images, in order:
1. the front camera view now
2. the same view enlarged 4x with every detected region boxed and numbered (ids of the region table)

Decide:
- buttons: region ids of the two push buttons
- targets: region ids of the cubes named in the instruction, in the order the instruction names them
- non_target_cubes: region ids of all other cubes
- notes: one short sentence on anything doubtful (for example two objects merged into one region, a named
  cube that is not visible, a region that is not a cube or button); empty string if nothing

Use only ids that appear in the region table.
