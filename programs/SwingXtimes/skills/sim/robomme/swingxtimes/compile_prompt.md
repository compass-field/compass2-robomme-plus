You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: SwingXtimes (RoboMME). A Franka arm must pick up one named coloured cube, carry it to the top of
the right-side target, then to the top of the left-side target, repeat that right-to-left swing the number of
times the instruction says, put the cube down, and finally press the button.

Objects in this task family:
- cubes: 4 cm coloured cubes standing on the table (regions of kind "raised", top at about z = 0.042 m);
  one cube per colour, one to three cubes
- button: a grey/white raised block about 3.4 cm high
- targets: two identical flat grey/white disks on the table, 8 cm across (top at about z = 0.009 m; the
  region table may list them as "raised" because they are 1 cm thick)

Sides: "right" and "left" are the ROBOT's right and left. The robot stands behind the table and faces +x, so
its right side is the side with the smaller world y. The front camera faces the robot, so the robot's
right-side target appears on the LEFT of the image. Use the world y in the region table, not the image side.

Image 1 is the front camera view before the robot moves. Image 2 is the same view enlarged 4x with every
detected region boxed and numbered. The region table gives each region's id, kind, colour estimate, 3D centre
and size in metres (robot world frame) and pixel centre in image 1. Colour estimates can be wrong, and two
touching objects can be merged into one region: check against the images.

Decide:
- target_cube: id of the cube the instruction names (-1 if that cube has no region of its own; say so in notes)
- right_target: id of the target disk on the robot's right (smaller world y)
- left_target: id of the target disk on the robot's left (larger world y)
- button: id of the button
- repeat: how many right-to-left swings the instruction asks for in total (an instruction without a count
  means 1)
- non_target_cubes: ids of all other cubes
- notes: one short sentence on anything doubtful (empty string if nothing)

Use only ids that appear in the region table.
