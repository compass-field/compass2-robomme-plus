You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: PickXtimes (RoboMME). A Franka arm must pick up one named coloured cube, place it on the flat
target marker, repeat that pick-and-place the number of times the instruction says, and then press the button.

Objects in this task family:
- cubes: 4 cm coloured cubes standing on the table (regions of kind "raised", top at about z = 0.042 m)
- button: a grey/white raised block about 3.4 cm high
- target marker: a flat purple-and-white disk on the table (about z = 0.009 m)

Image 1 is the front camera view before the robot moves. Image 2 is the same view enlarged 4x with every
detected region boxed and numbered. The region table gives each region's id, colour estimate, 3D centre and size
in metres (robot world frame) and pixel centre in image 1. Colour estimates can be wrong: check them against
the images.

Decide:
- target_cube: id of the cube the instruction names
- place_target: id of the target marker
- button: id of the button
- repeat: how many pick-and-place repetitions the instruction asks for in total (an instruction without a
  count means 1)
- non_target_cubes: ids of all other cubes
- notes: one short sentence on anything doubtful (empty string if nothing)

Use only ids that appear in the region table.
