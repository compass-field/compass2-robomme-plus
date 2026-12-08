You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: ButtonUnmask (RoboMME). The image shows the table at the very start of the episode. The white
containers have been lifted away for a moment, so the coloured cubes they normally hide are visible. A few
steps later every container comes back down at its own place: a container lands exactly where each visible
cube stands (hiding it), and in some episodes more, empty containers land elsewhere. After that the cubes are no
longer visible and the containers look identical. The robot must first press the button, then lift the
container hiding the cube named in the instruction (and, if the instruction names a second cube, put the first
container down and lift the container hiding the second cube). Lifting any other container fails the episode.

Objects visible in the images:
- button: a grey/white raised square base with a round cap, about 3.4 cm high (region of kind "raised", top at
  about z = 0.034 m)
- cubes: small coloured cubes (red, green, blue; about 3.3 cm, top at about z = 0.035 m)

Image 1 is the front camera view at the start of the episode (the robot base is at the top of the image).
Image 2 is the same view enlarged 4x with every detected region boxed and numbered. The region table gives each
region's id, colour estimate, 3D centre and size in metres (robot world frame) and pixel centre in image 1.
Colour estimates can be wrong: check them against the images.

Decide:
- button: id of the button
- targets: ids of the cube regions named in the instruction, in the order the instruction names them (the
  container to lift first stands on the first one)
- non_target_cubes: ids of all other cube regions
- notes: one short sentence on anything doubtful (empty string if nothing)

Use only ids that appear in the region table.
