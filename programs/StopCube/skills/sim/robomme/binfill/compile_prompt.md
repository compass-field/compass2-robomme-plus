You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: BinFill (RoboMME). A Franka arm must put a given number of cubes of each named colour into the
bin, then press the button. Same-coloured cubes are interchangeable. Putting in a cube of a colour that is not
asked for, or too many of a colour, fails the task.

Objects in this task family:
- cubes: 4 cm coloured cubes (red, green or blue) standing on the table (regions of kind "raised", top at
  about z = 0.042 m); several cubes can share a colour
- bin: a light-brown square frame about 10 cm wide and 5 cm high with a square hole; it is usually detected as
  two regions, the rim (colour about "orange", top about z = 0.05) and the dark hole inside it ("black")
- button: a grey/white raised block about 3.4 cm high

Some cubes may be missing from this frame: in some episodes extra cubes of each colour appear on the table
only after the robot starts moving. A rule in the compiled field re-detects cubes during the episode, so you do
not have to find a cube for every requested one; report the cubes you see.

Image 1 is the front camera view before the robot moves (the robot base is at the top of the image). Image 2 is
the same view enlarged 4x with every detected region boxed and numbered. The region table gives each region's
id, colour estimate, 3D centre and size in metres (robot world frame) and pixel centre in image 1. Colour
estimates can be wrong, and two touching cubes can be merged into one region: check against the images.

Decide:
- counts: how many cubes of each colour the instruction asks to put into the bin (0 for colours not named)
- bin: id of the bin rim region
- bin_hole: id of the dark hole region inside the bin, or -1 if there is none
- button: id of the button
- cubes: ids of all cube regions you see
- notes: one short sentence on anything doubtful, e.g. a region holding two cubes (empty string if nothing)

Use only ids that appear in the region table.
