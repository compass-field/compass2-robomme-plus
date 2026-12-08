You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: PickHighlight (RoboMME). A Franka arm must press the button and pick up every cube that gets
highlighted. The highlights (white disks on the table under some cubes) are NOT visible yet: they appear only
after the robot starts moving and disappear again, so which cubes are targets cannot be decided now. A rule in
the compiled field will watch for them. Your job is only to say which regions are the button and which are
cubes, so that rule knows where to look.

Objects in this task family:
- cubes: 4 cm coloured cubes standing on the table (regions of kind "raised", top at about z = 0.042 m);
  several cubes can share a colour
- button: a grey/white raised block about 3.4 cm high

Image 1 is the front camera view before the robot moves. Image 2 is the same view enlarged 4x with every
detected region boxed and numbered. The region table gives each region's id, colour estimate, 3D centre and size
in metres and pixel centre in image 1. Colour estimates can be wrong, and two touching cubes can be merged into
one region or one cube split in two: check against the images.

Decide:
- button: id of the button
- cubes: ids of all cubes
- notes: one short sentence on anything doubtful, e.g. a cube with no region of its own (empty string if nothing)

Use only ids that appear in the region table.
