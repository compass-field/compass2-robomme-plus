You are the compile step of a robot task field. Do not run any commands or read any files; answer from the attached
image and the text below, and reply with JSON only.

Task family: VideoUnmaskSwap (RoboMME). A video was shown before the robot may move. At its start, coloured
objects (cubes) stand on the table. Then identical white containers come down, one over each object (a container
may also land on nothing), and the containers move around the table carrying the hidden objects with them. A
tracking tool followed every container through the video; it knows which object each container hides, by the
object's number in the inventory below. Your job is only to read the instruction and say which inventory objects
the robot must uncover, in the order the instruction gives.

Image: the front camera (left) and the top-down wrist camera (right) at a video frame before the containers came
down, enlarged; every object found is circled in magenta and labelled with its inventory number in yellow. Some
objects are seen by only one camera (a tall pillar, the hanging gripper or the image border can hide them).

Inventory table: number, colour name measured from the pixels, table position (x towards the camera that took the
left image is larger; y), which cameras saw it, and the pixel count per colour name. Colour names come from a fixed
hue table and can differ from the instruction's words for the same colour (for example "grey" for a white object
in shade, "purple" or "magenta" for violet).

Rules:
- "the container hiding the X cube" / "the one hiding the X cube" / "another container hiding the X cube": one
  object of colour X.
- "all containers hiding X cubes": every object of colour X in the inventory, in any order, listed where the
  instruction puts that step (the instruction does not say how many there are).
- Only cubes count: if an object of the named colour is clearly not a cube (for example a sphere) and a cube of
  that colour exists, use the cube.
- If the instruction names a colour for which there is no object, choose the object whose colour is closest and
  say so in notes.

Answer:
- targets: inventory numbers in pick order (an "all" step contributes all its objects consecutively)
- notes: one short sentence on anything doubtful (empty string if nothing)
