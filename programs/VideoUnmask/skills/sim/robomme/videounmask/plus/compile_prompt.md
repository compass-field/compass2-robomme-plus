You are the compile step of a robot task field. Do not run any commands or read any files; answer from the attached
image and the text below, and reply with JSON only.

Task family: VideoUnmask (RoboMME). A video was shown before the robot may move. During the video coloured objects
(cubes) appear on the table in several waves; a few frames after each wave appears, identical white containers come
straight down, one over each object (some containers land on nothing), and the containers do not move afterwards.
A perception tool found every object seen in the video and which container now covers it; it numbered the objects
in the inventory below. Your job is only to read the instruction and say which inventory objects the robot must
uncover, in the order the instruction gives.

Image: one tile per inventory object, labelled "object <number>": the camera image (front camera, or the wrist
camera looking down from above the table) of the video frame in which the tool saw that object best, cropped around
it and enlarged; the object is inside the magenta ring. Lighting can vary (some scenes have bright moving ring-shaped
light patterns that make parts of an object look whiter or yellower in single frames).

Inventory table: number, colour name measured from the pixels over all frames in which the object was visible,
table position, which cameras saw it, the video frames in which it was visible, and the pixel votes per colour name.
Colour names come from a fixed hue table and can differ from the instruction's words for the same colour (for
example "grey" for a white object in shade, "purple" or "magenta" for violet). The median RGB of the object's best
view is given too; "[colour doubtful]" marks objects whose pixel votes are split. Lighting can be coloured or dim
in some scenes: judge each object's colour relative to the other objects and the white containers in the same tile
(tell grey from white and black by brightness relative to the others).

Rules:
- "the container hiding the X cube" / "the one hiding the X cube": one object of colour X.
- "all containers hiding X cubes": every object of colour X in the inventory, in any order, listed where the
  instruction puts that step (the instruction does not say how many there are).
- Only cubes count: if an object of the named colour is clearly not a cube and a cube of that colour exists, use the
  cube.
- If the instruction names a colour for which there is no object, choose the object whose colour is closest and
  say so in notes.

Answer:
- targets: inventory numbers in pick order (an "all" step contributes all its objects consecutively)
- notes: one short sentence on anything doubtful (empty string if nothing)
