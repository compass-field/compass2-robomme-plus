You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task: VideoUnmask (RoboMME). Before the robot may move, a short video of the same table was recorded. In its
first half the white containers are away and three coloured cubes (red, green, blue) stand on the table; then
every container comes straight down on its own old place, so a container that lands where a cube stood hides
that cube. Containers do not move afterwards and look identical; some hide nothing. The robot must lift the
container hiding the cube named first in the instruction; if the instruction names a second cube ("finally
pick up another container hiding the ... cube"), it then puts the first container down and lifts the container
hiding the second cube. Lifting any other container fails the episode.

Images, in order:
1. the front camera view now (after the video; the robot starts from this)
2. the same view enlarged 4x with every detected region boxed and numbered
3. a contact sheet of sampled video frames, each labelled with its frame index
4. left: a video frame with the containers away and the detected cubes ringed and named; right: the current
   view with the container ids and, as coloured rings, the places where the cubes stood

A tool measured where each cube stood during the video (world coordinates from depth) and which container of
the region table now stands nearest to that place (table cube_map.txt below). The tool can be wrong (a cube
missed, a wrong colour name, two containers merged into one region): check it against images 3 and 4.

Decide:
- targets: region ids of the containers to lift, in the order the instruction names the cubes
- non_targets: region ids of every other container (raised white/grey regions about 7.5 cm tall); leave out
  regions that are not containers
- tool_agrees: true if your own reading of the images gives the same target containers as the tool
- notes: one short sentence on anything doubtful (empty string if nothing)

Use only ids that appear in the region table.
