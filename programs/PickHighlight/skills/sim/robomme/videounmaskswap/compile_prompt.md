You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: VideoUnmask / VideoUnmaskSwap (RoboMME). Before the robot may move, a demonstration video was
recorded of the same table: first the white containers are absent and coloured cubes are visible; then the
containers come down, each hiding one cube or nothing; then (in the Swap variant) pairs of containers trade
places one or more times, carrying their hidden cubes with them. The containers look identical. The robot must
then lift the container that hides the cube named in the instruction (and, if the instruction names a second
cube, put the first container down and lift the container hiding the second cube). Lifting any other container
fails the episode.

Images, in order:
1. the front camera view now (after the video; this is what the robot starts from)
2. the same view enlarged 4x with every detected region boxed and numbered (final positions)
3. a contact sheet of sampled video frames, each labelled with its frame index
4. the same frames with the track number of each container drawn in magenta above it

A tracking tool followed the containers through every video frame. Its table says, per track, which cube
colour the container came down on, where it started, where it ended, and which numbered region of image 2 it
ends at. The tool can be wrong (for example identities exchanged when two containers pass each other): check
its result against images 3 and 4 by following the containers yourself, and say so if you disagree.

Decide:
- targets: region ids (image 2) of the containers to lift, in the order the instruction gives
- non_targets: region ids of all other containers
- tracker_agrees: true if your own reading of the video matches the tool's table for the target containers
- notes: one short sentence on anything doubtful (empty string if nothing)

Use only ids that appear in the region table.
