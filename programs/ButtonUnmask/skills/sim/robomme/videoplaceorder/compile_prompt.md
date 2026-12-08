You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: VideoPlaceOrder (RoboMME). Before the robot may move, a demonstration video was recorded of the
same table. In it the robot picks up one coloured cube and puts it down on several of the four identical purple
target disks, one after another (2 to 4 of them, each at most once); somewhere in between it presses the white
button; at the end it puts the cube down on the bare table (not on a disk) and returns home. In some episodes two
purple disks then trade places (they slide past each other), so a disk's final position can differ from where
the cube was put on it. The robot must now pick up the named cube and place it on the disk that received the cube
at the position given by the ordinal in the instruction ("first", "second", "third", "fourth" target it was
placed on), wherever that disk is now. Putting the cube down on any other disk fails the episode, and so does
picking up any other cube.

Images, in order:
1. the front camera view now (after the video; this is what the robot starts from)
2. the same view enlarged 4x with every detected region boxed and numbered (final positions)
3. a contact sheet of video frames sampled evenly, each labelled with its frame index
4. a sheet made by a tracking tool: the table area enlarged one moment after every release of the held cube
   in the video (yellow circle = where the gripper opened, labelled with the release number and frame index),
   then, if the tool detected a swap, three frames of the swap (labelled "swap" in magenta), and as the last
   panel the final frame with the region ids of the disks (cyan) and the tool's placement order #k at each
   disk's final position (yellow)

The tool reads the robot's own finger opening and gripper position during the video to find every release of
a held cube and matches each release to the nearest purple disk position (disks move only in a swap, and a swap
exchanges two positions). It finds a swap in the frames after the last release in which the arm holds still:
the two disk positions that are seen empty in some of these frames and occupied in others exchanged their
disks. Each placement is then reported at the region id of that disk's final position (order.txt below). The
tool can be wrong (a missed or extra release, a disk
identity exchanged during a swap): check it against images 3 and 4 yourself and say so if you disagree.

Decide:
- cube: region id (image 2) of the cube named in the instruction
- other_cubes: region ids of all other cubes
- placement_order: region ids of the disks in the order the cube was placed on them in the video, using their
  final positions (image 2); do not include the final put-down on the bare table
- ordinal: the number the instruction gives (first = 1, second = 2, ...)
- target: the region id of the disk to place the cube on now (placement_order[ordinal - 1])
- other_targets: region ids of all other purple disks
- tracker_agrees: true if your own reading of the video matches the tool's placement order
- notes: one short sentence on anything doubtful (empty string if nothing)

Use only ids that appear in the region table.
