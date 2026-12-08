You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task: VideoRepick (RoboMME). Before the robot may move, a demonstration video was recorded of the same table.
In it the robot picks up one cube, lifts it, and puts it back down. In easy and medium episodes all three cubes
have the same colour and afterwards pairs of cubes exchange places by sliding across the table (one to three
exchanges, 50 frames each, while the robot holds still). In hard episodes there are fifteen cubes (five red,
five green, five blue) and nothing is exchanged. The robot must now pick up the same physical cube that was
picked up in the video, put it down, repeat this the number of times the instruction says, then press the
button. Picking up any other cube fails the episode.

Images, in order:
1. the front camera view now (after the video; this is what the robot starts from)
2. the same view enlarged 4x with every detected region boxed and numbered (final positions)
3. a contact sheet of evenly sampled video frames, each labelled with its frame index
4. sampled video frames from a tracking tool, labelled "frame <t>" ("LIFT" marks the first frame in which the
   tool saw a cube above the table). Magenta labels are the tool's track ids of the cubes of the picked colour,
   drawn at the tool's belief of each cube's position in that frame; "T<k>" is the track it believes was picked.

The tracking tool's table (below, "vr_tracks.txt") gives the picked colour, the picked track, how far each
track moved, and the reset region each track ended on ("tool's answer"). The tool follows cubes frame by frame
and skips frames in which the arm hides a cube; it can be wrong. Check the pick and every exchange against
images 3 and 4 yourself, and say so if you disagree.

Decide:
- target_cube: region id (image 2) of the cube that was picked up in the video, at its position now
- button: region id of the button (white base with a grey cap, about 3.4 cm high)
- repeat: how many pick-up-and-put-down cycles the instruction asks for ("again" = 1, "twice" = 2, "three times" = 3)
- non_target_cubes: region ids of all other cubes
- tracker_agrees: true if your own reading of the video matches the tool's answer
- notes: one short sentence on anything doubtful (merged or missing regions, missing inputs, a disagreement);
  empty string if nothing

Use only ids that appear in the region table.

If a section `disagreement.txt` follows the tool's table, this is a second call: your first answer was
checked mechanically against the instruction, the region table and the tool's answer, and the section lists
every difference. Look at the frames again and give your final answer; keep your first answer if the frames
support it.
