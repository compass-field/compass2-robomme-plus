You are the compile step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task: VideoPlaceOrder (RoboMME). Before the robot may move, a demonstration video was recorded of the same
table. In it the robot picks up the cube named in the instruction and puts it down on several of the target
disks (flat rings, all of one colour, often purple, about 9 mm high, all identical), one after another, picking
it up again each time; it may also move other cubes, onto disks or elsewhere; somewhere in between it presses
the button (a white base with a grey cap); at the end it puts the named cube down on the bare table (not on a
disk). While this happens the disks change places: two disks exchange places (they swing past each other about
the midpoint between them), sometimes two pairs at once, possibly many times in one video, also while the cube
rests on a disk and after the last placement. The lighting can be coloured (a spotlight), which changes how
colours look. The robot must now place the named cube on the disk that received it at the position given by
the ordinal in the instruction ("first", "second", "third", ... target it was placed on), wherever that disk
is now. The disks look identical, so that disk must be followed through every exchange after the placement to
its final position.

Count placements of the named cube on disks in time order: a placement is the cube put down on a disk and
released there. Placements of other cubes and the final put-down on the bare table do not count.

Images, in order:
1. the front camera view now (after the video; this is what the robot starts from)
2. the same view enlarged 4x with every detected region boxed and numbered (final positions)
3. a contact sheet of evenly sampled video frames, each labelled with its frame index
4. key video frames chosen by a tracking tool: the first frame, one frame per rest of the named cube (yellow
   "rest k" label at the cube), the button presses (red "PRESS"), and the last frame. Magenta labels "D<k>"
   are the tool's disk identities, drawn where the tool believes each disk stands in that frame.

The tracking tool's table (below, "vpo_tracks.txt") lists: the rests of the named cube in order with the disk
it rested on (track k = the disk that stood on place Pk at the start), the robot's releases of a held cube
(from its own finger opening; a release counts for the named cube unless that cube is seen resting elsewhere),
the placements (rests on a disk, plus releases on a disk where the arm hid the cube), the places Pk the disks
occupy between moves, every motion window with the pairs of places whose disks it read as exchanged, the final
position and region of every disk, and its reading of the instruction. The tool can be wrong (a missed or extra
exchange, a missed rest): check the placements, the one the instruction means and the exchanges after it
against images 3 and 4 yourself, and say so if you disagree. Your answer is the one the robot will execute;
the tool does not override it. If the tool has no answer, decide from the frames yourself.

Decide:
- cube: region id (image 2) of the cube named in the instruction
- other_cubes: region ids of all other cubes
- placement_order: region ids of the disks in the order the named cube was placed on them in the video, using
  each disk's final position (image 2)
- ordinal: the number the instruction gives (first = 1, second = 2, ...)
- target: the region id of the disk to place the cube on now (placement_order[ordinal - 1])
- other_targets: region ids of all other disks
- tracker_agrees: true if your own reading of the video matches the tool's choice of target
- notes: one short sentence on anything doubtful (merged or missing regions, missing inputs, a disagreement);
  empty string if nothing

Use only ids that appear in the region table. Disks appear in the table as raised regions about 9 mm high in
the ring colour; cubes are about 4 cm high.

If a section `disagreement.txt` follows the tool's table, this is a second call: your first answer was
checked mechanically against the instruction, the region table and the tool's choice, and the section lists
every difference. Look at the frames again and give your final answer; keep your first answer if the frames
support it.
