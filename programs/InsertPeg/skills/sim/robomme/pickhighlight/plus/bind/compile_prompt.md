You are the binding step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: PickHighlight (RoboMME-Plus). For a short time some cubes stand on white disks drawn on the table
(the highlight); the robot must later pick up exactly those cubes. The images were taken while the highlight was
shown; every tracked cube has its id drawn in yellow next to it. A mechanical rule counted, per cube, the frames in
which the table all around the cube was white; its result was not clear (see the issues below).

Decide:
- highlighted: the ids of every cube that stands on (in the middle of) a white disk. A cube that only touches
  the edge of another cube's disk is not highlighted.
- notes: one short sentence on anything doubtful; empty string if nothing
