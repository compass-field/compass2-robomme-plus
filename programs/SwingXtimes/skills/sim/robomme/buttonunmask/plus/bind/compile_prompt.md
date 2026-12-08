You are the binding step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task family: ButtonUnmask (RoboMME-Plus). Coloured cubes stood on the table for a while and are now covered by
identical white containers. The robot remembered every cube it saw (the cube table below: id, colour estimate
with its confidence, world position x/y in metres, the frames and cameras that saw it). The robot must lift the
containers hiding the cubes named in the instruction, in order. The mechanical binding by colour found a problem
(see "Its issues" in the binding text): a named cube matches no remembered cube or several, or a group has none.

The images are camera frames from the time the cubes were visible; each remembered cube that the camera saw then
is boxed and labelled with its id. Look at the cube colours in the images (colours can look different under the
lighting: tell blue from purple, red from orange, yellow from orange, white from grey).

Decide, for every target entry in order (the text gives them as a list of {"colour", "all"}):
- groups: one object per target entry, in the same order: {"colour": <the entry's colour>, "ids": [ids]}
  with exactly one id for an entry with "all": false (the cube of that colour; if none has that colour estimate,
  the cube that looks most like it), and every id of that colour for an entry with "all": true
  Use ids of the cube table only; an id may appear in one entry only.
- notes: one short sentence on what you decided and why; empty string if nothing doubtful
