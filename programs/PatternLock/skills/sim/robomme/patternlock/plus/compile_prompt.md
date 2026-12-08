# PatternLock (RoboMME-Plus): read the drawn pattern from the conditioning video

The robot in the video draws a pattern with a stick over a square grid of round disks. It moves the stick tip to a
first node, then from node to node in straight strokes, stopping briefly at each node of the pattern. A node it stops
on turns red for a while. A stroke may pass straight over other nodes without stopping; those nodes are not part of
the pattern and do not turn red. The robot must later draw the same pattern on a grid that may be moved, scaled or
rotated, so the pattern is given in grid cells.

Grid cells are (row, col), 1-based. Rows count from the top of the front image (the far side of the table from the
camera) down; columns count from the left of the image to the right. `grid_overlay.png` labels every node "row,col".

Inputs:
- `video_sheet.jpg`: frames of the video, cropped around the grid, each labelled with its frame index; frames where a
  tracker saw a stop ("A stop") or a node turning red ("B lit") are labelled with the cell it read.
- `grid_overlay.png`: the grid of the video with the cell labels.
- `pattern.txt`: the grid size and the readings of the two trackers: A (where the stick tip stops, from the robot
  state) and B (the order in which nodes turn red, from the camera). The trackers can be wrong: a missed or extra
  stop, a node occluded by the arm when it turned red, a red node read late.

Task: give the full pattern in drawing order, from the first node to the last, as a list of [row, col] pairs. A node
belongs to the pattern when the stick tip comes to rest on it, and it then turns red; each visit counts once and
consecutive entries differ. A red light that reappears on a node the tip is not on (the arm moved away from in front
of it) is not a new visit; a node whose light was hidden by the arm still counts if the tip rested on it. Check each
disputed node in the frames. If the trackers agree with the frames, return their reading.

Return JSON: {"sequence": [[row, col], ...], "notes": "<one or two sentences: what you checked>"}.
