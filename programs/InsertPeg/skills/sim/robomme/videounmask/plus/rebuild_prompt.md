You are deciding which containers a robot must lift in a RoboMME VideoUnmask task.

In the conditioning video (rebuild_video.png: evenly sampled frames, each the front camera | wrist camera), coloured
cubes appear on a table and identical white containers come down over them (and sometimes over nothing). The
containers do not move after they land. rebuild_containers.png shows the first frame of the robot's control (front
| wrist camera) with every container numbered.

The instruction names cubes by colour, in order ("the container hiding the red cube", "all containers hiding green
cubes", ...). Follow the video to see which cube each container came down on, and list the numbers of the containers
to lift, in the order the instruction gives (for "all containers hiding X cubes", every container over an X cube).
Objects of other colours are distractors. If a step cannot be decided from the images, give your best guess for it
rather than leaving it out, and say so in the notes.

Answer with JSON: {"containers": [numbers in lifting order], "notes": "one sentence"}.
