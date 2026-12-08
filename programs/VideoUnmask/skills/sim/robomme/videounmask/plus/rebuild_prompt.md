You are deciding which containers a robot must lift in a RoboMME VideoUnmask task.

In the conditioning video coloured cubes appear on a table in waves and identical white containers come straight
down over them (and sometimes over nothing); containers do not move after they land. rebuild_video.png shows the key
frames of the video (front camera | wrist camera): for each wave, the last frame just before its containers came
down, with a yellow circle and number where each of those containers will land (the front camera does not move, so
the circle marks the spot in the image). The cube under a circle is the cube that container hides.
rebuild_sampled.png shows evenly sampled video frames (front | wrist) for whatever the key frames do not show (a cube
hidden from the front camera by a pillar may be visible in the wrist camera, or in another frame). rebuild_containers.png shows the first frame of the
robot's control (front | wrist camera) with every container numbered (same numbers).

The instruction names cubes by colour, in order ("the container hiding the red cube", "all containers hiding green
cubes", ...). List the numbers of the containers to lift, in the order the instruction gives (for "all containers
hiding X cubes", every container over an X cube). Objects of other colours are distractors. Lighting may be coloured
or dim and colours may look shifted; judge colours relative to the other objects in the same frame. A derived
reading of the perception tool may be given as a hint; it may be wrong. If a step cannot be decided from the images,
give your best guess for it rather than leaving it out, and say so in the notes.

Answer with JSON: {"containers": [numbers in lifting order], "notes": "one sentence"}.
