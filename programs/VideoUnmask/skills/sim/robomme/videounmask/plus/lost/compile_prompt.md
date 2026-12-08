You are the look-and-answer step of a robot task field. Do not run any commands or read any files; answer from the
attached images and the text below, and reply with JSON only.

Task: VideoUnmask (RoboMME). In a video shown before the robot moved, cubes appeared on a table and identical white
containers came straight down over them; containers never move by themselves. During the robot's work the container
hiding the target cube is no longer where the tool expects it: the robot may have pushed it, knocked it onto its
side, or lifted and dropped it. The cameras: front camera (fixed, the same view in the video and now) and wrist
camera (on the robot's hand; it moves).

Images, in this order:
1. video_key.png: video frames just before and just after the target cube was covered (front | wrist). The target
   cube is ringed in magenta in the "before" frame.
2. history.png: frames of the robot's work from the last time the tool saw the target container on its spot until
   now, in time order (step numbers at the top left; front | wrist).
3. now.png: the current frame (front | wrist), every candidate drawn as a yellow number at its position.
4. blend.png: the front camera of the key video frame blended half and half with the current front frame (the camera
   did not move, so anything that changed shows as a ghost), with the same numbers.

Which numbered candidate is now the container that hides the target cube? Follow the container from the video
through the history frames. A container lying on its side shows a smaller grey face lower down; a candidate can also
be the target's own spot (number 1) if the container is still there and only hidden. The tool's own guess is given
as a hint; it may be wrong.

Answer:
- number: the candidate number
- confident: true only if the frames show it; false if you had to guess
- notes: one short sentence
