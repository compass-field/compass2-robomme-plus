A premise of the robot's current ButtonUnmask decision broke while it worked: the scene changed (a container moved, disappeared, or a new reveal wave appeared).
Images: (1) the current front view, (2) the same view with detected regions numbered, (3) a contact sheet of frames from the change window.
Use rebuild.txt as a hint, but trust the frames. Identify the region id of the target container now (which may be a NEW region).
If the frames do not settle it, return "confident": false.
