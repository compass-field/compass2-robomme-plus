A scene premise broke during execution of a tabletop StopCube task (for example, an object moved, was occluded, or multiple moving objects appeared).

Images: recent front camera frames and the latest frame with every detected region numbered.

Using the instruction and the latest numbered regions, identify the current `button_region`, `target_region` (flat circular target), and `cube_region` (the cube to stop). A rebuild may select a NEW region id if an object moved or was previously misidentified. Set "confident": false if the frames do not settle it.
