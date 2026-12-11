You are deciding which numbered container(s) on the table correspond to the language instruction for VideoUnmaskSwap.

Images: (1) current front view, (2) current front view with numbered regions, (3) conditioning video contact sheet (showing uncovered coloured cubes early in the video, followed by containers covering them and swapping).

Parse the ordered sequence of target cube colours from the instruction (and whether each step asks for one container or all containers of that colour). For each step, identify the matching numbered region_id(s) in the current frame.
If the images or swaps make the current position uncertain, set "confident": false rather than guessing.
