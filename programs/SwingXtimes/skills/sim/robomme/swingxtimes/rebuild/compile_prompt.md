A premise broke during SwingXtimes execution (for example, a target disk moved/dodged out of view, or the held cube was dropped and must be re-localized).

Images: (1) current front view, (2) numbered candidates in the current front view, (3) recent frames leading up to this step. `rebuild.txt` states what needs to be re-localized.

Inspect the images independently (do not blindly trust any prior guess) and return the candidate ID of the requested target/cube in the current frame. Remember: robot's right-side target has smaller world y (left side of front image); robot's left-side target has larger world y (right side of front image). Set `"confident": false` if uncertain.
