"""Run the container tracker (video_tracks.py) on every VideoUnmaskSwap layout dump that holds a demonstration.

Called by prepare.sh from the package root with the layout dump directories as arguments. The tracker writes
tracks.json, tracks.txt and the tracker sheet track_sheet.png into each episode directory; the cross-check reads
tracks.txt.
"""
import os
import subprocess
import sys

dirs = [d for d in sys.argv[1:] if os.path.exists(os.path.join(d, "demo.npz"))]
if dirs:
    out = subprocess.run([sys.executable, "video_tracks.py", *dirs], capture_output=True, text=True)
    print((out.stdout + out.stderr)[-600:])
