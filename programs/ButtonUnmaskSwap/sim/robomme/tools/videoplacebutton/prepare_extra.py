"""Run the VideoPlaceButton disk and cube tracker on every layout dump that holds a demonstration.

Called by prepare.sh from the package root with the layout dump directories as arguments. The tracker
(tools/videoplacebutton/place_tracks.py) writes vpb_tracks.txt, vpb_tracks.json and the tracker sheet
vpb_track_sheet.jpg into each episode directory.
"""
import os
import subprocess
import sys

dirs = [d for d in sys.argv[1:] if os.path.exists(os.path.join(d, "demo.npz"))]
if dirs:
    out = subprocess.run([sys.executable, "tools/videoplacebutton/place_tracks.py", *dirs], capture_output=True, text=True)
    print((out.stdout + out.stderr)[-600:])
