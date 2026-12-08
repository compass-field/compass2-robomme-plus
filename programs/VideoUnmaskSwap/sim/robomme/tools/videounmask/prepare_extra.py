"""Run the VideoUnmask cube-position tool on every layout dump that holds a demonstration.

Called by prepare.sh from the package root with the layout dump directories as arguments. The tool
(tools/videounmask/cube_map.py) writes cube_map.txt, cube_map.json and the tracker sheet cube_sheet.png into
each episode directory.
"""
import os
import subprocess
import sys

dirs = [d for d in sys.argv[1:] if os.path.exists(os.path.join(d, "demo.npz"))]
if dirs:
    out = subprocess.run([sys.executable, "tools/videounmask/cube_map.py", *dirs], capture_output=True, text=True)
    print((out.stdout + out.stderr)[-1500:])
