"""Run the InsertPeg demonstration-evidence tool on every layout dump that holds a demonstration.

Called by prepare.sh from the package root with the layout dump directories as arguments. For each dump with a
demo.npz it runs tools/insertpeg/demo_evidence.py, which reads the grasp point and the insertion side from the
robot's own readings during the demonstration and writes demo_evidence.txt, demo_evidence.json and
demo_keyframes.png into the episode directory.
"""
import os
import subprocess
import sys

dirs = [d for d in sys.argv[1:] if os.path.exists(os.path.join(d, "demo.npz"))]
if dirs:
    out = subprocess.run([sys.executable, "tools/insertpeg/demo_evidence.py", *dirs], capture_output=True, text=True)
    print((out.stdout + out.stderr)[-1500:])
