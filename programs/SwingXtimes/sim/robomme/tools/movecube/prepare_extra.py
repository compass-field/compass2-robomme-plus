"""Summarise the robot's proprioception during the MoveCube demonstration as evidence for the compile step.

Called by prepare.sh from the package root with the layout dump directories as arguments. For every layout
dump that holds the demonstration (demo.npz with the eef and gripper rows written by dump_reset.py) it writes
demo_proprio.txt: each closure of the gripper with its settled finger opening, the arm's motion while closed,
and the rule reading of the manner from tools/movecube/manner.py. Only observation rows are read.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # package root
from tools.movecube.manner import describe  # noqa: E402

for arg in sys.argv[1:]:
    d = Path(arg)
    f = d / "demo.npz"
    if not f.exists():
        print(f"{d.name}: no demonstration in the dump")
        continue
    demo = np.load(f)
    if "eef" not in demo or "gripper" not in demo:
        print(f"{d.name}: the dump has no demonstration proprioception (run prepare.sh again)")
        continue
    n = len(demo["eef"])
    eef = demo["eef"].reshape(n, -1)[:, :6].astype(float)            # xyz (m) + rpy per demonstration frame
    finger = demo["gripper"].reshape(len(demo["gripper"]), -1)[:, 0].astype(float)   # one finger's opening (m)
    text = describe(eef, finger)
    (d / "demo_proprio.txt").write_text(text + "\n")
    print(f"{d.name}: {text.splitlines()[-1]}")
