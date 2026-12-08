"""Run the PatternLock node-grid fit and demonstration trackers on every layout dump with a demonstration.

Called by prepare.sh from the package root with the layout dump directories as arguments. Runs
tools/patternlock/pattern.py on every episode that has a demonstration; it writes pattern.json, pattern.txt,
grid_overlay.png and demo_sheet.jpg into the layout dump.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # package root
dirs = [d for d in sys.argv[1:] if os.path.exists(os.path.join(d, "demo.npz"))]
if dirs:
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "patternlock" / "pattern.py"), *dirs],
                         capture_output=True, text=True, cwd=str(ROOT))
    print((out.stdout + out.stderr)[-600:])
