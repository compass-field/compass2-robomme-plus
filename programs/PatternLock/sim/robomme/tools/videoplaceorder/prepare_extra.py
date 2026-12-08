"""Run the VideoPlaceOrder placement-order tracker on every layout dump that holds a demonstration.

Called by prepare.sh from the package root with the layout dump directories as arguments. The tracker
(tools/videoplaceorder/demo_order.py) writes order.txt, order.json and the tracker sheet order_sheet.png into
each episode directory.
"""
import os
import subprocess
import sys

dirs = [d for d in sys.argv[1:] if os.path.exists(os.path.join(d, "demo.npz"))]
if dirs:
    out = subprocess.run([sys.executable, "tools/videoplaceorder/demo_order.py", *dirs], capture_output=True, text=True)
    print((out.stdout + out.stderr)[-1500:])
