#!/usr/bin/env python3
"""Check the MoveCube task field offline on layout dumps, without a simulator.

Usage: check_field.py <dump dir>/MoveCube <first>-<last>

For each episode it runs the image predicates (cube on the table, peg segment) on the reset frame, then builds
the task field once per manner from the compiled bindings and prints the first stage with its goal, target
and non-target bumps (positions in metres, base frame).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks.movecube import MoveCubeField, cube_on_table, peg_segment  # noqa: E402

root = Path(sys.argv[1])
a, _, b = sys.argv[2].partition("-")
for ep in range(int(a), int(b or a) + 1):
    d = root / f"ep{ep}"
    regions = json.loads((d / "regions.json").read_text())
    meta = json.loads((d / "meta.json").read_text())
    comp = json.loads((d / "compiled.json").read_text()) if (d / "compiled.json").exists() else None
    o = SimpleNamespace(rgb=np.array(Image.open(d / "front.png")), depth=np.load(d / "depth.npy"),
                        extrinsic=np.array(meta["front_camera_extrinsic_list_last"]).reshape(3, 4),
                        p=np.array(meta["eef_state_list_last"][:3]), step=0)
    print(f"ep{ep} compiled {comp}")
    print("   cube from image", None if (c := cube_on_table(o)) is None else np.round(c, 3).tolist(),
          " peg", None if (s := peg_segment(o)) is None else [np.round(x, 3).tolist() for x in s])
    if comp:
        for manner in ("grasp_putdown", "gripper_push", "peg_push"):
            f = MoveCubeField(dict(comp, manner=manner), regions, "x")
            ev = f.before_query(o)
            st = f.stage()
            print(f"   {manner}: stage {st.name} goal {np.round(st.goal, 3).tolist()} target {np.round(f.target, 3).tolist()} "
                  f"bumps {[bb.name for bb in st.bumps]} {ev}")
