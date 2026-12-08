#!/usr/bin/env python3
"""Offline robustness of the InsertPeg Plus evidence pipeline on the Plus demos (no simulator, no model call).

For each demo and variant: video evidence (plus_video.evidence), self checks against the reset frame
(plus_run_ip.self_checks) and the scene premise (plus_run_ip.scene_shift). Inputs are only the robot's readings and
the front RGB-D of the demo frames. Reports exceptions, usable evidence, self-check failures (-> model check), and the
difference of the grasp point / push line to the unperturbed run of the same demo.
Usage: stress_demos.py <record_dataset_InsertPeg.h5>
"""
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from ip_video import evidence  # noqa: E402
from plus_run_ip2 import scene_shift, self_checks  # noqa: E402


def load(e):
    n = len([k for k in e if k.startswith("timestep_")])
    vid, p0 = [], None
    for t in range(n):
        g = e[f"timestep_{t}/obs"]
        f = {"eef": g["eef_state"][()].astype(float), "finger": float(g["gripper_state"][()][0]),
             "depth": g["front_depth"][()].squeeze().astype(float), "extrinsic": g["front_camera_extrinsic"][()].astype(float)}
        if bool(e[f"timestep_{t}/info/is_video_demo"][()]):
            vid.append(f)
        else:
            p0 = f
            break
    return vid, p0


def variant(name, vid, p0, rng):
    v = [dict(f) for f in vid]
    p = dict(p0)
    if name == "drop10":
        v = [f for f in v if rng.random() > 0.1]
    elif name == "drop30":
        v = [f for f in v if rng.random() > 0.3]
    elif name == "noproprio":
        for f in v:
            f["eef"], f["finger"] = None, None
    elif name == "halfproprio":
        for f in v[::2]:
            f["eef"], f["finger"] = None, None
    elif name == "noise":
        for f in v:
            f["eef"] = f["eef"] + np.r_[rng.normal(0, 0.001, 3), rng.normal(0, 0.01, 3)]
            f["finger"] = f["finger"] + rng.normal(0, 0.0005)
    elif name == "late":
        v = v[30:]
    elif name == "early_end":
        v = v[:-25]
    elif name == "occlude":       # reset depth missing around the image centre
        d = p["depth"].copy(); d[96:160, 96:160] = 0; p["depth"] = d
    elif name == "crop":          # reset depth cropped to the middle of the image
        d = np.zeros_like(p["depth"]); d[40:216, 40:216] = p["depth"][40:216, 40:216]; p["depth"] = d
    elif name == "depthnoise":
        p["depth"] = p["depth"] + rng.normal(0, 2.0, p["depth"].shape)
    return v, p


VARIANTS = ["none", "drop10", "drop30", "noproprio", "halfproprio", "noise", "late", "early_end", "occlude", "crop",
            "depthnoise"]


def main():
    f = h5py.File(sys.argv[1], "r")
    exc = 0
    rows = []
    for epi in range(len(f.keys())):
        vid, p0 = load(f[f"episode_{epi}"])
        base = evidence(vid)
        for name in VARIANTS:
            rng = np.random.default_rng(epi * 100 + len(name))
            try:
                v, p = variant(name, vid, p0, rng)
                ev = evidence(v)
                bad = self_checks(ev, p) if ev.get("ok") else None
                sh = scene_shift(v, p, ev, lambda m: None) if ev.get("ok") else None
                dg = dl = None
                if ev.get("ok") and base.get("ok"):
                    dg = float(np.linalg.norm(np.subtract(ev["grasp"]["p"], base["grasp"]["p"])))
                    u = np.asarray(base["push"]["u"])
                    dl = float(abs(np.dot(np.subtract(ev["push"]["end"], base["push"]["end"]), [-u[1], u[0]])))
                rows.append((epi, name, ev.get("ok"), ev.get("side"), bad, sh, dg, dl, ev.get("why")))
            except Exception as e:          # noqa: BLE001
                exc += 1
                rows.append((epi, name, "EXCEPTION", repr(e)))
    for r in rows:
        if r[2] == "EXCEPTION":
            print(r)
            continue
        epi, name, ok, side, bad, sh, dg, dl, why = r
        print(f"ep{epi} {name:12s} ok={ok} side={side} self_checks={'pass' if bad == [] else bad} "
              f"shift={None if sh is None else sh[1]} dgrasp={None if dg is None else round(dg * 1000, 1)}mm "
              f"dline={None if dl is None else round(dl * 1000, 1)}mm {'' if ok else why}")
    print(f"EXCEPTIONS {exc} of {len(rows)} runs; usable {sum(1 for r in rows if r[2] is True)}; "
          f"self-check failures (model check) {sum(1 for r in rows if r[2] is True and r[4])}")


if __name__ == "__main__":
    main()
