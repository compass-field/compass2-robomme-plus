#!/usr/bin/env python3
"""Offline stress test of the BinFill Plus evidence pipeline on perturbed Plus demonstrations (no simulator start, no
GPU, no model call).

Variants: those of tools/videorepick/stress_demo.PerturbSim (none, occlude, crop, shift, hue, hue120, pale, dark,
bright, light, lightstrong, noise, nowrist) and
  warm, cool    coloured light (RGB gain 1.25/1.0/0.75, 0.8/0.95/1.25)
  dim           brightness x0.45 (darker than the easy level's light_dim)
  neutral       every distractor cube (yellow, cyan, orange, magenta pixels) repainted white, grey or black
  late          the first 120 execution frames repeated at the start (arrivals later than in the demonstration)
  whitetarget   every red cube repainted white and the goal asking for white cubes instead of red ones (requested
                cubes the colour detector cannot see: the shared geometry-first detector must find them)

Part 1 (perception, oracle replay): scene parse on the first frame, conveyor tracker on every frame; at every oracle
grasp the track nearest the TCP must carry the colour the oracle's subgoal names (label); at every oracle lift the
carried-colour reading must name it; the uncertainty triggers that would call the model are counted (target hue near a
class boundary, carried colour unclear, scene doubts).
Part 2 (runner): run_plus_episode on the same perturbed replay with a stub policy and a dry asker (the questions are
recorded, not sent): no exception may escape, the field may not fail.

Usage: stress_bf.py <h5> <episode> <variant> <out dir> [seed]   -> one RESULT json line
"""
from __future__ import annotations

import json
import os
import re
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, HERE, HERE.parent / "videounmask", HERE.parent / "videorepick"):
    sys.path.insert(0, str(p))

from stress_demo import PerturbSim, StubClient  # noqa: E402


class BFPerturb(PerturbSim):
    def __init__(self, h5, ep, variant, seed=0):
        base = variant if variant not in ("warm", "cool", "dim", "neutral", "late", "whitetarget") else "none"
        super().__init__(h5, ep, base, seed)
        self.v2 = variant
        if variant == "whitetarget":
            self.goal = self.goal.replace("red", "white")
        if variant == "late":
            self.T = [self.T[self.nv]] * 120 + self.T[self.nv:]
            self.T = self.T[:len(self.T)]
            self.nv = 0

    def _img(self, rgb, t, cam):
        rgb = super()._img(rgb, t, cam)
        if self.v2 == "warm":
            return np.clip(rgb * np.array([1.25, 1.0, 0.75]), 0, 255).astype(np.uint8)
        if self.v2 == "cool":
            return np.clip(rgb * np.array([0.8, 0.95, 1.25]), 0, 255).astype(np.uint8)
        if self.v2 == "dim":
            return np.clip(rgb * 0.45, 0, 255).astype(np.uint8)
        if self.v2 == "whitetarget":
            from PIL import Image
            hsv = np.asarray(Image.fromarray(rgb).convert("HSV")).astype(float)
            h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
            m = (s > 0.45) & (v > 0.12) & ((h < 15) | (h > 340))
            out = rgb.copy()
            out[m] = np.clip(255 * (0.55 + 0.45 * v[m]), 0, 255)[:, None].astype(np.uint8)
            return out
        if self.v2 == "neutral":
            from PIL import Image
            hsv = np.asarray(Image.fromarray(rgb).convert("HSV")).astype(float)
            h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
            out = rgb.copy()
            sat = (s > 0.45) & (v > 0.15)
            for (a, b), grey in (((40, 75), 235), ((155, 205), 120), ((270, 335), 25), ((25, 40), 120)):
                m = sat & (h >= a) & (h < b)
                out[m] = np.clip(grey * (0.6 + 0.4 * v[m]), 0, 255)[:, None].astype(np.uint8)
            return out
        return rgb


def obs_of(p, step, cmd):
    return SimpleNamespace(step=step, p=np.asarray(p["eef"][:3], float), rgb=p["rgb"], depth=p["depth"],
                           extrinsic=p["extrinsic"], wrist=p["wrist"], wrist_depth=p["wrist_depth"],
                           wrist_extrinsic=p["wrist_extrinsic"], wrist_K=p["wrist_intrinsics"], finger=p["finger"],
                           q=p["joints"], cmd_gripper=cmd)


def perception(sim, res):
    import perception as per
    from plus_episode import parse_packet
    from tasks.binfill_plus import MARGIN_ASK, carried_colour, parse_scene
    from tasks.plus_conveyor import ConveyorTracker
    p0 = parse_packet(sim._pk(sim.nv, {}))
    if p0["intrinsics"] is not None:
        per.K_DEFAULT[:] = p0["intrinsics"]
    scene = parse_scene(obs_of(p0, 0, 1.0))
    res["scene"] = {"bin": None if scene["bin"] is None else np.round(scene["bin"], 3).tolist(),
                    "button": None if scene["button"] is None else np.round(scene["button"], 3).tolist(),
                    "board": scene["board"], "doubts": scene["doubts"]}
    tr = ConveyorTracker(exclude=scene["exclude"], board=scene["board"])
    prev, grasp_z, lifted, want = 1.0, None, False, None
    g_ok = g_n = c_ok = c_n = 0
    trig = {"target margin": 0, "carried unclear": 0}
    for t in range(sim.nv, len(sim.T)):
        s = t - sim.nv
        x = sim.T[t]
        cmd = float(x["action/joint_action"][7])
        p = parse_packet(sim._pk(t, {}))
        o = obs_of(p, s, cmd)
        tr.observe(o, tcp=o.p, held_key=None)
        sg = x["info/simple_subgoal"][()]
        sg = sg.decode() if isinstance(sg, bytes) else str(sg)
        if cmd < 0 <= prev and re.search(r"(red|green|blue|yellow|cyan|magenta|orange)", sg):
            want = re.search(r"(red|green|blue|yellow|cyan|magenta|orange)", sg).group(1)
            near = sorted([u for u in tr.live() if not u.held], key=lambda u: np.linalg.norm(tr.pos(u.key) - o.p[:2]))
            n0 = near[0] if near else None
            good = n0 is not None and n0.label == want and np.linalg.norm(tr.pos(n0.key) - o.p[:2]) < 0.03
            g_n += 1
            g_ok += good
            if n0 is not None and tr.colour_margin(n0.key) < MARGIN_ASK:
                trig["target margin"] += 1
            grasp_z, lifted = None, False
        if cmd < 0 and o.finger < 0.035 and grasp_z is None and prev < 0:
            grasp_z = o.p[2]
        if grasp_z is not None and not lifted and o.p[2] > grasp_z + 0.05:
            lifted = True
            col, votes = carried_colour(o)
            vs = sorted(votes.values(), reverse=True) + [0, 0]
            c_n += 1
            c_ok += col == want
            if col is None or vs[0] < 2 * vs[1] or col != want:
                trig["carried unclear"] += 1
        prev = cmd
    res.update(grasp_label=f"{g_ok}/{g_n}", carried=f"{c_ok}/{c_n}", triggers=trig,
               perception_ok=g_ok == g_n and c_ok == c_n)


def main():
    h5, ep, variant, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    out.mkdir(parents=True, exist_ok=True)
    res = {"episode": ep, "variant": variant, "seed": seed, "exceptions": 0}
    try:
        perception(BFPerturb(h5, ep, variant, seed), res)
    except Exception as exc:
        res["exceptions"] += 1
        res.update(perception_error=repr(exc), traceback=traceback.format_exc()[-1500:])
    try:
        os.environ["COMPASS_BF_DRY_ASK"] = "1"
        os.environ.setdefault("COMPASS_LLM_BROKER", "http://127.0.0.1:1")
        sim = BFPerturb(h5, ep, variant, seed)
        import plus_run_bf
        rec = plus_run_bf.run_plus_episode(sim, out / "run", reset_kwargs={}, client=StubClient(), video=False,
                                           max_steps=len(sim.T) - sim.nv - 1)
        led = rec.get("ledger") or {}
        errs = led.get("field_errors") or []
        if variant == "whitetarget":
            snaps = {}
            pt = out / "run" / "premise_trace.jsonl"
            if pt.exists():
                for line in pt.read_text().splitlines():
                    d = json.loads(line)
                    if d.get("tracks") is not None:
                        snaps[d["step"]] = (d["tracks"], np.asarray(d.get("v") or [0, 0], float) / 1000.0)
            hit = n = 0
            prev = 1.0
            for t in range(sim.nv, len(sim.T)):
                x = sim.T[t]
                cmd = float(x["action/joint_action"][7])
                sg = x["info/simple_subgoal"][()]
                sg = sg.decode() if isinstance(sg, bytes) else str(sg)
                if cmd < 0 <= prev and "red" in sg:
                    s_ = t - sim.nv
                    k = max([k for k in snaps if k <= s_] or [-1])
                    tcp = np.asarray(x["obs/eef_state"][()], float)[:2]
                    n += 1
                    if k >= 0:
                        trs, vel = snaps[k]
                        dt = s_ - k
                        hit += any(v[2] == "white" and np.hypot(v[0] + vel[0] * dt - tcp[0],
                                                                v[1] + vel[1] * dt - tcp[1]) < 0.035
                                   for v in trs.values())
                prev = cmd
            res["white_at_grasps"] = f"{hit}/{n}"
            res["geo"] = led.get("geo")
        res["exceptions"] += len(errs) + (1 if rec.get("status") == "error" else 0)
        res.update(run_status=rec.get("status"), run_error=rec.get("error"), field_errors=errs,
                   asks=led.get("asks"), compiled_doubts=(rec.get("compiled") or {}).get("scene_doubts"))
    except Exception as exc:
        res["exceptions"] += 1
        res.update(run_error=repr(exc), traceback2=traceback.format_exc()[-1500:])
    (out / "stress.json").write_text(json.dumps(res, indent=1, default=str))
    print("RESULT", json.dumps({k: res.get(k) for k in ("episode", "variant", "exceptions", "grasp_label", "carried",
                                                         "triggers", "asks", "scene", "run_status", "run_error",
                                                         "perception_error", "white_at_grasps", "geo")},
                               default=str))


if __name__ == "__main__":
    main()
