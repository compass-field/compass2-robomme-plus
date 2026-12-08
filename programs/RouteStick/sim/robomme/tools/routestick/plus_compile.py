#!/usr/bin/env python3
"""RouteStick Plus compile: from the reset frame and the conditioning video to the field's plan. Never raises.

Ladder (each rung only when the one before has no usable answer; no model call when the mechanical reading is sure):
  execution layout   wrist view at reset (home pose looks down on the whole row) -> front view at reset
  stick tip          wrist depth at reset (stick below the hand against the distant table) -> 0 (standard stick)
  video layout       front, then wrist, of video frames 0, 1, n/2, n-1 (first good row fit)
  slot mapping       board colours in slot order, video vs execution (+1 same order, -1 reversed, 0 -> same order)
  route              video_route on the video TCP trace -> one model call on a contact sheet of the video with the
                     targets labelled and the mechanical reading shown (its answer is used when valid) -> the weak
                     mechanical reading as it is
Returns (plan or None, record). plan None: no layout or no route at all (the runner hands the episode to the policy).
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

import plus_scene as ps

K_FALLBACK = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])


def _K(p, key):
    K = p.get(key)
    if K is None:
        return K_FALLBACK
    K = np.asarray(K, dtype=float)
    return K if K.shape == (3, 3) else K_FALLBACK


def view_layouts(p, exclude=None):
    """Layouts of one parsed packet (wrist first, then front). Returns list of (name, layout)."""
    out = []
    if p.get("wrist") is not None and p.get("wrist_depth") is not None and p.get("wrist_extrinsic") is not None:
        out.append(("wrist", ps.detect_layout(p["wrist"], p["wrist_depth"], p["wrist_extrinsic"], _K(p, "wrist_intrinsics"),
                                              view="wrist", exclude=exclude)))
    if p.get("rgb") is not None and p.get("depth") is not None and p.get("extrinsic") is not None:
        out.append(("front", ps.detect_layout(p["rgb"], p["depth"], p["extrinsic"], _K(p, "intrinsics"), view="front",
                                              exclude=exclude)))
    return out


def robot_exclusion(kin, q, eef, off=0.0):
    """World points of the robot near the hand (hand body, camera, stick, wrist links) from the robot model."""
    if kin is None or q is None or eef is None:
        return None
    try:
        _, quat = kin.fk_pose(np.asarray(q, dtype=float))
        R = kin._rot(quat)
        hand0 = np.asarray(eef, dtype=float)[:3] - R @ np.array([0, 0, 0.15])
        lo, hi = np.array([-0.05, -0.12, -0.04]), np.array([0.05, 0.12, 0.08])

        def f(P):
            H = (P - hand0) @ R
            box = np.all((H > lo) & (H < hi), axis=1)
            stick = (np.linalg.norm(H[:, :2], axis=1) < 0.022) & (H[:, 2] > 0.0) & (H[:, 2] < 0.16 - off)
            arm = (np.linalg.norm(H[:, :2], axis=1) < 0.09) & (H[:, 2] > -0.30) & (H[:, 2] <= 0.0)
            return box | stick | arm
        return f
    except Exception:
        return None


def pick_layout(cands):
    """The wrist layout when it agrees with the front one (or is the only good one); else the lower fit residual."""
    good = [(n, l) for n, l in cands if l.get("ok")]
    full = [(n, l) for n, l in good if l.get("n_boards", 0) >= 4]
    if full and len(full) < len(good):
        good = full                      # a view that sees all four boards beats a partial view
    if not good:
        return None, "no view gave a row: " + "; ".join(f"{n}: {l.get('why')}" for n, l in cands)
    if len(good) == 1:
        return good[0][1], f"{good[0][0]} only"
    (n1, l1), (n2, l2) = good[0], good[1]
    d = float(np.max(np.linalg.norm(np.array(l1["targets"]) - np.array(l2["targets"]), axis=1)))
    if d < 0.025:
        return l1, f"{n1} (agrees with {n2} within {d:.3f} m)"
    best = min(good, key=lambda x: x[1].get("fit_rms", 1.0) - 0.002 * x[1].get("n_disks", 0))
    return best[1], f"{best[0]} (views differ by {d:.3f} m; lower residual)"


def map_route(route, sign):
    """Video target ids -> execution target ids (sign -1: reversed slot order)."""
    if sign >= 0:
        return route
    out = dict(route)
    out["start"] = 4 - int(route["start"])
    out["hops"] = [dict(h, a=4 - h["a"], b=4 - h["b"]) for h in route["hops"]]
    return out


def valid_hops(start, hops):
    if not isinstance(start, int) or not 0 <= start <= 4 or not hops:
        return False
    cur = start
    for h in hops:
        if h.get("a") != cur or not 0 <= h.get("b", -1) <= 4 or abs(h["b"] - h["a"]) != 1 or \
                h.get("dir") not in ("clockwise", "counterclockwise"):
            return False
        cur = h["b"]
    return True


def route_sheet(video, lay, d: Path, n=24):
    """Contact sheet of the video (front view) with T0..T4 labelled on every tile."""
    from PIL import Image, ImageDraw
    from perception import project
    idx = np.unique(np.linspace(0, len(video) - 1, n).round().astype(int))
    tiles = []
    T = np.array(lay["targets"], dtype=float)
    for i in idx:
        f = video[i]
        im = Image.fromarray(f["rgb"]).resize((256, 256))
        dr = ImageDraw.Draw(im)
        try:
            uv = project(np.c_[T, np.full(len(T), 0.01)], np.asarray(f["extrinsic"], float), _K(f, "intrinsics"))
            for k, (x, y) in enumerate(uv):
                dr.text((x - 6, y + 4), f"T{k}", fill=(255, 255, 0))
        except Exception:
            pass
        dr.text((3, 2), f"frame {i}", fill=(0, 255, 255))
        tiles.append(im)
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 256, rows * 256))
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % cols) * 256, (k // cols) * 256))
    sheet.save(d / "route_sheet.png")


def model_route(d: Path, skill: Path, reading: dict, log):
    """One model call on the video contact sheet; returns (start, hops) or None and the usage."""
    import argparse
    import compile_codex
    (d / "route_reading.txt").write_text(
        "Mechanical reading of the video (the stick tip's stops at targets and the side of each pass); it may be "
        "wrong or incomplete:\n" + ps.moves_text(reading.get("start"), reading.get("hops") or []) +
        f"\nissues: {reading.get('why')} {reading.get('notes')}\n")
    extra = json.loads((skill / "compile.json").read_text())
    args = argparse.Namespace(skill=skill.resolve(), resets=d.parent.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
                              effort="medium", extra_images=list(extra.get("extra_images", [])),
                              extra_text=list(extra.get("extra_text", [])), timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)),
                              retries=int(os.environ.get("COMPILE_RETRIES", 2)), backoff=float(os.environ.get("COMPILE_BACKOFF", 20)))
    _, _, out, usage = compile_codex.compile_one(args, int(d.name[2:]) if d.name.startswith("ep") else 0)
    if not isinstance(out, dict) or "error" in out:
        log(f"model route: no answer ({str(out)[:200]})")
        return None, usage
    try:
        start = int(out.get("start"))
        hops = [{"a": int(h["from"]), "b": int(h["to"]), "dir": str(h["direction"])} for h in out.get("hops", [])]
    except Exception:
        return None, usage
    if not valid_hops(start, hops):
        log(f"model route invalid: {out}")
        return None, usage
    return (start, hops), usage


def build_plan(p0: dict, video: list, d: Path, skill: Path, log=print, always_call=False, kin=None):
    rec = {"calls": 0, "usage": [], "ladder": []}
    t0 = time.time()
    try:
        # execution layout
        lay, why = pick_layout(view_layouts(p0, robot_exclusion(kin, p0.get("joints"), p0.get("eef"))))
        rec["exec_layout_source"] = why
        if lay is None:
            rec["ladder"].append("exec layout: none")
            log(f"compile: no execution layout ({why})")
            return None, rec
        # stick
        off, info = (None, {"why": "no wrist depth"})
        if p0.get("wrist_depth") is not None and p0.get("wrist_extrinsic") is not None and p0.get("eef") is not None:
            off, info = ps.stick_offset(p0["wrist_depth"], p0["wrist_extrinsic"], _K(p0, "wrist_intrinsics"), p0["eef"])
        rec["stick"] = {"offset": off, **info}
        if off is None or off > 0.12:
            rec["ladder"].append(f"stick offset unread ({info.get('why')}): 0")
            off = 0.0
        # video layout and route
        vlay, vwhy, route = None, "no video", None
        if video:
            n = len(video)
            for i in sorted({0, 1, n // 2, n - 1}):
                if 0 <= i < n:
                    ex = robot_exclusion(kin, video[i].get("joints"), video[i].get("eef"))
                    l2, w2 = pick_layout(view_layouts(video[i], ex)[::-1])       # front first in the video
                    if l2 is not None:
                        vlay, vwhy = l2, f"frame {i}: {w2}"
                        break
                    vwhy = w2
        rec["video_layout_source"] = vwhy
        sign, cinfo = (0, {})
        if vlay is not None:
            sign, cinfo = ps.colour_order_matches(vlay, lay)
            seen = min(sum(1 for b in vlay["boards"] if b.get("seen")), sum(1 for b in lay["boards"] if b.get("seen")))
            if seen < 3 and sign != 0:
                cinfo = dict(cinfo, note=f"only {seen} boards seen in one layout: colour order not used")
                sign = 0
            eef = np.array([np.asarray(f["eef"], float)[:3] if f.get("eef") is not None else np.full(3, np.nan) for f in video])
            route = ps.video_route(eef, vlay["targets"], 0.0)
        rec["colour_order"] = {"sign": sign, **cinfo}
        rec["video_route"] = None if route is None else {k: route.get(k) for k in ("ok", "why", "start", "hops", "notes")}
        start, hops, source = None, None, None
        if route is not None and route.get("hops") and valid_hops(route.get("start"), route["hops"]):
            start, hops, source = int(route["start"]), route["hops"], "video trace"
        if route is None or not route.get("ok") or always_call:
            rec["ladder"].append(f"video route not sure ({None if route is None else route.get('why')}): model call")
            try:
                if video and vlay is not None:
                    route_sheet(video, vlay, d)
                elif video:
                    route_sheet(video, lay, d)
                ans, usage = model_route(d, skill, route or {}, log)
                rec["calls"] += 1
                rec["usage"].append(usage)
                if ans is not None:
                    start, hops, source = ans[0], ans[1], "model"
            except Exception:
                log(f"model route failed: {traceback.format_exc()[-300:]}")
        if hops is None:
            log("compile: no route")
            rec["ladder"].append("no route")
            return None, rec
        r = map_route({"start": start, "hops": hops}, sign)
        plan = {"targets": lay["targets"], "boards": lay["boards"], "u": lay["u"], "n": lay["n"],
                "spacing": lay.get("spacing"), "start": int(r["start"]),
                "hops": [{"a": int(h["a"]), "b": int(h["b"]), "dir": h["dir"]} for h in r["hops"]],
                "tip_offset": float(off), "route_source": source}
        rec["plan"] = plan
        rec["exec_layout"] = {k: lay.get(k) for k in ("view", "spacing", "fit_rms", "n_boards", "n_disks", "refined")}
        rec["video_layout"] = None if vlay is None else {k: vlay.get(k) for k in ("view", "spacing", "fit_rms", "n_boards", "n_disks")}
        rec["seconds"] = round(time.time() - t0, 2)
        log(f"compile: {rec['seconds']} s, {rec['calls']} call(s); exec layout {why} spacing {lay.get('spacing')}; "
            f"video layout {vwhy}; colour order {sign} {cinfo}; stick tip +{off:.3f} m; route ({source}) start "
            f"T{plan['start']} hops {[(h['a'], h['b'], h['dir'][:3]) for h in plan['hops']]}")
        return plan, rec
    except Exception:
        rec["error"] = traceback.format_exc()[-1500:]
        log(f"compile error: {rec['error']}")
        return None, rec
