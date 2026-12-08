#!/usr/bin/env python3
"""Evidence tool of the MoveCube-Plus compile step: what the conditioning video shows, read mechanically.

Input: a layout dump (plus_episode.write_layout_dump): demo.npz with the video frames + the reset frame (front RGB-D,
TCP pose, finger opening), meta.json. No simulator state.

It reads
  - the scene of the first video frame (demonstration layout) and of the reset frame (execution layout)
    with plus_scene.read_scene;
  - every gripper closure in the video (finger opening, TCP at the closure, release);
  - which object the first closure took: the ball, the cue grip (raised, about 0.11 m), or a hand tool's
    handle (then the tool's head shape: hook / poke / scoop), and the method this implies;
  - method measurements used by the field (calibration of the demonstrated motion on this seed):
      ball: ball-centre drop height at the release (above the table), cube travel, release offset to the cube line
      cue:  pivot, aim turn, stroke length / speed / duration, cube travel
      tools: contact phase (tool held low and moving slowly): duration, speed and direction vs cube->target.

Writes plus_evidence.json, plus_evidence.txt (the model's text input) and plus_sheet.jpg (video frames around the
grasp and the motion, numbered) plus exec_overlay.png (reset frame with the execution objects labelled).
Usage: plus_evidence.py <dump dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from perception import project  # noqa: E402
from plus_scene import cube_xy, masks, read_scene, ramp_z  # noqa: E402

OPEN = 0.035
TCP_BALL = 0.002         # TCP height above the ball centre while the ball is held (exec demo: TCP 0.024, centre 0.0217)


def closures(finger):
    """Gripper closures from the finger opening: (start, settled opening, release or None)."""
    out, k, n = [], 0, len(finger)
    while k < n:
        if finger[k] < OPEN and (k == 0 or finger[k - 1] >= OPEN):
            j = k
            while j < n and finger[j] < OPEN:
                j += 1
            if j - k >= 10:
                seg = finger[min(k + 8, j - 1):min(k + 30, j)]
                out.append({"start": int(k), "settled": float(np.median(seg)), "release": int(j) if j < n else None, "frames": int(j - k)})
            k = j
        else:
            k += 1
    return out


def track_cube(rgb, depth, ext, frames, near=None):
    """Cube centre per listed frame (None where not seen)."""
    out = []
    for k in frames:
        m, W = masks(rgb[k], depth[k], ext)
        c = cube_xy(m, W, near=near, radius=0.25) if near is not None else cube_xy(m, W)
        out.append(None if c is None else c)
    return out


def last_cube(rgb, depth, ext, start, near, back=40):
    """Cube centre in the latest frame (from `start` backwards) where it is seen."""
    for k in range(start, max(start - back, 0), -1):
        m, W = masks(rgb[k], depth[k], ext)
        c = cube_xy(m, W, near=near, radius=0.4)
        if c is not None:
            return c, k
    return None, None


def stroke(P, s_from):
    """The fast stroke after frame s_from: (start, end, length, peak speed per frame) or None."""
    v = np.r_[0, np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)]
    idx = [k for k in range(s_from, len(P)) if v[k] > 0.006]
    if not idx:
        return None
    pk = max(idx, key=lambda k: v[k])
    a = pk
    while a > s_from and v[a] > 0.0015:
        a -= 1
    b = pk
    while b < len(P) - 1 and v[b + 1] > 0.0015:
        b += 1
    return {"start": int(a), "end": int(b), "length": float(np.linalg.norm(P[b, :2] - P[a, :2])), "peak_speed": float(v[pk]),
            "frames": int(b - a), "speeds": [round(float(x), 4) for x in v[a:b + 2]]}


def nearest(xy, cands):
    best = None
    for name, c in cands:
        if c is None:
            continue
        d = float(np.linalg.norm(np.asarray(c)[:2] - np.asarray(xy)[:2]))
        if best is None or d < best[1]:
            best = (name, d)
    return best


def run(d: Path) -> dict:
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text())
    z = np.load(d / "demo.npz")
    rgb, depth, eef, grip = z["rgb"], z["depth"], z["eef"], z["gripper"]
    ext = np.asarray(meta["front_camera_extrinsic_list_last"], dtype=float)
    nv = int(meta["n_video_frames"])
    # the simulator's frame list can end with the first execution frame (the reset layout): not part of the video
    if nv >= 2 and len(rgb) > nv and np.abs(rgb[nv - 1].astype(int) - rgb[nv].astype(int)).mean() < 2.0 \
            and np.abs(eef[nv - 1, :3] - eef[nv, :3]).max() < 1e-3:
        nv -= 1
    finger = grip[:nv, 0]
    P = eef[:nv, :3]
    yaw = np.degrees(np.unwrap(eef[:nv, 5]))
    demo_scene = read_scene(rgb[0], depth[0], ext)
    exec_scene = read_scene(rgb[nv], depth[nv], ext)
    cl = closures(finger)
    ev = {"n_video_frames": nv, "closures": [], "demo_scene": demo_scene, "exec_scene": exec_scene}
    for c in cl:
        c = dict(c)
        c["tcp"] = P[c["start"]].round(4).tolist()
        c["yaw_deg"] = round(float(yaw[c["start"]]), 1)
        ev["closures"].append(c)
    reading, why = "unknown", []
    grasp = ev["closures"][0] if ev["closures"] else None
    if grasp is not None:
        g = np.asarray(grasp["tcp"])
        cands = [("ball", demo_scene["ball"]["xyz"] if demo_scene["ball"] else None),
                 ("cue", demo_scene["cue"]["grip_xy"] if demo_scene["cue"] else None),
                 ("cube", demo_scene["cube"])]
        cands += [(f"tool{k}", t["handle_xy"]) for k, t in enumerate(demo_scene["tools"])]
        nb = nearest(g, cands)
        grasp["nearest_object"] = None if nb is None else {"name": nb[0], "dist": round(nb[1], 3)}
        released = grasp["release"] is not None
        if g[2] > 0.08:
            reading = "cue"
            why.append(f"closed {g[2]:.3f} m above the table (the raised cue grip)")
        elif nb is not None and nb[0] == "ball" and nb[1] < 0.06:
            reading = "ball"
            why.append(f"closed {nb[1]:.3f} m from the ball, finger {grasp['settled']:.4f}" + (", released later" if released else ""))
        elif grasp["settled"] > 0.017 and released:
            reading = "ball"
            why.append(f"finger {grasp['settled']:.4f} (ball-sized) and released later")
        elif nb is not None and nb[0].startswith("tool") and nb[1] < 0.06:
            t = demo_scene["tools"][int(nb[0][4:])]
            reading = t["kind_guess"] if t["kind_guess"] != "unknown" else "hand tool (kind unclear)"
            why.append(f"closed on a tool handle {nb[1]:.3f} m away; its head reads as {t['kind_guess']}")
        else:
            why.append(f"closure at {g.round(3).tolist()} near {grasp.get('nearest_object')}")
    ev["reading"], ev["reading_why"] = reading, why
    # cube travel in the video
    c0 = demo_scene["cube"]
    if c0 is not None:
        c1, k1 = last_cube(rgb, depth, ext, nv - 1, c0, back=60)
        ev["cube_start"] = np.round(c0, 4).tolist()
        ev["cube_end"] = None if c1 is None else np.round(c1, 4).tolist()
        if c1 is not None:
            ev["cube_travel"] = round(float(np.linalg.norm(c1[:2] - np.asarray(c0[:2]))), 4)
            if demo_scene["target"] is not None:
                ev["cube_end_to_target"] = round(float(np.linalg.norm(c1[:2] - np.asarray(demo_scene["target"]))), 4)
    if demo_scene["target"] is not None and c0 is not None:
        ev["demo_cube_target_dist"] = round(float(np.linalg.norm(np.asarray(demo_scene["target"]) - np.asarray(c0[:2]))), 4)
    if exec_scene["target"] is not None and exec_scene["cube"] is not None:
        ev["exec_cube_target_dist"] = round(float(np.linalg.norm(np.asarray(exec_scene["target"]) - np.asarray(exec_scene["cube"][:2]))), 4)
    # method measurements
    if grasp is not None:
        if reading == "ball" and grasp["release"] is not None and demo_scene["ramp"] is not None:
            r = grasp["release"] - 1
            pr = P[r]
            rb = demo_scene["ball"]["radius"] if demo_scene["ball"] else 0.02
            rp = demo_scene["ramp"]
            ev["ball"] = {"release_frame": int(r), "release_tcp": pr.round(4).tolist(), "ball_radius": round(rb, 4),
                          "centre_height": round(float(pr[2] - TCP_BALL), 4), "drop": round(float(pr[2] - TCP_BALL - rb), 4),
                          "ramp_surface_at_release": round(ramp_z(rp, pr[:2]), 4),
                          "clearance_above_ramp": round(float(pr[2] - TCP_BALL - rb - ramp_z(rp, pr[:2])), 4)}
            if c0 is not None:
                down = np.asarray(rp["down"])
                lat = np.array([-down[1], down[0]])
                ev["ball"]["release_lateral_offset"] = round(float((pr[:2] - np.asarray(c0[:2])) @ lat), 4)
                ev["ball"]["release_to_cube_along"] = round(float((np.asarray(c0[:2]) - pr[:2]) @ down), 4)
        if reading == "cue":
            st = stroke(P, grasp["start"] + 5)
            cu = demo_scene["cue"]
            cev = {"grasp_tcp": grasp["tcp"], "grasp_yaw": grasp["yaw_deg"], "stroke": st}
            if st is not None:
                cev["aim_turn_deg"] = round(float(yaw[st["start"]] - yaw[grasp["start"]]), 1)
                cev["pre_stroke_tcp"] = P[st["start"]].round(4).tolist()
                cev["post_stroke_tcp"] = P[st["end"]].round(4).tolist()
            if cu is not None and cu["pivot"] is not None:
                pv = np.asarray(cu["pivot"][:2])
                cev["pivot"] = pv.round(4).tolist()
                if st is not None:
                    cev["grip_pivot_before"] = round(float(np.linalg.norm(P[st["start"], :2] - pv)), 4)
                    cev["grip_pivot_after"] = round(float(np.linalg.norm(P[st["end"], :2] - pv)), 4)
                if c0 is not None:
                    cev["pivot_cube_dist"] = round(float(np.linalg.norm(np.asarray(c0[:2]) - pv)), 4)
            ev["cue"] = cev
        if reading not in ("ball", "cue", "unknown"):
            held = slice(grasp["start"], grasp["release"] or nv)
            Ph = P[held]
            v = np.r_[0, np.linalg.norm(np.diff(Ph[:, :2], axis=0), axis=1)]
            low = (Ph[:, 2] < 0.06) & (v < 0.004) & (v > 0.0002)
            idx = np.where(low)[0]
            tev = {"held_frames": int(len(Ph))}
            if len(idx) > 5:
                a, b = idx[0], idx[-1]
                mv = Ph[b, :2] - Ph[a, :2]
                tev.update(contact_frames=int(b - a), contact_tcp_z=round(float(np.median(Ph[idx, 2])), 4),
                           contact_motion=np.round(mv, 4).tolist(), contact_speed=round(float(np.median(v[idx])), 5))
                if c0 is not None and demo_scene["target"] is not None:
                    ct = np.asarray(demo_scene["target"]) - np.asarray(c0[:2])
                    cosang = float(mv @ ct / (np.linalg.norm(mv) * np.linalg.norm(ct) + 1e-9))
                    tev["contact_motion_vs_cube_to_target_deg"] = round(float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))), 1)
            tev["yaw_change_deg"] = round(float(yaw[min((grasp["release"] or nv) - 1, nv - 1)] - yaw[grasp["start"]]), 1)
            ev["tool"] = tev
    write_outputs(d, ev, rgb, nv, ext, P, grasp)
    return ev


def _label(img, pts, ext, labels, scale=3):
    im = Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for (p, lab) in zip(pts, labels):
        uv = project(np.asarray(p, dtype=float), ext) * scale
        dr.ellipse([uv[0] - 6, uv[1] - 6, uv[0] + 6, uv[1] + 6], outline=(255, 255, 0), width=2)
        dr.text((uv[0] + 8, uv[1] - 8), lab, fill=(255, 255, 0))
    return im


def exec_objects(sc):
    """Labelled objects of a scene: (label, world point)."""
    out = []
    if sc["cube"] is not None:
        out.append(("cube", [sc["cube"][0], sc["cube"][1], 0.02]))
    if sc["target"] is not None:
        out.append(("target", [sc["target"][0], sc["target"][1], 0.0]))
    if sc["ball"] is not None:
        out.append(("ball", sc["ball"]["xyz"]))
    if sc["cue"] is not None:
        out.append(("cue grip", [*sc["cue"]["grip_xy"], sc["cue"]["grip_top"]]))
    if sc["ramp"] is not None:
        out.append(("ramp top", [*sc["ramp"]["top_xy"], sc["ramp"]["top_z"]]))
    for k, t in enumerate(sc["tools"]):
        out.append((f"T{k} handle", [*t["handle_xy"], 0.02]))
        out.append((f"T{k} head", [*t["tip_xy"], 0.01]))
    return out


def write_outputs(d, ev, rgb, nv, ext, P, grasp):
    # video sheet: 6 frames before the grasp, 18 frames over the held phase / after
    if grasp is not None:
        a = max(grasp["start"] - 60, 0)
        idx = list(np.linspace(a, grasp["start"], 6).round().astype(int)) + \
            list(np.linspace(grasp["start"] + 5, nv - 1, 18).round().astype(int))
    else:
        idx = list(np.linspace(0, nv - 1, 24).round().astype(int))
    cols, h, w = 6, rgb.shape[1], rgb.shape[2]
    canvas = Image.new("RGB", (cols * w, ((len(idx) + cols - 1) // cols) * h))
    for n, k in enumerate(idx):
        im = Image.fromarray(rgb[k])
        ImageDraw.Draw(im).text((3, 2), f"v{k}", fill=(255, 255, 0))
        canvas.paste(im, ((n % cols) * w, (n // cols) * h))
    canvas.save(d / "plus_sheet.jpg", quality=90)
    objs = exec_objects(ev["exec_scene"])
    _label(rgb[nv], [p for _, p in objs], ext, [l for l, _ in objs]).save(d / "exec_overlay.png")
    objs = exec_objects(ev["demo_scene"])
    _label(rgb[0], [p for _, p in objs], ext, [l for l, _ in objs]).save(d / "demo_overlay.png")
    (d / "plus_evidence.json").write_text(json.dumps(ev, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    (d / "plus_evidence.txt").write_text(describe(ev) + "\n")


def _r(v, n=3):
    return None if v is None else [round(float(x), n) for x in v]


def scene_text(sc):
    lines = [f"  cube {_r(sc['cube'])}, target {_r(sc['target'])}"]
    lines.append(f"  ball: {'none' if sc['ball'] is None else _r(sc['ball']['xyz'])}")
    rp = sc["ramp"]
    lines.append("  ramp: none" if rp is None else
                 f"  ramp: toe {_r(rp['toe_xy'])}, top {_r(rp['top_xy'])} (height {rp['top_z']:.3f}), grade {rp['grade_deg']:.0f} deg")
    cu = sc["cue"]
    lines.append("  cue: none" if cu is None else
                 f"  cue: grip {_r(cu['grip_xy'])} at {cu['grip_top']:.3f} m, pivot {_r(cu['pivot'])}, stick heading {cu['yaw_deg']:.0f} deg")
    for k, t in enumerate(sc["tools"]):
        hd = t["head"]
        lines.append(f"  T{k}: hand tool, handle {_r(t['handle_xy'])}, shaft heading {t['yaw_deg']:.0f} deg, head at "
                     f"{_r(t['tip_xy'])} ({hd['along'][1] - hd['along'][0]:.3f} m along x {hd['across'][1] - hd['across'][0]:.3f} m across "
                     f"the shaft; shape reads as {t['kind_guess']})")
    if not sc["tools"]:
        lines.append("  no hand tool found")
    return "\n".join(lines)


def describe(ev):
    L = [f"Conditioning video: {ev['n_video_frames']} frames (sheet: v<frame>)."]
    L.append("Demonstration layout (first video frame):")
    L.append(scene_text(ev["demo_scene"]))
    L.append("Gripper closures in the video (finger opening 0.04 = open):")
    for c in ev["closures"]:
        L.append(f"  frames {c['start']}..{(c['release'] or ev['n_video_frames']) - 1}: settled opening {c['settled']:.4f} m, "
                 f"TCP {_r(c['tcp'])}, yaw {c['yaw_deg']} deg, " + ("released" if c["release"] else "held to the end")
                 + (f"; nearest object {c['nearest_object']['name']} at {c['nearest_object']['dist']} m" if c.get("nearest_object") else ""))
    if not ev["closures"]:
        L.append("  none")
    L.append(f"Mechanical reading of the method: {ev['reading']} ({'; '.join(ev['reading_why'])})")
    if "cube_travel" in ev:
        L.append(f"Cube in the video: {_r(ev['cube_start'])} -> {_r(ev['cube_end'])}, travel {ev['cube_travel']} m, "
                 f"ends {ev.get('cube_end_to_target')} m from the target centre")
    for key in ("ball", "cue", "tool"):
        if key in ev:
            L.append(f"{key} measurements: {json.dumps(ev[key])}")
    L.append("Execution layout (reset frame, labels in exec_overlay.png):")
    L.append(scene_text(ev["exec_scene"]))
    return "\n".join(L)


if __name__ == "__main__":
    e = run(Path(sys.argv[1]))
    print(describe(e))
