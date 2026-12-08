"""Look-and-answer model calls of RoboMME-Plus VideoUnmaskSwap (task side).

The cameras do not move between the video and the execution, so video frames and the current frame align. When the
method's own evidence cannot carry a memory decision (no container drop or inventory found, the tracker did not
start, a target lost after the looks and the rebuild, repeated failed grasps on one target), the field does not hand
the stage to the policy (the policy cannot know which container hides which cube); it asks the model with:
  - key frames of the video: the cubes before the containers came down (inventory numbers drawn when there is an
    inventory), and, for one target, the last frames in which the tool still tracked it (its position marked);
  - the current frame (front | wrist) with EVERY container top found now numbered 1..N;
  - a 50/50 blend of the last key frame and the current frame (what moved since);
  - the method's own derived guess only as a hint.
The model answers with numbers of the current frame. The call itself is the shared tasks/answer_sheet.AnswerSheet
(budget, cache, validation; front camera, which is fixed and aligned with the video); the frame choice, the
candidates (container tops from front + wrist depth) and the question are the task's. The container tracker leads:
its answer is the hint, and the model is a check (the shared validation: still frames cannot follow swaps).

Functions:
  as_frame(o)                              frame dict of a StepObs (rgb, wrist, extrinsics, K)
  numbered(frame, occluders, tcp)          container top faces of a frame, numbered 1..N by (x, y)
  ask(sheet, kind, question, f, dets, keys, hint, log, calls)   one call through tasks/answer_sheet.AnswerSheet
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from perception import K_DEFAULT, project

SKILL = (Path(os.environ.get("COMPASS_SIM_SKILLS", Path(__file__).resolve().parents[4] / "skills" / "sim" / "robomme"))
         / "videounmaskswap" / "plus" / "ask")
CONT_TOP = 0.073


def as_frame(o):
    """Frame dict (the video's keys) of a runtime StepObs or a parsed packet dict."""
    if isinstance(o, dict):
        return o
    g = lambda k: getattr(o, k, None)  # noqa: E731
    return {"rgb": g("rgb"), "wrist": g("wrist"), "depth": g("depth"), "wrist_depth": g("wrist_depth"),
            "extrinsic": g("extrinsic"), "wrist_extrinsic": g("wrist_extrinsic"), "wrist_intrinsics": g("wrist_K"),
            "intrinsics": None}


def _obs(f):
    return SimpleNamespace(depth=None if f.get("depth") is None else np.asarray(f["depth"], float).squeeze(),
                           extrinsic=f.get("extrinsic"),
                           wrist_depth=None if f.get("wrist_depth") is None else np.asarray(f["wrist_depth"], float).squeeze(),
                           wrist_extrinsic=f.get("wrist_extrinsic"), wrist_K=f.get("wrist_intrinsics"))


def numbered(f, occluders=(), tcp=None, held=False):
    """Container top faces of frame f (front + wrist merged), sorted by (x, y): [xy, ...] numbered from 1."""
    from tasks.plus_containers import fused_detections
    dets = fused_detections(_obs(f), occluders, tcp=tcp, held=held)
    xy = sorted([np.asarray(d["xy"], float) for d in dets], key=lambda p: (round(float(p[0]), 2), float(p[1])))
    return xy


def _K(f, cam):
    K = f.get("intrinsics" if cam == "front" else "wrist_intrinsics")
    return K_DEFAULT if K is None or np.asarray(K).shape != (3, 3) else np.asarray(K, float)


def draw(f, marks, scale=2, caption=None, z=CONT_TOP, colour=(255, 255, 0)):
    """front | wrist of frame f enlarged, with text labels at world points: marks = [(label, xy), ...]."""
    ims = []
    for cam in ("front", "wrist"):
        rgb = f.get("rgb" if cam == "front" else "wrist")
        E = f.get("extrinsic" if cam == "front" else "wrist_extrinsic")
        if rgb is None:
            continue
        im = Image.fromarray(np.asarray(rgb, np.uint8)).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        if E is not None:
            for lab, xy in marks:
                u, v = project(np.array([xy[0], xy[1], z]), np.asarray(E, float), _K(f, cam)) * scale
                if -20 <= u < im.width + 20 and -20 <= v < im.height + 20:
                    dr.ellipse([u - 3, v - 3, u + 3, v + 3], outline=(255, 0, 255), width=2)
                    dr.rectangle([u + 4, v - 14, u + 6 + 7 * len(str(lab)), v - 1], fill=(0, 0, 0))
                    dr.text((u + 5, v - 14), str(lab), fill=colour)
        ims.append(im)
    out = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims)))
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width
    if caption:
        dr = ImageDraw.Draw(out)
        dr.rectangle([0, 0, 7 * len(caption) + 8, 13], fill=(0, 0, 0))
        dr.text((4, 1), caption, fill=(0, 255, 255))
    return out


def blend(a: Image.Image, b: Image.Image, caption=None):
    b = b.resize(a.size)
    out = Image.blend(a.convert("RGB"), b.convert("RGB"), 0.5)
    if caption:
        dr = ImageDraw.Draw(out)
        dr.rectangle([0, 0, 7 * len(caption) + 8, 13], fill=(0, 0, 0))
        dr.text((4, 1), caption, fill=(0, 255, 255))
    return out


def sheet(tiles, cols=2):
    tiles = [t for t in tiles if t is not None]
    W, H = max(t.width for t in tiles), max(t.height for t in tiles)
    out = Image.new("RGB", (cols * W, ((len(tiles) + cols - 1) // cols) * H))
    for i, im in enumerate(tiles):
        out.paste(im, ((i % cols) * W, (i // cols) * H))
    return out


def video_tiles(vid, idx, marks_fn=None, scale=1):
    """Captioned tiles of video frames idx (marks_fn(t) -> marks)."""
    n = len(vid)
    out = []
    for t in idx:
        if 0 <= t < n:
            out.append(draw(vid[t], marks_fn(t) if marks_fn else [], scale=scale, caption=f"video frame {t} of {n}"))
    return out


def front_box(f, xy, half=0.026, top=CONT_TOP):
    """Pixel box (u0, v0, u1, v1) of a container standing at xy in the front image of frame f."""
    E = f.get("extrinsic")
    pts = np.array([[xy[0] + dx, xy[1] + dy, z] for dx in (-half, half) for dy in (-half, half) for z in (0.0, top)])
    uv = np.array([project(p, np.asarray(E, float), _K(f, "front")) for p in pts])
    h, w = np.asarray(f["rgb"]).shape[:2]
    u0, v0 = np.clip(uv.min(0), 0, [w - 1, h - 1])
    u1, v1 = np.clip(uv.max(0), 0, [w - 1, h - 1])
    return [int(u0), int(v0), int(u1), int(v1)]


def mark_front(f, marks, z=CONT_TOP):
    """Front RGB of frame f (original size) with small labelled markers at world points: marks = [(label, xy)]."""
    im = Image.fromarray(np.asarray(f["rgb"], np.uint8)).copy()
    dr = ImageDraw.Draw(im)
    E = f.get("extrinsic")
    for lab, xy in marks:
        if E is None:
            break
        u, v = project(np.array([xy[0], xy[1], z]), np.asarray(E, float), _K(f, "front"))
        dr.ellipse([u - 4, v - 4, u + 4, v + 4], outline=(255, 0, 255), width=2)
        dr.text((u + 5, v - 11), str(lab), fill=(255, 255, 0))
    return np.asarray(im)


def candidates(f, dets):
    """answer_sheet candidates (dicts) for the containers dets (world xy) of frame f: number, front box, xy."""
    return [{"id": i + 1, "bbox": front_box(f, p), "xy": f"({p[0]:+.3f}, {p[1]:+.3f})"} for i, p in enumerate(dets)]


def ask(sheet, kind, question, f, dets, keys, hint, log, calls, n_answers=None):
    """One look-and-answer call through the shared answer_sheet (tasks/answer_sheet.AnswerSheet: budget, cache,
    validation). f: current frame dict; dets: container xy numbered 1..N; keys: [(label, front rgb)] video or
    recent key frames (objects moved since: not marked with the current boxes). Returns the shared Answer."""
    t0 = time.time()
    ans = sheet.ask(question, candidates(f, dets), np.asarray(f["rgb"]), keys=keys, hint=hint, n_answers=n_answers,
                    tag=kind, mark_keys=False, blends=1, crops=1)
    calls.append({"kind": f"ask:{kind}", "wall_s": round(time.time() - t0, 1), "ok": ans.ok, "ids": ans.ids,
                  "confidence": ans.confidence, "reason": ans.reason[:200], "cached": ans.cached, "usage": ans.usage})
    log(f"look-and-answer [{kind}] {time.time() - t0:.1f} s: ok {ans.ok} ids {ans.ids} {ans.confidence} ({ans.reason[:160]})")
    return ans
