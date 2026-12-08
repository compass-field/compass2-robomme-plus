"""Look-and-answer model calls of RoboMME-Plus VideoRepick (task-side adapter; COMPASS2 uncertainty principle).

The cameras are fixed (front) or follow the arm (wrist), so the video frames and the current frame align. Every call
gives the model the decisive raw frames, not only the tracker's list: the key frames (the grasp in the video, the last
frame in which the target was seen apart from the others), the current frame with every candidate numbered, and a
blend of the key frame and the current frame (front camera, fixed). The tracker's own answer is a hint in the text.
The model answers with a candidate number.

  frame_tile(f, marks, ...)          one frame: front crop around the marks (upscaled) | wrist image, marks drawn
  ask(out, kind, rows, text, ...)    contact sheet of titled rows, one call, the answer as a candidate key or None
  Budget(max_calls, wall_s)          per-episode cap of calls and of the controller's wall time (RUNTIME.md: 1,200 s,
                                     180 s without a control step; a call takes ~20-60 s)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SKILL = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[3] / "skills" / "sim" / "robomme")) / "videorepick" / "plus"
MAX_CALLS = 4               # model calls per episode
WALL_LIMIT = 900.0          # s since the episode start after which no call is made (controller limit 1,200 s)
CALL_TIMEOUT = 100          # s; one attempt only (RUNTIME.md: 180 s without a control step ends the controller)
COLOURS = [(255, 255, 0), (0, 255, 255), (255, 128, 0), (0, 255, 0), (255, 0, 255), (255, 255, 255), (128, 200, 255),
           (255, 160, 160), (180, 255, 120), (200, 160, 255)]


class Budget:
    """Model-call budget of one episode: at most `max_calls` calls, none after `wall_s` seconds from `t0`."""

    def __init__(self, t0=None, max_calls=MAX_CALLS, wall_s=WALL_LIMIT):
        self.t0 = time.time() if t0 is None else t0
        self.max_calls, self.wall_s = max_calls, wall_s
        self.used = 0
        self.denied = []

    def take(self, kind: str) -> bool:
        if self.used >= self.max_calls or time.time() - self.t0 > self.wall_s:
            self.denied.append(kind)
            return False
        self.used += 1
        return True


def _K(f, cam):
    from perception import K_DEFAULT
    K = f.get("intrinsics" if cam == "front" else "wrist_intrinsics")
    return K_DEFAULT if K is None or np.asarray(K).shape != (3, 3) else np.asarray(K, dtype=float)


def _uv(f, cam, xy, z):
    from perception import project
    E = f.get("extrinsic" if cam == "front" else "wrist_extrinsic")
    if E is None:
        return None
    return project(np.array([xy[0], xy[1], z]), np.asarray(E, float), _K(f, cam))


def _label(dr, u, v, lab, col):
    dr.ellipse([u - 9, v - 9, u + 9, v + 9], outline=col, width=2)
    w = 8 * len(lab) + 4
    dr.rectangle([u + 9, v - 20, u + 9 + w, v - 6], fill=(0, 0, 0))
    dr.text((u + 11, v - 20), lab, fill=col)


def frame_tile(f, marks, z=0.041, centre=None, half=0.13, scale=4, title="", blend=None, wrist=True, fixed=False):
    """One frame as an image: the front camera cropped around `centre` (default: the marks) and upscaled, the wrist
    camera (unmarked) beside it; each mark (label, xy, colour) drawn at its position in the front crop; `fixed`: the crop
    is exactly `centre` +- `half` (the same crop in every row of a sheet). `blend`: another frame mixed 50/50 into the
    front crop (fixed camera: what moved shows twice)."""
    rgb = f.get("rgb")
    parts = []
    if rgb is not None and f.get("extrinsic") is not None:
        img = np.asarray(rgb, dtype=float)
        if blend is not None and blend.get("rgb") is not None:
            img = 0.5 * img + 0.5 * np.asarray(blend["rgb"], dtype=float)
        img = img.clip(0, 255).astype(np.uint8)
        pts = [np.asarray(m[1], float) for m in marks] or [np.zeros(2)]
        c = np.asarray(centre, float) if centre is not None else np.mean(pts, axis=0)
        h = half if fixed else max(half, float(np.max([np.abs(p - c).max() for p in pts])) + 0.06)
        corners = [_uv(f, "front", c + np.array(d) * h, z) for d in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
        us, vs = [q[0] for q in corners], [q[1] for q in corners]
        H, W = img.shape[:2]
        u0, u1 = int(np.clip(min(us) - 8, 0, W - 16)), int(np.clip(max(us) + 8, 16, W))
        v0, v1 = int(np.clip(min(vs) - 12, 0, H - 16)), int(np.clip(max(vs) + 8, 16, H))
        sc = max(2, min(scale, int(512 / max(u1 - u0, v1 - v0))))
        im = Image.fromarray(img[v0:v1, u0:u1]).resize(((u1 - u0) * sc, (v1 - v0) * sc), Image.LANCZOS)
        dr = ImageDraw.Draw(im)
        for lab, xy, col in marks:
            q = _uv(f, "front", xy, z)
            if q is not None:
                _label(dr, (q[0] - u0) * sc, (q[1] - v0) * sc, lab, col)
        parts.append(im)
    if wrist and f.get("wrist") is not None and f.get("wrist_extrinsic") is not None:
        # unmarked: the wrist pose of a packet can lag its image while the arm moves (marks would be misplaced)
        parts.append(Image.fromarray(np.asarray(f["wrist"], np.uint8)).resize((384, 384), Image.LANCZOS))
    if not parts:
        return None
    Hh = max(p.height for p in parts)
    out = Image.new("RGB", (sum(p.width for p in parts) + 4 * (len(parts) - 1), Hh + 22), (40, 40, 40))
    x = 0
    for p in parts:
        out.paste(p, (x, 22))
        x += p.width + 4
    ImageDraw.Draw(out).text((4, 4), title, fill=(255, 255, 0))
    return out


def sheet(tiles, cols=2):
    tiles = [t for t in tiles if t is not None]
    if not tiles:
        return None
    W, H = max(t.width for t in tiles), max(t.height for t in tiles)
    out = Image.new("RGB", (cols * W, ((len(tiles) + cols - 1) // cols) * H), (20, 20, 20))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * W, (i // cols) * H))
    return out


def number_marks(cands, pos, highlight=None):
    """Marks numbering the candidates 1..k at their positions (dict key -> xy); returns (marks, number -> key)."""
    marks, num = [], {}
    for i, k in enumerate(cands):
        if k not in pos:
            continue
        n = str(i + 1)
        num[n] = k
        marks.append((n, pos[k], (255, 40, 40) if k == highlight else COLOURS[i % len(COLOURS)]))
    return marks, num


def ask(out: Path, kind: str, tiles, text: str, num: dict, calls: list, log, budget: Budget | None = None,
        prompt_name="look"):
    """One look-and-answer call. Returns (candidate key or None, answer dict)."""
    if budget is not None and not budget.take(kind):
        log(f"model call {kind} skipped: budget ({budget.used} calls, {time.time() - budget.t0:.0f} s)")
        calls.append({"kind": kind, "skipped": "budget"})
        return None, {"error": "budget"}
    sys.path.insert(0, str(HERE.parent / "videounmaskswap"))
    import vus_compile
    k = len([c for c in calls if c.get("kind") == kind]) + 1
    d = Path(out) / f"{kind}{k}"
    d.mkdir(parents=True, exist_ok=True)
    sh = sheet(tiles)
    if sh is None:
        return None, {"error": "no frames"}
    sh.save(d / "sheet.jpg", quality=88)
    prompt = (SKILL / prompt_name / "compile_prompt.md").read_text()
    t0 = time.time()
    try:
        ans, usage = vus_compile.model_call(d, prompt, text, [d / "sheet.jpg"], SKILL / prompt_name / "compiled.schema.json",
                                            kind, retries=0, timeout=CALL_TIMEOUT)
    except Exception as exc:          # noqa: BLE001 - a failed call is an unanswered question, never an exception
        ans, usage = {"error": repr(exc)}, {}
    calls.append({"kind": kind, "wall_s": round(time.time() - t0, 1), "answer": ans, "usage": usage,
                  "candidates": {n: str(c) for n, c in num.items()}})
    log(f"model call {kind}{k}: {time.time() - t0:.1f} s: {ans}")
    if not isinstance(ans, dict) or "error" in ans or not ans.get("confident", False):
        return None, ans
    return num.get(str(ans.get("number", "")).strip()), ans
