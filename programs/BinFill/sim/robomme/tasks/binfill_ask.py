"""Look-and-answer model calls of the BinFill Plus field (task-side adapter; COMPASS2).

The field calls the model only when its own evidence is uncertain (see tasks/binfill_plus.py, "Uncertainty"):
  label    which numbered objects on the current frame are of the needed colours. Images: the current front frame
           with every live track numbered at its predicted position (hidden ones in a dashed box), the wrist frame,
           and the key frame of the last time the doubtful track was seen; the tracker's own reading as a hint.
  carried  which colour the cube held in the gripper has. Images: the wrist frame and an enlarged front crop around
           the gripper at the lift, the detector's votes as a hint.
Answers are cached per question key and reused until a premise changes; the number of calls is capped per episode and
per kind. A failed or invalid call returns None, and the caller keeps its own evidence (never the policy alone).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from perception import K_DEFAULT

COLOUR_CHOICES = ("red", "green", "blue", "yellow", "orange", "cyan", "magenta", "white", "grey", "black", "none")
BUDGET = {"label": 4, "carried": 4, "drop": 3}
TOTAL = 8


def project(E, K, pts):
    """World points (N, 3) to pixel (u, v) of a camera with world-to-camera extrinsic E (3x4, OpenCV axes)."""
    E = np.asarray(E, float)
    K = K_DEFAULT if K is None else np.asarray(K, float)
    P = np.asarray(pts, float).reshape(-1, 3)
    c = P @ E[:3, :3].T + E[:3, 3]
    z = np.where(np.abs(c[:, 2]) < 1e-6, 1e-6, c[:, 2])
    u = K[0, 0] * c[:, 0] / z + K[0, 2]
    v = K[1, 1] * c[:, 1] / z + K[1, 2]
    return np.stack([u, v], 1), c[:, 2] > 0


def _up(img, s=3):
    im = Image.fromarray(np.asarray(img, dtype=np.uint8))
    return im.resize((im.width * s, im.height * s), Image.NEAREST)


def numbered_frame(o, items, scale=3):
    """Front image enlarged `scale` times with numbered marks. items: (number, xyz, seen_now)."""
    im = _up(o.rgb, scale)
    dr = ImageDraw.Draw(im)
    if not items:
        return im
    uv, ok = project(o.extrinsic, None, [x for _, x, _ in items])
    for (n, _, seen), (u, v), good in zip(items, uv, ok):
        if not good:
            continue
        u, v = u * scale, v * scale
        r = 7 * scale
        col = (255, 255, 255) if seen else (255, 255, 0)
        if seen:
            dr.rectangle([u - r, v - r, u + r, v + r], outline=col, width=2)
        else:
            for a in range(0, 4 * r, 6):           # dashed box: predicted position of a hidden object
                dr.line([u - r + a // 2, v - r, u - r + a // 2 + 2, v - r], fill=col, width=2)
                dr.line([u - r + a // 2, v + r, u - r + a // 2 + 2, v + r], fill=col, width=2)
        dr.rectangle([u + r - 2, v - r - 16, u + r + 22, v - r + 2], fill=(0, 0, 0))
        dr.text((u + r + 1, v - r - 15), str(n), fill=col)
    return im


def crop_around(o, xyz, half=40, scale=4):
    """Front image crop around a world point, enlarged."""
    uv, ok = project(o.extrinsic, None, [xyz])
    u, v = (128, 128) if not ok[0] else uv[0]
    H, W = np.asarray(o.rgb).shape[:2]
    u0, v0 = int(np.clip(u - half, 0, W - 2 * half)), int(np.clip(v - half, 0, H - 2 * half))
    return _up(np.asarray(o.rgb)[v0:v0 + 2 * half, u0:u0 + 2 * half], scale)


class Asker:
    """Budgeted, cached model calls (broker COMPASS_LLM_BROKER via tools/videounmaskswap/vus_compile.model_call)."""

    def __init__(self, out_dir, log=None, enabled=True, budget=None, total=TOTAL):
        self.dir = Path(out_dir)
        self.log = log or (lambda m: None)
        self.enabled = enabled
        self.budget = dict(BUDGET, **(budget or {}))
        self.total = total
        self.calls = []
        self.cache = {}
        self.n = 0

    def left(self, kind) -> bool:
        used = sum(1 for c in self.calls if c["kind"] == kind)
        return self.enabled and used < self.budget.get(kind, 0) and len(self.calls) < self.total

    def _call(self, kind, key, prompt, images, schema):
        if key in self.cache:
            return self.cache[key]
        if not self.left(kind):
            return None
        import os
        if os.environ.get("COMPASS_BF_DRY_ASK"):
            # offline trigger count (stress tests): record the question, answer nothing
            self.calls.append({"kind": kind, "key": key, "wall_s": 0.0, "answer": None, "usage": {}, "dry": True})
            self.cache[key] = None
            return None
        import sys
        here = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(here / "tools" / "videounmaskswap"))
        import vus_compile
        self.n += 1
        tag = f"ask{self.n:02d}_{kind}"
        d = self.dir
        d.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, im in enumerate(images):
            p = d / f"{tag}_img{i}.png"
            (im if isinstance(im, Image.Image) else Image.fromarray(np.asarray(im, dtype=np.uint8))).save(p)
            paths.append(p)
        sp = d / f"{tag}.schema.json"
        sp.write_text(json.dumps(schema))
        t0 = time.time()
        try:
            ans, usage = vus_compile.model_call(d, prompt, "", paths, sp, tag, retries=1, timeout=120)
        except Exception as exc:          # noqa: BLE001 - a failed call leaves the field on its own evidence
            ans, usage = {"error": repr(exc)}, {}
        rec = {"kind": kind, "key": key, "wall_s": round(time.time() - t0, 1), "answer": ans, "usage": usage}
        self.calls.append(rec)
        self.log(f"model call {tag}: {rec['wall_s']} s: {json.dumps(ans)[:300]}")
        if not isinstance(ans, dict) or "error" in ans:
            self.cache[key] = None
            return None
        self.cache[key] = ans
        return ans

    # ------------------------------------------------------------------ questions
    def label(self, key, o, items, needed, hint, key_frame=None):
        """Which numbered objects are of each needed colour. items: (number, xyz, seen_now). Returns
        {colour: [numbers]} or None."""
        imgs = [numbered_frame(o, items)]
        if getattr(o, "wrist", None) is not None:
            imgs.append(_up(o.wrist, 2))
        if key_frame is not None:
            imgs.append(numbered_frame(key_frame[0], key_frame[1]))
        prompt = (
            "You see a robot workspace from a fixed front camera (image 1, enlarged), the robot's wrist camera (image 2)"
            + (" and an earlier front frame, the last one in which a doubtful object was seen (image 3)" if key_frame
               is not None else "") + ". Small cubes lie on the table or on a moving board. Numbered boxes mark the "
            "objects a tracker follows: a solid box is seen now, a dashed yellow box is the predicted position of an "
            "object hidden at the moment (by the arm or another object). Lighting and colours may be unusual; judge "
            "each cube's own surface colour relative to the scene.\n"
            f"Needed colours: {', '.join(needed)}.\n"
            "For every needed colour list the numbers of the marked objects that are cubes of that colour. A number may "
            "appear under at most one colour; leave out objects you cannot see well enough to tell. Also list numbers "
            "that are not cubes at all (shadows, robot parts, bin, button).\n"
            f"Hint (the tracker's own colour reading, may be wrong): {hint}\n")
        schema = {"type": "object", "additionalProperties": False, "required": ["colours", "not_cubes", "notes"],
                  "properties": {
                      "colours": {"type": "array", "items": {
                          "type": "object", "additionalProperties": False, "required": ["colour", "numbers"],
                          "properties": {"colour": {"type": "string"},
                                         "numbers": {"type": "array", "items": {"type": "integer"}}}}},
                      "not_cubes": {"type": "array", "items": {"type": "integer"}},
                      "notes": {"type": "string"}}}
        ans = self._call("label", key, prompt, imgs, schema)
        if ans is None:
            return None
        out = {}
        try:
            for e in ans.get("colours", []):
                out.setdefault(str(e["colour"]).lower(), []).extend(int(n) for n in e["numbers"])
            out["_not_cubes"] = [int(n) for n in ans.get("not_cubes", [])]
        except Exception:                 # noqa: BLE001
            return None
        return out

    def carried(self, key, o, hint):
        """Colour of the cube held in the gripper, or None (no answer)."""
        imgs = []
        if getattr(o, "wrist", None) is not None:
            imgs.append(_up(o.wrist, 2))
        imgs.append(crop_around(o, np.asarray(o.p, float)))
        prompt = ("A robot gripper has just lifted a small cube. Image 1 is the wrist camera, image 2 an enlarged crop "
                  "of the front camera around the gripper. Lighting may be unusual; judge the cube's own surface colour. "
                  "Which colour is the held cube? Answer 'none' if the gripper holds nothing.\n"
                  f"Hint (pixel votes of a colour detector, may be wrong): {hint}\n")
        schema = {"type": "object", "additionalProperties": False, "required": ["colour", "confidence"],
                  "properties": {"colour": {"type": "string", "enum": list(COLOUR_CHOICES)},
                                 "confidence": {"type": "string", "enum": ["high", "low"]}}}
        ans = self._call("carried", key, prompt, imgs, schema)
        if ans is None:
            return None
        return str(ans.get("colour", "")).lower() or None

    def choose(self, key, o, items, question):
        """One numbered object on the current front frame (0: none), or None (no answer)."""
        imgs = [numbered_frame(o, items)]
        prompt = ("You see a robot workspace from a fixed front camera (enlarged); numbered boxes mark candidate "
                  "objects. " + question + "\n")
        schema = {"type": "object", "additionalProperties": False, "required": ["number", "notes"],
                  "properties": {"number": {"type": "integer"}, "notes": {"type": "string"}}}
        ans = self._call("label", key, prompt, imgs, schema)
        try:
            return None if ans is None else int(ans["number"])
        except Exception:                 # noqa: BLE001
            return None

    def dropped(self, key, release_obs, o, bin_xyz, colour):
        """Did the released cube fall into the bin? True / False, or None (no answer). Images: the wrist frame at the
        release, the front frame at the release and now with the bin marked, and their blend."""
        imgs = []
        if getattr(release_obs, "wrist", None) is not None:
            imgs.append(_up(release_obs.wrist, 2))
        a = numbered_frame(release_obs, [(1, bin_xyz, True)])
        b = numbered_frame(o, [(1, bin_xyz, True)])
        imgs += [a, b, Image.blend(a, b, 0.5)]
        prompt = (f"A robot gripper held a {colour} cube above a bin (marked 1) and opened. Image 1: the wrist camera at "
                  "the release; image 2: the front camera at the release; image 3: the front camera now; image 4: a "
                  "blend of 2 and 3. A cube that falls into the bin disappears from view inside it. Did the cube fall "
                  "into the bin, or is it now lying beside the bin or elsewhere?\n")
        schema = {"type": "object", "additionalProperties": False, "required": ["in_bin", "notes"],
                  "properties": {"in_bin": {"type": "boolean"}, "notes": {"type": "string"}}}
        ans = self._call("drop", key, prompt, imgs, schema)
        if ans is None:
            return None
        return bool(ans.get("in_bin"))
