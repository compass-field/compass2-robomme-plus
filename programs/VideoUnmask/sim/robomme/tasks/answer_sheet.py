"""Look-and-answer model calls for memory decisions (RoboMME-Plus meta skill, shared module, `plus-shared-v1`).

The cameras are fixed, so a frame of the conditioning video and the current frame align pixel for pixel. The
standard call shows the model:
  1. the current frame, upscaled, with every candidate boxed and numbered;
  2. the key frames of the video (the last frame before something is hidden, grasp / release frames, frames around
     crossings), with the same numbers drawn at the candidates' current positions when `mark_keys` is set;
  3. a 50/50 blend of each key frame with the current frame (what was where, now);
  4. a crop sheet: each candidate's neighbourhood in the current frame and in the first key frame, side by side;
and the method's own derived answer only as a hint. The model answers JSON: candidate numbers, confidence, reason.

    sheet = AnswerSheet(max_calls=4, log=print)
    ans = sheet.ask("Which numbered object is <the thing the instruction refers to>?", candidates=scene.objects,
                    current=o.rgb, keys=[("last frame before the objects were hidden", video[t_hide])],
                    hint="tracker says 3", n_answers=1)
    if ans.ok: target = ans.ids[0]          # else: ans.reason says why (budget, timeout, invalid answer, ...)

Never raises: failures return Answer(ok=False, ids=[], reason=...). Calls are cached by the hash of their prompt and
images (memory, and `cache_dir` when given), so asking again with unchanged evidence costs nothing.

Key-frame selection helpers (no model): gripper_events, last_before_drop, crossings, pick_key_frames.
Environment: COMPASS_LLM_BROKER (http://127.0.0.1:8770), COMPILE_MODEL (gpt-6.1-sol).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = {
    "type": "object",
    "properties": {
        "ids": {"type": "array", "items": {"type": "integer"}},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
    },
    "required": ["ids", "confidence", "reason"],
    "additionalProperties": False,
}

PREAMBLE = """You are the perception judge of a robot that must remember what happened in a video.
The camera is fixed: the video frames and the current frame show the same table from the same viewpoint.
Candidates are boxed and numbered in the current frame. Images, in order:
{image_list}
Answer only from what the images show. The method's own derived answer is given as a hint; it may be wrong.
Return JSON: {{"ids": [candidate numbers], "confidence": "high|medium|low", "reason": "one short sentence"}}.
"""


@dataclass
class Answer:
    ok: bool
    ids: list = field(default_factory=list)
    confidence: str = ""
    reason: str = ""
    raw: object = None
    usage: dict = field(default_factory=dict)
    latency: float = 0.0
    cached: bool = False


# ----------------------------------------------------------------------------------------------- key frames
def gripper_events(widths, closed=0.036, min_len=3):
    """Grasp / release frames from finger widths (m, one finger; 0.04 open). A grasp is the first frame of a run of
    at least `min_len` frames below `closed` after an open run; a release the first open frame after it.
    Returns [(t, "grasp"|"release")]."""
    try:
        w = np.asarray([float(np.asarray(x).ravel()[0]) for x in widths])
        ev, state, run = [], "open", 0
        for t, x in enumerate(w):
            want = "closed" if x < closed else "open"
            run = run + 1 if want != state else 0
            if run >= min_len:
                state = want
                t0 = t - min_len + 1
                ev.append((t0, "grasp" if state == "closed" else "release"))
                run = 0
        return ev
    except Exception:          # noqa: BLE001
        return []


def last_before_drop(series, drop=1, hold=3):
    """Frames t where the value (e.g. visible object count) is at least `drop` higher than at every frame of the next
    `hold` frames: the last frame before something was covered or hidden."""
    try:
        s = np.asarray(series, dtype=float)
        out = []
        for t in range(len(s) - hold):
            if np.all(s[t + 1:t + 1 + hold] <= s[t] - drop) and (t == 0 or s[t - 1] >= s[t] - 0.5 * drop):
                out.append(t)
        return out
    except Exception:          # noqa: BLE001
        return []


def crossings(tracks, dist=0.04, pad=0):
    """Frames where two tracks come within `dist` of each other (exchanges, crossings).
    `tracks`: {key: [(t, (x, y)), ...]}. Returns [(t, key_a, key_b)] at the first frame of each close approach."""
    try:
        pos = {k: {int(t): np.asarray(xy, dtype=float) for t, xy in v} for k, v in (tracks or {}).items()}
        keys = sorted(pos, key=str)
        out = []
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                ts = sorted(set(pos[a]) & set(pos[b]))
                near = False
                for t in ts:
                    d = float(np.linalg.norm(pos[a][t] - pos[b][t]))
                    if d < dist and not near:
                        out.append((max(0, t - pad), a, b))
                    near = d < dist
        return sorted(out, key=lambda x: x[0])
    except Exception:          # noqa: BLE001
        return []


def pick_key_frames(n_frames, events, max_frames=4, min_gap=5):
    """Choose up to `max_frames` event frames (ints or (t, label, ...) tuples), spread over the video, dropping
    near-duplicates. Returns [(t, label)] sorted by time."""
    try:
        ev = []
        for e in events or []:
            if isinstance(e, (tuple, list)):
                ev.append((int(e[0]), " ".join(str(x) for x in e[1:]) or "event"))
            else:
                ev.append((int(e), "event"))
        ev = sorted({t: lab for t, lab in ev if 0 <= t < n_frames}.items())
        kept = []
        for t, lab in ev:
            if not kept or t - kept[-1][0] >= min_gap:
                kept.append((t, lab))
        if len(kept) > max_frames:
            idx = np.linspace(0, len(kept) - 1, max_frames).round().astype(int)
            kept = [kept[i] for i in sorted(set(idx))]
        return kept
    except Exception:          # noqa: BLE001
        return []


# ----------------------------------------------------------------------------------------------- rendering
def _img(rgb):
    from PIL import Image
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    return Image.fromarray(a[..., :3])


def _cand(c):
    if isinstance(c, dict):
        return int(c["id"]), [int(x) for x in c["bbox"]]
    return int(c.id), [int(x) for x in c.bbox]


def numbered(rgb, candidates, scale=3, colour=(255, 255, 0), title=None):
    """Upscaled image with each candidate's box and number (numbers on a dark tag)."""
    from PIL import ImageDraw
    im = _img(rgb)
    im = im.resize((im.width * scale, im.height * scale))
    d = ImageDraw.Draw(im)
    for c in candidates or []:
        i, (u0, v0, u1, v1) = _cand(c)
        u0, v0, u1, v1 = u0 * scale - 2, v0 * scale - 2, (u1 + 1) * scale + 2, (v1 + 1) * scale + 2
        d.rectangle([u0, v0, u1, v1], outline=colour, width=2)
        tx, ty = u1 + 2, max(0, v0 - 2)
        if tx + 16 > im.width:
            tx = max(0, u0 - 18)
        d.rectangle([tx - 1, ty - 1, tx + 7 * len(str(i)) + 3, ty + 12], fill=(0, 0, 0))
        d.text((tx + 1, ty), str(i), fill=colour)
    if title:
        d.rectangle([0, 0, 7 * len(title) + 6, 13], fill=(0, 0, 0))
        d.text((3, 1), title, fill=(255, 255, 255))
    return im


def blend(a, b, alpha=0.5):
    """Pixel blend of two aligned frames (fixed camera)."""
    A = np.asarray(a, dtype=float)[..., :3]
    B = np.asarray(b, dtype=float)[..., :3]
    if A.shape != B.shape:
        return np.asarray(b)[..., :3].astype(np.uint8)
    return np.clip(alpha * A + (1 - alpha) * B, 0, 255).astype(np.uint8)


def crop_sheet(candidates, frames, half=20, scale=3, cols=4):
    """For each candidate a row of crops (one per frame in `frames`: [(label, rgb)]) around its box, numbered."""
    from PIL import Image, ImageDraw
    cs = list(candidates or [])
    if not cs or not frames:
        return None
    cell = 2 * half * scale
    per = len(frames)
    ncol = max(1, min(cols, len(cs)))
    nrow = (len(cs) + ncol - 1) // ncol
    sheet = Image.new("RGB", (ncol * (per * cell + 8), nrow * (cell + 16)), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for k, c in enumerate(cs):
        i, (u0, v0, u1, v1) = _cand(c)
        cu, cv = (u0 + u1) // 2, (v0 + v1) // 2
        r, q = divmod(k, ncol)
        x0, y0 = q * (per * cell + 8), r * (cell + 16)
        for j, (lab, rgb) in enumerate(frames):
            a = np.asarray(rgb)[..., :3]
            H, W = a.shape[:2]
            pad = np.zeros((H + 2 * half, W + 2 * half, 3), dtype=np.uint8)
            pad[half:half + H, half:half + W] = a
            crop = pad[cv:cv + 2 * half, cu:cu + 2 * half]
            sheet.paste(_img(crop).resize((cell, cell)), (x0 + j * cell, y0 + 14))
        d.text((x0 + 2, y0), f"{i}: " + " | ".join(lab for lab, _ in frames), fill=(255, 255, 0))
    return sheet


# ----------------------------------------------------------------------------------------------- the call
def _png(im):
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


class AnswerSheet:
    """Look-and-answer calls with a per-episode budget, caching and validation (see the module docstring).

    Args:
        broker: Broker URL (default: env COMPASS_LLM_BROKER). Without one every ask returns ok=False.
        model, effort: Model and reasoning effort (default env COMPILE_MODEL or gpt-6.1-sol; medium).
        max_calls: Model calls allowed for this sheet (one episode); cached answers do not count.
        max_seconds: Total wall time allowed for calls; a call is not started when less than `timeout` remains.
        timeout: Seconds per call; retries: extra attempts on transport errors / invalid JSON.
        cache_dir: Directory for the disk cache and the call records (prompt, images, answer, usage).
        log: Optional callable for one-line event messages.
    """

    def __init__(self, broker=None, model=None, effort="medium", max_calls=6, max_seconds=600, timeout=120,
                 retries=1, cache_dir=None, log=None):
        self.broker = broker if broker is not None else os.environ.get("COMPASS_LLM_BROKER")
        self.model = model or os.environ.get("COMPILE_MODEL", "gpt-6.1-sol")
        self.effort = effort
        self.max_calls, self.max_seconds = max_calls, max_seconds
        self.timeout, self.retries = timeout, retries
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.log = log
        self.calls = 0
        self.spent = 0.0
        self.records = []
        self._cache = {}

    def _say(self, msg):
        if self.log:
            try:
                self.log(f"  answer_sheet: {msg}")
            except Exception:          # noqa: BLE001
                pass

    # ---- building
    def build(self, question, candidates, current, keys=(), hint=None, mark_keys=True, blends=True, crops=2,
              extra_text="", n_answers=None):
        """Return (prompt text, [(name, PIL image)]) for a question; no call is made.

        keys: [(label, rgb)] video key frames, in time order. mark_keys: draw the candidates' current boxes on them.
        blends: True (every key), False, or n (the first n keys) blended with the current frame.
        crops: 0/False for no crop sheet, else the crop sheet shows now + the first `crops` keys.
        """
        cands = [c for c in (candidates or [])]
        imgs = [("current.png", numbered(current, cands, title="NOW (numbered candidates)"))]
        desc = ["current.png: the current frame with the numbered candidates"]
        keys = [(str(lab), k) for lab, k in (keys or []) if k is not None]
        for j, (lab, k) in enumerate(keys, start=1):
            imgs.append((f"key{j}.png", numbered(k, cands if mark_keys else [], colour=(0, 255, 255),
                                                 title=f"VIDEO KEY {j}: {lab}")))
            desc.append(f"key{j}.png: video key frame {j} ({lab})" +
                        ("; the boxes mark where the numbered candidates are NOW" if mark_keys else ""))
            if blends is True or (not isinstance(blends, bool) and j <= int(blends or 0)):
                imgs.append((f"blend{j}.png", numbered(blend(k, current), cands, title=f"BLEND key {j} + now")))
                desc.append(f"blend{j}.png: key frame {j} blended 50/50 with the current frame, numbers as now")
        if crops and cands:
            frs = [("now", current)] + [(f"key{j}", k) for j, (_, k) in enumerate(keys[:int(crops)], start=1)]
            cs = crop_sheet(cands, frs)
            if cs is not None:
                imgs.append(("crops.png", cs))
                desc.append("crops.png: for each candidate number, close-ups: " + ", ".join(n for n, _ in frs))
        lines = []
        for c in cands:
            if isinstance(c, dict):
                lines.append(f"  {c['id']}: " + ", ".join(f"{k}={v}" for k, v in c.items() if k not in ("id", "bbox")))
            else:
                lines.append(f"  {c.id}: colour {c.colour.get('name')}, top {c.top * 100:.1f} cm, "
                             f"footprint {c.length * 100:.1f} x {c.width * 100:.1f} cm, world xy "
                             f"({c.xy[0]:+.3f}, {c.xy[1]:+.3f})")
        text = PREAMBLE.format(image_list="\n".join(f"  {i + 1}. {d}" for i, d in enumerate(desc)))
        text += f"\nCandidates (measured by depth; colour names are rough):\n" + ("\n".join(lines) or "  (none)")
        text += f"\n\nQuestion: {question}\n"
        if n_answers is not None:
            text += f"Give exactly {n_answers} candidate number(s).\n" if n_answers > 0 else \
                "Give an empty list if no candidate fits.\n"
        if hint:
            text += f"\nHint (the method's own derived answer, may be wrong): {hint}\n"
        if extra_text:
            text += f"\n{extra_text}\n"
        return text, imgs

    # ---- asking
    def ask(self, question, candidates, current, keys=(), hint=None, n_answers=None, allowed=None, tag="ask",
            **build_kw):
        """Build and send one look-and-answer call; validate the answer. Never raises."""
        t0 = time.time()
        try:
            cands = list(candidates or [])
            ids_ok = set(int(x) for x in allowed) if allowed is not None else {_cand(c)[0] for c in cands}
            if current is None:
                return Answer(False, reason="no current frame")
            text, imgs = self.build(question, cands, current, keys, hint, n_answers=n_answers, **build_kw)
            blobs = [(n, _png(im)) for n, im in imgs]
            key = hashlib.sha1((text + self.model + self.effort).encode() + b"".join(b for _, b in blobs)).hexdigest()
            hit = self._cache_get(key)
            if hit is not None:
                ans = self._validate(hit.get("out"), ids_ok, n_answers)
                ans.cached, ans.usage, ans.latency = True, hit.get("usage", {}), 0.0
                self._say(f"{tag}: cached answer {ans.ids} ({ans.reason})")
                return ans
            if not self.broker:
                return Answer(False, reason="no broker (COMPASS_LLM_BROKER unset)")
            if self.calls >= self.max_calls:
                return Answer(False, reason=f"call budget used ({self.calls}/{self.max_calls})")
            left = self.max_seconds - self.spent
            if left < min(self.timeout, 30):
                return Answer(False, reason=f"time budget used ({self.spent:.0f}/{self.max_seconds} s)")
            self.calls += 1
            out, usage, err = self._call(text, blobs, min(self.timeout, int(left)), f"{tag}.{key[:8]}")
            dt = time.time() - t0
            self.spent += dt
            rec = {"tag": tag, "key": key, "question": question, "out": out, "usage": usage, "error": err,
                   "latency": round(dt, 1), "hint": hint}
            self.records.append(rec)
            self._save(key, text, blobs, rec)
            if out is None:
                self._say(f"{tag}: call failed ({err}) after {dt:.0f} s")
                return Answer(False, reason=f"call failed: {err}", usage=usage, latency=dt)
            self._cache[key] = {"out": out, "usage": usage}
            ans = self._validate(out, ids_ok, n_answers)
            ans.usage, ans.latency = usage, dt
            self._say(f"{tag}: {ans.ids} {ans.confidence} in {dt:.0f} s ({ans.reason[:120]})")
            return ans
        except Exception as exc:          # noqa: BLE001
            return Answer(False, reason=f"answer_sheet error: {exc!r}", latency=time.time() - t0)

    def verify(self, k, candidates, current, what, keys=(), hint=None, tag="verify"):
        """Is candidate `k` the object described by `what`? Returns (yes: bool | None, Answer). The model answers
        [k] for yes, [] for no, or another number when a different candidate fits better (Answer.ids)."""
        q = (f"Is candidate {k} {what}? Answer [{k}] if yes. If not, answer the number of the candidate that is, or "
             f"[] if none is.")
        ans = self.ask(q, candidates, current, keys=keys, hint=hint, n_answers=None, tag=tag)
        if not ans.ok:
            return None, ans
        return (ans.ids == [int(k)]), ans

    def stats(self):
        toks = [r.get("usage", {}) for r in self.records]
        return {"calls": self.calls, "seconds": round(self.spent, 1),
                "input_tokens": sum(int(u.get("input_tokens", 0) or 0) for u in toks),
                "output_tokens": sum(int(u.get("output_tokens", 0) or 0) for u in toks),
                "failed": sum(1 for r in self.records if r.get("out") is None)}

    # ---- internals
    def _validate(self, out, ids_ok, n_answers):
        if not isinstance(out, dict):
            return Answer(False, reason=f"answer is not a JSON object: {str(out)[:120]}", raw=out)
        ids = out.get("ids")
        if not isinstance(ids, list):
            return Answer(False, reason="answer has no ids list", raw=out)
        try:
            ids = [int(x) for x in ids]
        except Exception:          # noqa: BLE001
            return Answer(False, reason=f"ids not integers: {ids}", raw=out)
        seen, uniq = set(), []
        for x in ids:
            if x not in seen:
                seen.add(x)
                uniq.append(x)
        bad = [x for x in uniq if x not in ids_ok]
        conf = str(out.get("confidence", ""))
        reason = str(out.get("reason", ""))
        if bad:
            return Answer(False, uniq, conf, f"ids {bad} are not candidates; model: {reason}", out)
        if n_answers is not None and n_answers > 0 and len(uniq) != n_answers:
            return Answer(False, uniq, conf, f"{len(uniq)} ids, {n_answers} wanted; model: {reason}", out)
        return Answer(True, uniq, conf, reason, out)

    def _call(self, text, blobs, timeout, req_id):
        body = {"id": req_id, "prompt": text, "model": self.model, "effort": self.effort, "timeout": timeout,
                "schema": SCHEMA,
                "images_inline": [{"name": n, "b64": base64.b64encode(b).decode()} for n, b in blobs]}
        err, usage = None, {}
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.broker.rstrip("/") + "/call", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=timeout + 60) as r:
                    res = json.load(r)
                for line in (res.get("events") or "").splitlines():
                    try:
                        e = json.loads(line)
                    except Exception:          # noqa: BLE001
                        continue
                    if e.get("type") == "turn.completed":
                        usage = e.get("usage", {}) or {}
                outp = res.get("output")
                if outp is None:
                    err = f"no output (rc {res.get('returncode')}: {(res.get('stderr') or '')[-200:]})"
                    continue
                return json.loads(outp) if isinstance(outp, str) else outp, usage, None
            except urllib.error.HTTPError as exc:
                err = f"HTTP {exc.code}"
            except Exception as exc:          # noqa: BLE001
                err = repr(exc)[:200]
        return None, usage, err

    def _cache_get(self, key):
        if key in self._cache:
            return self._cache[key]
        if self.cache_dir is not None:
            p = self.cache_dir / f"{key}.json"
            try:
                if p.exists():
                    rec = json.loads(p.read_text())
                    if rec.get("out") is not None:
                        self._cache[key] = rec
                        return rec
            except Exception:          # noqa: BLE001
                return None
        return None

    def _save(self, key, text, blobs, rec):
        if self.cache_dir is None:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps(rec, indent=1, default=str))
            (self.cache_dir / f"{key}_prompt.txt").write_text(text)
            for n, b in blobs:
                (self.cache_dir / f"{key}_{n}").write_bytes(b)
        except Exception:          # noqa: BLE001
            pass
