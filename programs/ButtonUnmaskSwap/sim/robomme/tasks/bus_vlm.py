"""High-effort VLM compile, initial binding, and dense-window disambiguation for ButtonUnmaskSwap.

Follows COMPASS2-High M4 principles:
- effort="high", timeout=110s (always < 180s control-stall limit), COMPASS_LLM_BROKER_INLINE=1.
- Proactive high-effort VLM binding at t=0 (wrist + front + zoomed crops) when scene is non-trivial.
- Unbiased prompts (never anchor on a single heuristic guess).
- Dense local event-spanning frames (entry -> exit) for occlusion/crossing disambiguation.
- Never raises: failures return ok=False cleanly so memory-preserving tracker continues.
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
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from tasks.bus_tracker import canon_color

BIND_SCHEMA = {
    "type": "object",
    "properties": {
        "targets": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "color": {"type": "string"},
                    "cube_id": {"type": "integer"},
                },
                "required": ["color", "cube_id"],
                "additionalProperties": False,
            },
        },
        "confident": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["targets", "confident", "reason"],
    "additionalProperties": False,
}

DISAMBIG_SCHEMA = {
    "type": "object",
    "properties": {
        "ranked_ids": {"type": "array", "items": {"type": "integer"}},
        "best_id": {"type": "integer"},
        "confident": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["ranked_ids", "best_id", "confident", "reason"],
    "additionalProperties": False,
}


def _to_png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _img(rgb: np.ndarray) -> Image.Image:
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(a[..., :3])


def _draw_numbered_boxes(rgb: np.ndarray, items: list[tuple[int, list[int]]], scale: int = 3, title: str = "") -> Image.Image:
    """Draw numbered yellow boxes on an upscaled RGB image."""
    im = _img(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale))
    d = ImageDraw.Draw(im)
    for cid, bbox in items:
        if bbox is None or len(bbox) != 4:
            continue
        u0, v0, u1, v1 = [int(x) for x in bbox]
        x0, y0, x1, y1 = u0 * scale - 2, v0 * scale - 2, (u1 + 1) * scale + 2, (v1 + 1) * scale + 2
        d.rectangle([x0, y0, x1, y1], outline=(255, 255, 0), width=2)
        tag = str(cid)
        tx = x1 + 2 if x1 + 20 < im.width else max(0, x0 - 18)
        ty = max(0, y0 - 2)
        d.rectangle([tx - 1, ty - 1, tx + 7 * len(tag) + 3, ty + 12], fill=(0, 0, 0))
        d.text((tx + 1, ty), tag, fill=(255, 255, 0))
    if title:
        d.rectangle([0, 0, 7 * len(title) + 8, 14], fill=(0, 0, 0))
        d.text((4, 1), title, fill=(255, 255, 255))
    return im


def _make_cube_crops_strip(wrist_rgb: Optional[np.ndarray], front_rgb: Optional[np.ndarray], cubes: list) -> Image.Image:
    """Create a 4x zoomed crop strip for every detected cube (wrist preferred, front fallback)."""
    cell = 96
    n = max(1, len(cubes))
    cols = min(6, n)
    rows = (n + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell, rows * (cell + 18)), (25, 25, 25))
    d = ImageDraw.Draw(canvas)
    for idx, c in enumerate(cubes):
        r, col_i = divmod(idx, cols)
        src = wrist_rgb if (wrist_rgb is not None and c.bbox_wrist is not None) else front_rgb
        bbox = c.bbox_wrist if (wrist_rgb is not None and c.bbox_wrist is not None) else c.bbox_front
        if src is not None and bbox is not None:
            H, W = src.shape[:2]
            u0, v0, u1, v1 = bbox
            pad = 8
            x0, y0 = max(0, u0 - pad), max(0, v0 - pad)
            x1, y1 = min(W, u1 + pad + 1), min(H, v1 + pad + 1)
            crop = _img(src[y0:y1, x0:x1]).resize((cell, cell), Image.NEAREST)
            canvas.paste(crop, (col_i * cell, r * (cell + 18) + 18))
        d.rectangle([col_i * cell, r * (cell + 18), (col_i + 1) * cell, r * (cell + 18) + 18], fill=(0, 0, 0))
        d.text((col_i * cell + 4, r * (cell + 18) + 3), f"#{c.cube_id}", fill=(255, 255, 0))
    return canvas


def _make_dense_window_sheet(frames: list[tuple[int, np.ndarray]], entry_uv: Optional[tuple[int, int]] = None) -> Image.Image:
    """Create a dense horizontal/grid contact sheet of local frames covering an occlusion/crossing window."""
    if not frames:
        return Image.new("RGB", (256, 256), (0, 0, 0))
    n = len(frames)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    cw, ch = 256, 256
    canvas = Image.new("RGB", (cols * cw, rows * ch), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for i, (st, rgb) in enumerate(frames):
        r, c = divmod(i, cols)
        im = _img(rgb).resize((cw, ch))
        if i == 0 and entry_uv is not None:
            dd = ImageDraw.Draw(im)
            u, v = entry_uv
            dd.ellipse([u - 12, v - 12, u + 12, v + 12], outline=(0, 255, 0), width=3)
        canvas.paste(im, (c * cw, r * ch))
        draw.rectangle([c * cw, r * ch, c * cw + 90, r * ch + 16], fill=(0, 0, 0))
        draw.text((c * cw + 4, r * ch + 2), f"step {st}", fill=(255, 255, 0))
    return canvas


@dataclass
class VLMBudget:
    max_calls: int = 6
    max_seconds: float = 380.0
    timeout: int = 110
    effort: str = "high"
    model: str = field(default_factory=lambda: os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"))
    broker: str = field(default_factory=lambda: os.environ.get("COMPASS_LLM_BROKER", "http://127.0.0.1:8770"))
    cache_dir: Optional[Path] = None
    calls: int = 0
    spent_s: float = 0.0
    records: list = field(default_factory=list)

    def can_call(self) -> tuple[bool, str]:
        if not self.broker:
            return False, "no broker"
        if self.calls >= self.max_calls:
            return False, f"call budget {self.max_calls} reached"
        if self.spent_s + 30.0 > self.max_seconds:
            return False, f"time budget {self.max_seconds}s reached"
        return True, ""

    def call(self, prompt: str, blobs: list[tuple[str, bytes]], schema: dict, tag: str, log=None) -> tuple[Optional[dict], dict]:
        ok, why = self.can_call()
        if not ok:
            if log:
                log(f"VLM[{tag}] skipped: {why}")
            return None, {"skipped": why}

        h = hashlib.sha1(prompt.encode())
        for n, b in blobs:
            h.update(n.encode())
            h.update(b)
        key = f"{tag}_{h.hexdigest()[:12]}"

        if self.cache_dir is not None:
            cp = self.cache_dir / f"{key}.json"
            if cp.exists():
                try:
                    rec = json.loads(cp.read_text())
                    if rec.get("output") is not None:
                        return rec["output"], {"cached": True, "latency_s": 0.0, "usage": rec.get("usage", {})}
                except Exception:
                    pass

        rem_t = max(35, int(min(self.timeout, self.max_seconds - self.spent_s)))
        body = {
            "id": key,
            "prompt": prompt,
            "model": self.model,
            "effort": self.effort,
            "timeout": rem_t,
            "schema": schema,
            "images_inline": [{"name": n, "b64": base64.b64encode(b).decode()} for n, b in blobs],
        }
        t0 = time.time()
        out, usage, err = None, {}, None
        try:
            req = urllib.request.Request(
                self.broker.rstrip("/") + "/call",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=rem_t + 30) as r:
                res = json.load(r)
            for line in (res.get("events") or "").splitlines():
                try:
                    ev = json.loads(line)
                    if ev.get("type") == "turn.completed":
                        usage = ev.get("usage", {}) or {}
                except Exception:
                    continue
            raw_out = res.get("output")
            if raw_out is not None:
                out = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
            else:
                err = f"no output (rc={res.get('returncode')}: {(res.get('stderr') or '')[-200:]})"
        except urllib.error.HTTPError as exc:
            err = f"HTTP {exc.code}"
        except Exception as exc:
            err = repr(exc)[:200]

        lat = round(time.time() - t0, 2)
        self.calls += 1
        self.spent_s += lat
        rec = {
            "tag": tag,
            "key": key,
            "effort": self.effort,
            "latency_s": lat,
            "usage": usage,
            "output": out,
            "error": err,
        }
        self.records.append(rec)
        if log:
            log(f"VLM[{tag}] effort={self.effort} lat={lat:.1f}s err={err} out={json.dumps(out)[:300]}")
        if self.cache_dir is not None:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                (self.cache_dir / f"{key}.json").write_text(json.dumps(rec, indent=1, default=str))
                (self.cache_dir / f"{key}_prompt.txt").write_text(prompt)
                for n, b in blobs:
                    (self.cache_dir / f"{key}_{n}").write_bytes(b)
            except Exception:
                pass
        return out, rec

    def stats(self) -> dict:
        return {
            "calls": self.calls,
            "seconds": round(self.spent_s, 1),
            "effort": self.effort,
            "input_tokens": sum(int((r.get("usage") or {}).get("input_tokens", 0) or 0) for r in self.records),
            "output_tokens": sum(int((r.get("usage") or {}).get("output_tokens", 0) or 0) for r in self.records),
            "failed": sum(1 for r in self.records if r.get("output") is None),
        }


def vlm_bind_initial_cubes(
    budget: VLMBudget,
    instruction: str,
    cubes: list,
    front_rgb: np.ndarray,
    wrist_rgb: Optional[np.ndarray],
    log=None,
) -> tuple[bool, list[str], dict[str, int], str]:
    """Proactive high-effort VLM binding of all target colors in instruction -> numbered cube IDs at t=0.

    Returns (ok, ordered_colors, color_to_cube_id, reason).
    """
    if not cubes:
        return False, [], {}, "no cubes"

    blobs = []
    img_desc = []
    if wrist_rgb is not None:
        w_items = [(c.cube_id, c.bbox_wrist) for c in cubes if c.bbox_wrist is not None]
        im_w = _draw_numbered_boxes(wrist_rgb, w_items, scale=3, title="WRIST t=0 (overhead, unoccluded)")
        blobs.append(("wrist_t0.png", _to_png_bytes(im_w)))
        img_desc.append(f"{len(blobs)}. wrist_t0.png: overhead wrist camera at reset with every small object boxed and numbered.")
    if front_rgb is not None:
        f_items = [(c.cube_id, c.bbox_front) for c in cubes if c.bbox_front is not None]
        im_f = _draw_numbered_boxes(front_rgb, f_items, scale=3, title="FRONT t=0 (some objects may be behind pillar)")
        blobs.append(("front_t0.png", _to_png_bytes(im_f)))
        img_desc.append(f"{len(blobs)}. front_t0.png: front camera at reset with visible objects numbered using the SAME IDs (a tall grey pillar may hide some objects in front view).")
    im_c = _make_cube_crops_strip(wrist_rgb, front_rgb, cubes)
    blobs.append(("cube_crops.png", _to_png_bytes(im_c)))
    img_desc.append(f"{len(blobs)}. cube_crops.png: 4x zoomed crops of each numbered object #1..#{len(cubes)}.")

    # Note: deliberately DO NOT include heuristic color names in the table so the VLM judges purely from pixels!
    cand_lines = [
        f"  #{c.cube_id}: xy=({c.xy[0]:+.3f}, {c.xy[1]:+.3f})m, footprint={c.area_cm2:.1f}cm2, height={c.top:.3f}m"
        for c in cubes
    ]
    prompt = (
        "You are the visual perception judge for a tabletop manipulation robot at episode reset (t=0), "
        "before white containers cover the colored objects.\n"
        f"Task instruction: \"{instruction}\"\n\n"
        "Images provided in order:\n" + "\n".join(img_desc) + "\n\n"
        "Detected small table objects (the two large white/grey buttons are excluded):\n"
        + "\n".join(cand_lines) + "\n\n"
        "Task:\n"
        "1. Read the instruction carefully and extract the EXACT ordered sequence of target cube colors to pick up.\n"
        "2. Independently inspect the images (trust wrist_t0.png and cube_crops.png first, as front_t0.png may be "
        "occluded by a grey pillar; account for any global dimness or lighting tint by comparing against the white/grey "
        "table buttons and robot links).\n"
        "3. Pay careful attention to distinguishing similar colors (e.g., yellow vs orange, red vs orange/magenta, "
        "purple vs blue, black vs dark grey, white vs yellow).\n"
        "4. Return JSON with `targets` in the exact pickup order requested by the instruction, where each entry has "
        "`color` (lowercase color name) and `cube_id` (the integer ID from the numbered boxes), `confident` (boolean), "
        "and `reason` (one concise sentence)."
    )
    out, _ = budget.call(prompt, blobs, BIND_SCHEMA, tag="bind_t0", log=log)
    if not isinstance(out, dict):
        return False, [], {}, "vlm call failed"
    valid_ids = {c.cube_id for c in cubes}
    targets = out.get("targets") or []
    ordered_colors = []
    mapping = {}
    for item in targets:
        col = canon_color(item.get("color", ""))
        cid = int(item.get("cube_id", -1))
        if col and cid in valid_ids:
            ordered_colors.append(col)
            mapping[col] = cid
    conf = bool(out.get("confident", False))
    reason = str(out.get("reason", ""))
    ok = conf and len(mapping) >= 1 and len(mapping) == len(targets)
    return ok, ordered_colors, mapping, reason


def vlm_disambiguate_container(
    budget: VLMBudget,
    window_frames: list[tuple[int, np.ndarray]],
    entry_uv: Optional[tuple[int, int]],
    current_rgb: np.ndarray,
    candidates: list[tuple[int, list[int], np.ndarray]],
    target_color: str,
    event_desc: str,
    log=None,
) -> tuple[bool, Optional[int], list[int], str]:
    """Unbiased dense-window VLM disambiguation across an occlusion/crossing window.

    candidates: list of (track_id, bbox_front, xy).
    Returns (confident_ok, best_tid, ranked_tids, reason).
    """
    if not candidates or not window_frames:
        return False, None, [], "no candidates or frames"

    # Subsample dense window to at most 8 frames evenly preserving endpoints
    if len(window_frames) > 8:
        idxs = np.linspace(0, len(window_frames) - 1, 8).round().astype(int)
        wf = [window_frames[i] for i in sorted(set(idxs))]
    else:
        wf = list(window_frames)

    sheet = _make_dense_window_sheet(wf, entry_uv=entry_uv)
    cur_im = _draw_numbered_boxes(
        current_rgb,
        [(tid, bb) for tid, bb, _ in candidates],
        scale=3,
        title=f"CURRENT step {wf[-1][0]} (numbered candidates)",
    )
    blobs = [
        ("dense_window.png", _to_png_bytes(sheet)),
        ("current_numbered.png", _to_png_bytes(cur_im)),
    ]
    cand_desc = "\n".join(f"  #{tid}: world xy=({xy[0]:+.3f}, {xy[1]:+.3f})m" for tid, _, xy in candidates)
    prompt = (
        "You are an independent visual tracking judge verifying the identity of a moving white container "
        f"that hides the {target_color} cube after an occlusion or close crossing ({event_desc}).\n\n"
        "Images:\n"
        "1. dense_window.png: dense sequential front-camera frames from entry to exit of the event. "
        "On the FIRST frame ONLY, a green circle marks the container hiding the target cube as it entered the event.\n"
        "2. current_numbered.png: the exit/current frame with all candidate containers boxed and numbered.\n\n"
        "Candidate containers in current_numbered.png:\n" + cand_desc + "\n\n"
        "Trace the container marked by the green circle on frame 1 forward step-by-step across dense_window.png "
        "using smooth motion continuity (velocity and direction before and after passing behind any pillar or arm). "
        "Independently determine which numbered candidate ID in current_numbered.png it corresponds to.\n"
        "Return JSON: `ranked_ids` (most likely candidate IDs first), `best_id` (top choice), "
        "`confident` (true only if motion clearly identifies it, false if genuinely ambiguous), and `reason`."
    )
    out, _ = budget.call(prompt, blobs, DISAMBIG_SCHEMA, tag=f"disambig_{target_color}", log=log)
    if not isinstance(out, dict):
        return False, None, [], "vlm call failed"
    valid = {tid for tid, _, _ in candidates}
    best = int(out.get("best_id", -1))
    ranked = [int(x) for x in (out.get("ranked_ids") or []) if int(x) in valid]
    if best not in valid:
        best = ranked[0] if ranked else None
    conf = bool(out.get("confident", False)) and (best is not None)
    return conf, best, ranked, str(out.get("reason", ""))
