"""Degradation ladder of the RoboMME-Plus VideoUnmask compile step (COMPASS2; used by plus_run_vu.py).

The normal path (vu_video evidence -> one model call on the inventory -> targets bound to tracked containers) rests
on what three released scenes showed. On an unseen scene any step may fail or stay ambiguous; this module keeps the
episode acting in this order:
  1. compile fails (no model answer): the mechanical colour-name reading of the inventory (`mechanical_partial`);
  2. a target cube has no container bound to it (landed off-centre, cube hidden by a pillar or light): the nearest
     container that is not bound to another cube, within RELAX (`relaxed_bind`);
  3. a step of the instruction still has no container (no inventory object of that colour, evidence or compile
     failed): one model rebuild call on a contact sheet (sampled video frames + the first control frame with every
     tracked container numbered) that names the containers to lift in order (`rebuild_targets`);
  4. nothing at all: the caller hands the episode to the policy with the task prompt (tasks/safe_field.PolicyOnly).
Every fallback taken is recorded as {"kind": ..., "detail": ...}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RELAX = 0.10        # m; relaxed binding radius (normal binding: vu_video.BIND = 4.5 cm)


def mechanical_partial(instruction, cubes):
    """Inventory ids per instruction step by colour name only. Returns a list of (colour, every, [ids]) per step
    (an empty id list where no inventory object has that colour name; singular steps keep the first match)."""
    import vus_compile
    out = []
    for colour, every in vus_compile.instruction_steps(instruction):
        ids = [c["id"] for c in cubes if vus_compile._same(c["colour"], colour)]
        out.append((colour, every, ids if every else ids[:1]))
    return out


def relaxed_bind(tracker, cube, taken):
    """Tracker key of the nearest container to `cube` that carries no other cube's key and is not `taken`."""
    xy = np.asarray(cube["xy"][:2], float)
    best, bd = None, RELAX
    for t in tracker.tracks:
        if t.key in taken or isinstance(t.key, int):
            continue
        d = float(np.linalg.norm(t.pos - xy))
        if d < bd:
            best, bd = t.key, d
    return best


def video_sheet(vid, n=12, scale=1):
    """Contact sheet of n evenly sampled video frames (front | wrist), labelled with the frame index."""
    from PIL import Image, ImageDraw
    if not vid:
        return None
    idx = sorted(set(np.linspace(0, len(vid) - 1, min(n, len(vid))).round().astype(int).tolist()))
    tiles = []
    for t in idx:
        f = vid[t]
        ims = [Image.fromarray(np.asarray(f[k])) for k in ("rgb", "wrist") if f.get(k) is not None]
        if not ims:
            continue
        w = sum(i.width for i in ims)
        tile = Image.new("RGB", (w, ims[0].height + 12))
        x = 0
        for i in ims:
            tile.paste(i, (x, 12))
            x += i.width
        ImageDraw.Draw(tile).text((2, 0), f"video frame {t}", fill=(255, 255, 0))
        tiles.append(tile)
    if not tiles:
        return None
    cols = 3
    W, H = tiles[0].width, tiles[0].height
    out = Image.new("RGB", (cols * W, ((len(tiles) + cols - 1) // cols) * H))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * W, (i // cols) * H))
    return out


def numbered_sheet(p0, tracker, path):
    """Front | wrist of the first control frame, every tracked container numbered 1..n; returns {number: key}."""
    from PIL import Image, ImageDraw
    from perception import K_DEFAULT, project
    labels = {i + 1: t.key for i, t in enumerate(tracker.tracks)}
    ims = []
    for cam in ("front", "wrist"):
        rgb = p0.get("rgb" if cam == "front" else "wrist")
        E = p0.get("extrinsic" if cam == "front" else "wrist_extrinsic")
        if rgb is None or E is None:
            continue
        K = p0.get("intrinsics" if cam == "front" else "wrist_intrinsics")
        K = K_DEFAULT if K is None or np.asarray(K).shape != (3, 3) else np.asarray(K, dtype=float)
        im = Image.fromarray(np.asarray(rgb)).resize((rgb.shape[1] * 3, rgb.shape[0] * 3), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        for i, t in enumerate(tracker.tracks):
            u, v = project(np.array([t.pos[0], t.pos[1], 0.073]), np.asarray(E, float), K) * 3
            if not (0 <= u < im.width and 0 <= v < im.height):
                continue
            lab = str(i + 1)
            dr.rectangle([u - 2, v - 12, u + 7 * len(lab) + 2, v + 2], fill=(0, 0, 0))
            dr.text((u, v - 12), lab, fill=(255, 255, 0))
        ims.append(im)
    if not ims:
        return labels
    out = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims)))
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width
    out.save(path)
    return labels


def rebuild_targets(d, vid, p0, tracker, instruction, skill, log, missing):
    """One model call: which numbered containers to lift, in instruction order, from the video contact sheet and the
    numbered first control frame. Returns (list of tracker keys or None, usage)."""
    import vus_compile
    d = Path(d)
    if not tracker.tracks:
        return None, None
    sheet = video_sheet(vid)
    imgs = []
    if sheet is not None:
        sheet.save(d / "rebuild_video.png")
        imgs.append(d / "rebuild_video.png")
    labels = numbered_sheet(p0, tracker, d / "rebuild_containers.png")
    if (d / "rebuild_containers.png").exists():
        imgs.append(d / "rebuild_containers.png")
    if not imgs:
        return None, None
    text = (f"Instruction: {instruction}\n\nContainers at the start of control (numbers drawn in "
            f"rebuild_containers.png): {', '.join(str(k) for k in labels)}.\nThe video evidence could not settle: "
            f"{missing}.\n")
    ans, usage = vus_compile.model_call(d, (Path(skill) / "rebuild_prompt.md").read_text(), text, imgs,
                                        Path(skill) / "rebuild.schema.json", "rebuild", retries=1)
    if "error" in ans:
        log(f"rebuild: no answer ({str(ans)[:160]})")
        return None, usage
    keys = [labels[n] for n in ans.get("containers", []) if n in labels]
    log(f"rebuild: containers {ans.get('containers')} -> keys {keys} | notes {str(ans.get('notes', ''))[:160]}")
    return keys or None, usage


def resolve(d, vid, p0, instruction, cubes, tracker, compiled, skill, log, fallbacks):
    """Ordered tracker keys and colour words of the containers to lift (see the module docstring).

    Args:
        cubes: Inventory objects (all, bound or not); compiled: the compile answer or None (failed).
        fallbacks: list to which every fallback taken is appended.
    Returns (keys, colours); empty lists when nothing could be resolved.
    """
    import vus_compile
    col = {c["id"]: c["colour"] for c in cubes}
    by_id = {c["id"]: c for c in cubes}
    steps = vus_compile.instruction_steps(instruction)
    if compiled is not None and compiled.get("targets"):
        ids = [i for i in compiled["targets"] if i in by_id]
        if len(ids) != len(compiled["targets"]):
            fallbacks.append({"kind": "compile ids not in the inventory", "detail": str(compiled["targets"])})
    else:
        ids = [i for _, _, l in mechanical_partial(instruction, cubes) for i in l]
        fallbacks.append({"kind": "mechanical targets", "detail": str(ids)})
    keys, colours, taken, missing = [], [], set(), []
    for i in ids:
        k = i if i in tracker.by_key else None
        if k is None:
            k = relaxed_bind(tracker, by_id[i], taken | set(keys))
            fallbacks.append({"kind": "relaxed bind", "detail": f"object {i} -> {k}"})
        if k is None:
            missing.append(f"object {i} ({col.get(i)}) has no container")
            continue
        keys.append(k)
        colours.append(col.get(i, ""))
    # without a model compile: steps of the instruction whose colour no target has (no inventory object of that
    # colour name); a model compile that bound every target is trusted (it saw the object tiles)
    if compiled is None or not compiled.get("targets"):
        for colour, every in steps:
            if not any(vus_compile._same(c, colour) for c in colours):
                missing.append(f"no container found for the step '{'all ' if every else ''}{colour}'")
    else:
        # a step whose colour no inventory object has: the model substituted another colour (stress test, wide
        # pillars: "No blue cube is present, so object 2 (purple) is chosen") -> the cube was not seen by the
        # evidence tool; the rebuild sees the video itself
        for colour, every in steps:
            if not any(vus_compile._same(c["colour"], colour) for c in cubes):
                missing.append(f"no inventory object is {colour} (step '{'all ' if every else ''}{colour}')")
    # an "all containers hiding X cubes" step has no stated count: if some containers came down where no camera saw
    # the table before (a cube may be hidden under them), the inventory may have missed an X cube (stress test,
    # moved pillars / cropped video: one of two blue cubes unseen, the step got one container)
    unseen = [t.key for t in tracker.tracks if str(t.key).startswith("unseen")]
    if any(every for _, every in steps) and unseen and not missing:
        missing.append(f"{len(unseen)} container(s) came down where no camera saw the table before; an 'all' step "
                       f"may include them")
    if missing or not keys:
        fallbacks.append({"kind": "rebuild (model, contact sheet)", "detail": "; ".join(missing) or "no targets"})
        try:
            rk, _ = rebuild_targets(d, vid, p0, tracker, instruction, skill, log, "; ".join(missing) or "no targets")
        except Exception as exc:
            log(f"rebuild failed: {exc!r}")
            rk = None
        if rk:
            words = [w for w, _ in steps]
            # colour words for the stage prompts: the inventory colour if the key is a cube id, else the step words
            colours = []
            for j, k in enumerate(rk):
                colours.append(col.get(k) if isinstance(k, int) and k in col else (words[min(j, len(words) - 1)] if words else ""))
            keys = rk
    return keys, colours
