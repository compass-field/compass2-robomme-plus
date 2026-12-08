#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus VideoUnmaskSwap episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. read the conditioning video (frames(): front and wrist RGB-D of every frame), write the layout dump
  3. evidence tool tools/videounmaskswap/plus_video.py: cube inventory before the drop (front + wrist), container
     tracker (tasks/plus_containers.py) over the whole video; inventory sheet, final-track sheet
  4. compile (tools/videounmaskswap/vus_compile.py): one model call maps the instruction to inventory numbers
     (skills/sim/robomme/videounmaskswap/plus); a second call only if the colour-name cross-check disagrees
  5. the frozen policy under tasks/videounmaskswap_plus.VideoUnmaskSwapPlusField (runtime.run_episode) until the
     episode ends; the same tracker keeps following the containers every step (they still move at the start of
     the execution); premise checks without model calls; a target whose identity is merged gets one model rebuild
     (contact sheet of the frames around the merge, skills/.../videounmaskswap/plus/rebuild)

Variants (COMPASS_VUS_VARIANT or run_plus_episode(variant=...)):
  plus  (default, the delivered method) as above
  c1    the Compass1 skill unchanged (video_tracks.py on the front video, skills/.../videounmaskswap compile with
        crosscheck.py, tasks/videounmask.VideoUnmaskField); baseline only

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_vus.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, packet_frames.json, dump/ep0/ (layout dump, inventory, tracks, compile
inputs/outputs), record.json (run record, timing, model calls), log.txt, premise_trace.jsonl (plus) and episode.mp4
(front | wrist, every control step) unless --no-video; with --full-video also full_episode.mp4 (conditioning video
with a red border, then the execution).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools" / "videounmaskswap"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, _frame_list, describe_packet, front_wrist, parse_packet, write_layout_dump  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL_C1 = SKILLS / "videounmaskswap"
SKILL = SKILLS / "videounmaskswap" / "plus"
ASK_CALLS = 4           # look-and-answer calls per episode (shared answer_sheet; ~15k input tokens, 13-100 s each)
ASK_SECONDS = 360       # wall time for them per episode (the simulator does not step while the robot waits)
TASK = "VideoUnmaskSwap"
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")


def fetch_video(sim, log=print, batch=64, limit=100000):
    """Read every conditioning-video frame; keep what the tools need (depths as float32 millimetres)."""
    frames, raw_first, start = [], None, 0
    keep = ("rgb", "wrist", "depth", "wrist_depth", "extrinsic", "wrist_extrinsic", "intrinsics", "wrist_intrinsics",
            "eef", "finger", "joints")
    while start < limit:
        try:
            res = sim.frames(start, batch)
        except Exception as exc:
            if start == 0:
                log(f"frames(0, {batch}) failed: {exc!r}")
            break
        if raw_first is None:
            raw_first = res
        lst = _frame_list(res)
        if not lst:
            break
        for k, pk in enumerate(lst):
            p = parse_packet(pk)
            f = {key: p.get(key) for key in keep}
            for key in ("depth", "wrist_depth"):
                if f[key] is not None:
                    f[key] = np.asarray(f[key], dtype=np.float32)
            f["src_index"] = start + k
            frames.append(f)
        start += len(lst)
        if len(lst) < batch:
            break
    return frames, raw_first


def _args(skill: Path, dump_root: Path, extra: dict, retries=None):
    return argparse.Namespace(
        skill=skill.resolve(), resets=dump_root.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort="medium", extra_images=extra["extra_images"], extra_text=list(extra["extra_text"]),
        timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)),
        retries=int(os.environ.get("COMPILE_RETRIES", 3)) if retries is None else retries,
        backoff=float(os.environ.get("COMPILE_BACKOFF", 20)))


def compile_c1(dump_root: Path, log):
    """Compass1 compile: video_tracks.py, one model call, crosscheck.py, a second call on a dispute."""
    import subprocess
    import compile_codex
    import crosscheck
    d = dump_root / "ep0"
    t = time.time()
    p = subprocess.run([sys.executable, str(HERE / "video_tracks.py"), str(d)], capture_output=True, text=True, cwd=str(HERE))
    log(f"tracker (c1): {time.time() - t:.1f} s; {(p.stdout + p.stderr)[-300:]!r}")
    extra = json.loads((SKILL_C1 / "compile.json").read_text())
    args = _args(SKILL_C1, dump_root, extra)
    t = time.time()
    _, goal, out, u1 = compile_codex.compile_one(args, 0)
    usage = [u1]
    if "error" in out:
        raise RuntimeError(f"no model decision: {out}")
    reg = {r["id"]: r for r in json.loads((d / "regions.json").read_text())}
    issues = crosscheck.check(out, reg, goal, d)
    crosscheck.report(d, 0, issues, out)
    final = out
    if issues:
        (d / "compiled.json").replace(d / "compiled_first.json")
        args.extra_text = list(args.extra_text) + ["disagreement.txt"]
        _, _, final, u2 = compile_codex.compile_one(args, 0)
        usage.append(u2)
        if "error" in final:
            raise RuntimeError(f"no model decision on the second call: {final}")
    log(f"compile (c1): {time.time() - t:.1f} s: targets {out.get('targets')}"
        + (f" -> second {final.get('targets')} (issues {issues})" if issues else "") + f" | notes {final.get('notes', '')[:140]}")
    c = dict(final, crosscheck={"issues": issues, "usage": usage, "first": out})
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    return c


def track_sheet(frames, last, tracker, cubes, path):
    """Front | wrist of the first control frame with every container's tracked inventory number (or E for an empty
    container) drawn on it; a merged identity is drawn as a?b."""
    from PIL import Image, ImageDraw
    from perception import K_DEFAULT, project
    ims = []
    for cam in ("front", "wrist"):
        rgb = last.get("rgb" if cam == "front" else "wrist")
        E = last.get("extrinsic" if cam == "front" else "wrist_extrinsic")
        if rgb is None or E is None:
            continue
        K = last.get("intrinsics" if cam == "front" else "wrist_intrinsics")
        K = K_DEFAULT if K is None else np.asarray(K, dtype=float)
        im = Image.fromarray(rgb).resize((rgb.shape[1] * 3, rgb.shape[0] * 3), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        for t in tracker.tracks:
            u, v = project(np.array([t.pos[0], t.pos[1], 0.073]), np.asarray(E, float), K) * 3
            lab = "?".join(sorted(str(x) if not str(x).startswith("empty") else "E" for x in t.ident))
            dr.rectangle([u - 2, v - 12, u + 7 * len(lab) + 2, v + 2], fill=(0, 0, 0))
            dr.text((u, v - 12), lab, fill=(255, 255, 0) if len(t.ident) == 1 else (255, 80, 80))
        ims.append(im)
    out = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims)))
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width
    out.save(path)


def make_resolve(out: Path, video, snaps, cubes, log, calls):
    """Model rebuild of a merged target identity: one call on a contact sheet of the frames around the merge, with
    the candidate containers lettered at their tracked positions in every frame.

    Returns callable(field, key, candidate keys) -> chosen candidate key or None.
    """
    from PIL import Image, ImageDraw
    from perception import K_DEFAULT, project
    import vus_compile
    col = {c["id"]: c["colour"] for c in cubes}

    def draw(rgb, E, K, pos, letters, scale=1.5):
        im = Image.fromarray(rgb).resize((int(rgb.shape[1] * scale), int(rgb.shape[0] * scale)), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        for key, L in letters.items():
            if key not in pos:
                continue
            u, v = project(np.array([pos[key][0], pos[key][1], 0.073]), np.asarray(E, float), K) * scale
            dr.rectangle([u - 2, v - 14, u + 10, v], fill=(0, 0, 0))
            dr.text((u, v - 13), L, fill=(255, 255, 0))
        return im

    def resolve(field, key, cands):
        k = len([c for c in calls if c.get("kind") == "rebuild"]) + 1
        d = out / f"rebuild{k}"
        d.mkdir(parents=True, exist_ok=True)
        tr = field.tracker
        merges = [m for m in tr.merges if str(key) in m[1]]
        m_step = merges[0][0] if merges else None
        letters = {c: "ABCDEFGH"[i] for i, c in enumerate(cands)}
        # frames: from the video (step = index - len(video)) and the field's kept execution frames
        n = len(video)
        pool = [(t - n, video[t], s) for t, s in snaps]
        pool += [(s, f, snap) for s, f, snap in field.kept]
        lo = (m_step if m_step is not None else pool[-1][0]) - 60
        sel = [p for p in pool if p[0] >= lo]
        if len(sel) > 16:
            sel = [sel[i] for i in np.linspace(0, len(sel) - 1, 16).round().astype(int)]
        tiles = []
        for step, f, snap in sel:
            pos = {}
            for kk, v in snap.items():
                for c in cands:
                    if str(c) == kk:
                        pos[c] = v[:2]
            parts = []
            for cam in ("front", "wrist"):
                rgb = f.get("rgb" if cam == "front" else "wrist")
                E = f.get("extrinsic" if cam == "front" else "wrist_extrinsic")
                if cam == "front" and E is None:
                    E = field._last_E
                if rgb is None or E is None:
                    continue
                K = f.get("intrinsics" if cam == "front" else "wrist_intrinsics")
                K = K_DEFAULT if K is None else np.asarray(K, dtype=float)
                parts.append(draw(rgb, E, K, pos, letters))
            im = Image.new("RGB", (sum(p.width for p in parts), parts[0].height))
            x = 0
            for p in parts:
                im.paste(p, (x, 0))
                x += p.width
            ImageDraw.Draw(im).text((4, 4), f"step {step}", fill=(255, 255, 0))
            tiles.append(im)
        cols = 2
        W, H = max(t.width for t in tiles), tiles[0].height
        sheet = Image.new("RGB", (cols * W, ((len(tiles) + cols - 1) // cols) * H))
        for i, im in enumerate(tiles):
            sheet.paste(im, ((i % cols) * W, (i // cols) * H))
        sheet.save(d / "sheet.png")
        prompt = (SKILL / "rebuild" / "compile_prompt.md").read_text()
        text = (f"The target is the container hiding inventory object {key} ({col.get(key, '?')} cube).\n"
                f"Candidates (letters drawn at the tracked container positions in every frame): "
                + ", ".join(f"{letters[c]} = track of {c} ({col.get(c, 'empty')})" for c in cands) + "\n"
                f"The tracking tool lost certainty at step {m_step} (negative steps are video frames; step 0 is the "
                f"first control step). The tool's most likely answer is {letters[cands[0]] if cands else '?'}.\n")
        t0 = time.time()
        ans, usage = vus_compile.model_call(d, prompt, text, [d / "sheet.png"], SKILL / "rebuild" / "compiled.schema.json", "rebuild")
        calls.append({"kind": "rebuild", "key": str(key), "wall_s": round(time.time() - t0, 1), "answer": ans, "usage": usage})
        log(f"model rebuild {k} for target {key}: {time.time() - t0:.1f} s: {ans}")
        if "error" in ans or not ans.get("confident", False):
            return None
        inv = {v: c for c, v in letters.items()}
        return inv.get(str(ans.get("letter", "")).strip().upper())
    return resolve


def make_ask(sheet, video, cubes, t_inv, log, calls):
    """Look-and-answer check of one target during control (tools/videounmaskswap/vus_ask.py over the shared
    answer_sheet). Key frames (front camera, fixed): the cubes before the drop with the target cube marked T, and
    the last kept frames in which the tracker still saw the target's track (marked T); the current frame with every
    container numbered. The tracker leads: its container is the hint, and the model's answer replaces it only when
    it is confident enough for the case (kind "lost": medium or high, the tracker has no seen track; "verify": high).

    Returns callable(field, key, reason, o, kind) -> (xy or None, record)."""
    import vus_ask
    col = {c["id"]: c["colour"] for c in cubes}
    cxy = {c["id"]: c["xy"] for c in cubes}

    def fn(field, key, reason, o, kind="lost"):
        cur = vus_ask.as_frame(o)
        tcp = np.asarray(o.p, float) if getattr(o, "p", None) is not None else None
        dets = vus_ask.numbered(cur, field.occluders, tcp=tcp)
        if not dets or cur.get("rgb") is None:
            return None, {"why": "no container top or no front image now"}
        keys = []
        if t_inv is not None and key in cxy and video:
            keys.append((f"video frame {t_inv}: the cubes before the containers came down; T = the target cube",
                         vus_ask.mark_front(video[t_inv], [("T", cxy[key])], z=0.035)))
        seen = [(s, f, snap) for s, f, snap in field.kept if str(key) in snap and snap[str(key)][2] == 0]
        for s, f, snap in seen[-2:]:
            if f.get("rgb") is not None:
                keys.append((f"robot step {s}: T = where the tracker saw the target's container",
                             vus_ask.mark_front(f, [("T", snap[str(key)][:2])])))
        tpos = field.tracker.pos(key)
        dd = [float(np.linalg.norm(p - tpos)) for p in dets]
        j = int(np.argmin(dd))
        mine = j + 1 if dd[j] < 0.04 else None
        hint = (f"the tracker's container is number {mine}" if mine else
                f"the tracker has lost it; it was last near ({tpos[0]:+.3f}, {tpos[1]:+.3f}), nearest number {j + 1}")
        q = (f"Which numbered container hides the {col.get(key, '?')} cube that the instruction needs "
             f"({field.instruction!r})? Why the robot asks: {reason}.")
        ans = vus_ask.ask(sheet, kind, q, cur, dets, keys, hint, log, calls, n_answers=1)
        rec = {"ok": ans.ok, "ids": ans.ids, "confidence": ans.confidence, "hint": mine}
        if not ans.ok or not ans.ids:
            return None, rec
        conf = str(ans.confidence).lower()
        need = ("high",) if kind == "verify" else ("medium", "high")
        if ans.ids[0] != mine and conf not in need:
            rec["used"] = "tracker (model not confident enough to override)"
            return (dets[mine - 1] if mine else None), rec
        rec["used"] = "model" if ans.ids[0] != mine else "agree"
        return dets[ans.ids[0] - 1], rec
    return fn


def video_answer(sheet, vid, p0, instr, t0, cubes, occ, log, calls):
    """Targets when the tracker cannot carry the identities (no drop or inventory found, no tracker start, no
    target bound). The model looks at front key frames (the cubes before the drop with their inventory numbers when
    there is an inventory, frames through the video, the last one) and the current frame with every container
    numbered. If it gives no answer, the remembered guess: for each named colour the container now nearest the
    inventory cube of that colour, else the containers nearest the table centre. Never the policy alone.
    Returns (dets, numbers, how) or (None, why, None)."""
    import vus_ask
    from vus_compile import heuristic_targets, instruction_steps
    cur = vus_ask.as_frame(p0)
    tcp = None if p0.get("eef") is None else np.asarray(p0["eef"], float)[:3]
    dets = vus_ask.numbered(cur, occ, tcp=tcp)
    if not dets:
        return None, "no container top in the current frame", None
    n = len(vid)
    keys = []
    if n:
        pre = max(0, (t0 or 20) - 2)
        keys.append((f"video frame {pre}: the cubes before the containers came down",
                     vus_ask.mark_front(vid[pre], [(str(c["id"]), c["xy"]) for c in cubes], z=0.035)))
        for t in (int(n * 0.5), n - 1):
            keys.append((f"video frame {t} of {n}", np.asarray(vid[t]["rgb"])))
    steps = instruction_steps(instr)
    k = max(1, len(steps))
    q = (f"Instruction: {instr!r}. Which numbered containers now hide the cubes the instruction names, in pick "
         f"order ({len(steps) or 'several'} step(s); an 'all containers hiding X cubes' step lists every such "
         "container)?")
    ans = vus_ask.ask(sheet, "video", q, cur, dets, keys, "none: the tracker could not follow the containers", log,
                      calls)
    if ans.ok and ans.ids:
        return dets, list(ans.ids), f"model ({ans.confidence})"
    # remembered guess
    nums = []
    h, _ = heuristic_targets(instr, cubes) if cubes else (None, "")
    cxy = {c["id"]: np.asarray(c["xy"][:2], float) for c in cubes}
    for cid in h or []:
        if cid in cxy:
            j = int(np.argmin([np.linalg.norm(p - cxy[cid]) for p in dets])) + 1
            if j not in nums:
                nums.append(j)
    if not nums:
        order = np.argsort([np.linalg.norm(p - np.array([-0.05, 0.0])) for p in dets])
        nums = [int(x) + 1 for x in order[:k]]
    return dets, nums, f"remembered guess (no model answer: {ans.reason[:120]})"


def step_colours(instr, n):
    """Colour word of each of n picks from the instruction steps (extra picks go to the first "all" step)."""
    from vus_compile import instruction_steps
    steps = instruction_steps(instr)
    if not steps:
        return [""] * n
    extra = max(0, n - len(steps))
    out = []
    for w, every in steps:
        k = 1 + (extra if every else 0)
        if every:
            extra = 0
        out += [w] * k
    out = (out + [steps[-1][0]] * n)[:n]
    return out


def evidence_checks(instr, cubes, tracker, words_same):
    """Common-sense checks of the evidence before compile (no model call). Returns a list of failed checks; a
    failed check marks the evidence uncertain (told to the compile model; recorded as a trigger)."""
    from vus_compile import instruction_steps
    bad = []
    for colour, every in instruction_steps(instr):
        if not any(words_same(c["colour"], colour) for c in cubes):
            bad.append(f"the instruction names {colour} but no inventory object has that colour name")
    n_cont = sum(1 for t in tracker.tracks if t.seen > 0) if tracker is not None else None
    if n_cont is not None and len(cubes) > n_cont:
        bad.append(f"{len(cubes)} objects in the inventory but only {n_cont} containers seen after the drop "
                   "(an object may be clutter or a fragment)")
    one = [c["id"] for c in cubes if c.get("nframes", 2) < 2]
    if one:
        bad.append(f"objects {one} were seen in only one frame")
    areas = [c.get("area", 0) for c in cubes if c.get("area")]
    if areas:
        med = float(np.median(areas))
        odd = [c["id"] for c in cubes if c.get("area") and (c["area"] > 2.5 * med or c["area"] < 0.15 * med)]
        if odd:
            bad.append(f"objects {odd} have a footprint far from the others' (median {med * 1e4:.1f} cm^2)")
    if tracker is not None:
        never = [str(t.key) for t in tracker.tracks if not str(t.key).startswith("empty") and t.seen == 0]
        if never:
            bad.append(f"the containers of objects {never} were never seen after the drop")
    return bad


def fallback(fallbacks, log, stage, kind, why=None):
    """Record one degradation step (the runner never raises out of an episode)."""
    fallbacks.append({"stage": stage, "kind": kind, "why": None if why is None else (why if isinstance(why, str) else repr(why))})
    log(f"fallback [{stage}]: {kind}" + (f" ({fallbacks[-1]['why']})" if why is not None else ""))


def run_guarded(ep, task, max_steps, log, fallbacks, restarts=3):
    """runtime.run_episode until the episode ends or the step limit; an error inside the control loop (outside the
    field, which SafeField guards) restarts the loop with the policy alone, at most `restarts` times."""
    from runtime import run_episode
    from tasks.safe_field import GuardField as SafeField
    res = None
    for k in range(restarts + 1):
        if ep.terminal or ep.steps >= max_steps:
            break
        try:
            r = run_episode(ep, task, mode="field", max_steps=max_steps, log=log)
        except Exception as exc:                  # noqa: BLE001
            fallback(fallbacks, log, "control loop", f"restart {k + 1} with the policy alone at step {ep.steps}", exc)
            log(traceback.format_exc())
            if ep.terminal or ep.steps >= max_steps:
                break
            task = SafeField(None, ep.instruction, log, why=f"control loop error {exc!r}")
            continue
        if res is None:
            res = r
        else:
            res.update(status=r["status"], steps=r["steps"])
            res.setdefault("restarts", []).append({k: r[k] for k in ("counts", "events", "wall_s") if k in r})
        break
    if res is None:
        res = {"status": ep.status, "steps": ep.steps, "counts": {}, "events": [], "ledger": None}
    return res


def prepare_plus(vid, p0, ep, d, regions, out, log, calls, fallbacks, opts, rec):
    """Evidence, compile and binding with a degradation ladder; returns (task field wrapped in SafeField, compiled).

    Ladder per failing step: tracker start -> forced start (plus_video.force_start); compile -> colour heuristic
    (vus_compile.heuristic_targets); targets not bound -> the policy alone with the task instruction. Identities that
    become ambiguous during control go to the model rebuild (contact sheet), then the most likely track, then the
    policy (tasks/videounmaskswap_plus.py)."""
    import plus_video as pv
    import vus_compile
    from tasks.safe_field import GuardField as SafeField
    instr = ep.instruction
    policy = lambda why: (SafeField(None, instr, log, why=why), {"targets": [], "notes": why, "fallback": "policy"})  # noqa: E731
    t = time.time()
    t0, cubes, tracker, snaps = None, [], None, []
    occ = []
    rec["triggers"] = trig = []
    no_ask = bool((opts or {}).get("no_ask"))     # ablation: no look-and-answer calls (remembered guesses only)
    sheet = None
    if not no_ask:
        try:
            from tasks.answer_sheet import AnswerSheet
            sheet = AnswerSheet(max_calls=ASK_CALLS, max_seconds=ASK_SECONDS, timeout=120, cache_dir=out / "looks",
                                log=log)
            rec["_sheet"] = sheet
        except Exception as exc:                  # noqa: BLE001
            fallback(fallbacks, log, "answer sheet", "none", exc)

    def build(tracker, keys, colours, cubes_ask, t_inv, resolve):
        from tasks.videounmaskswap_plus import VideoUnmaskSwapPlusField
        o = json.loads((SKILL / "opts.json").read_text())
        o.update(opts or {})
        o.pop("no_ask", None)
        tracef = (out / "premise_trace.jsonl").open("a")
        rec["_tracef"] = tracef

        def trace(dct):
            tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
        field = VideoUnmaskSwapPlusField(tracker, keys, colours, instr, home=ep.obs.p, front_regions=regions,
                                         step_limit=ep.step_limit, log=log, trace=trace, resolve=resolve,
                                         ask=None if sheet is None else make_ask(sheet, vid, cubes_ask, t_inv, log, calls), **o)
        field._last_E = p0["extrinsic"]
        return field

    def by_model(why):
        """A memory decision the tracker cannot carry: look-and-answer on video key frames, else the remembered
        guess (video_answer); the policy alone only when no container is found at all."""
        trig.append({"trigger": "no tracked identities", "why": why})
        fallback(fallbacks, log, "memory", "look-and-answer on video key frames" if sheet else "remembered guess", why)
        try:
            class _NoSheet:
                def ask(self, *a, **k):
                    from tasks.answer_sheet import Answer
                    return Answer(False, reason="no_ask")
            dets, nums, how = video_answer(sheet or _NoSheet(), vid, p0, instr, t0, cubes, occ, log, calls)
        except Exception as exc:                  # noqa: BLE001
            log(traceback.format_exc())
            dets, nums, how = None, repr(exc), None
        if dets is None:
            fallback(fallbacks, log, "memory", "policy alone", nums)
            return policy(f"{why}; look-and-answer: {nums}")
        try:
            import plus_video as pv2
            tr = pv2.VusTracker({i + 1: p for i, p in enumerate(dets)})
            tr.forced_start = False
            tr.started, tr.start_step = True, 0
            for tt in tr.tracks:
                tt.seen, tt.last_seen = 1, 0
                tt.hist.append((0, tt.pos.copy()))
            cols = step_colours(instr, len(nums))
            field = build(tr, list(nums), cols, [], None, None)
        except Exception as exc:                  # noqa: BLE001
            log(traceback.format_exc())
            fallback(fallbacks, log, "memory", "policy alone", exc)
            return policy(f"{why}; field from the model answer failed: {exc!r}")
        log(f"targets ({how}): containers {nums} of the control-start frame; colours {cols}")
        trig[-1]["how"] = how
        return SafeField(field, instr, log), {"targets": list(nums), "notes": why, "fallback": how}

    if not vid:
        fallback(fallbacks, log, "evidence", "no video frames", "nothing to remember")
        return by_model("no video frames")
    try:
        from tasks.videounmaskswap_plus import pillars
        occ = [(c, r) for c, r, _ in pillars(regions)]
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "pillar", "none", exc)
        occ = []
    try:
        vocc = pv.standing(vid, occ)
        if len(vocc) < len(occ):
            fallback(fallbacks, log, "pillar", "ignored in the video", f"{len(occ) - len(vocc)} tall object(s) of the "
                     "first control frame not standing there at the start of the video")
        occ = vocc
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "pillar", "none in the video", exc)
        occ = []
    t0 = None
    try:
        t0 = pv.drop_frame(vid, exclude=occ)
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "drop", "none", exc)
    if t0 is None or t0 < 3:
        fallback(fallbacks, log, "drop", "no drop found", f"first container top faces at frame {t0}: no cubes seen before")
        return by_model(f"no container drop after visible cubes (first top faces at {t0})")
    inv_idx = list(range(1, t0 - 1, 3)) or [t0 - 1]
    inv_ex = [(c, max(0.02, r - 0.02)) for c, r in occ]
    cubes, hsv = [], None
    try:
        cubes = pv.geo_inventory(vid, inv_idx, exclude=inv_ex)      # geometry first (shared plus_geo)
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "inventory", "geometry failed", exc)
    try:
        hsv = pv.inventory(vid, inv_idx, exclude=inv_ex)            # colour segmentation, a cross-check only
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "inventory", "colour cross-check failed", exc)
    if not cubes and hsv:
        fallback(fallbacks, log, "inventory", "colour segmentation", "geometry found no cube")
        cubes = hsv
    elif cubes:
        geo = cubes
        cubes, only = pv.merge_inventory(geo, hsv or [])
        if only or (hsv is not None and len(hsv) != len(geo)):
            rec["inventory_disagreement"] = {"geo": [(c["colour"], c["xy"]) for c in geo],
                                             "colour": [(c["colour"], c["xy"]) for c in hsv or []],
                                             "colour_only": [(c["colour"], c["xy"]) for c in only]}
    if not cubes:
        fallback(fallbacks, log, "inventory", "empty", "no cube seen before the drop")
        return by_model("no cube seen before the drop")
    try:
        pv.covered(vid, cubes, t0)
        keep = [c for c in cubes if c.get("covered", True)]
        # self-check: an object the instruction needs is never dropped as uncovered when no kept object has its
        # colour (the cover test can be wrong; the containers and the model sort it out later)
        named = [w for w, _ in vus_compile.instruction_steps(instr)]
        need = [c for c in cubes if not c.get("covered", True) and any(vus_compile._same(c["colour"], w) for w in named)
                and not any(vus_compile._same(k["colour"], c["colour"]) for k in keep)]
        if need:
            fallback(fallbacks, log, "inventory", "uncovered objects kept (named colour)",
                     [(c["id"], c["colour"], c["xy"]) for c in need])
            trig.append({"trigger": "evidence check failed", "checks": [f"cover test dropped the only {c['colour']} object"
                                                                        for c in need]})
            keep = [c for c in cubes if c.get("covered", True) or c in need]
        if keep and len(keep) < len(cubes):
            fallback(fallbacks, log, "inventory", "uncovered objects dropped",
                     [(c["id"], c["colour"], c["xy"]) for c in cubes if not c.get("covered", True)])
            keep.sort(key=lambda c: (c["xy"][0], c["xy"][1]))
            for i, c in enumerate(keep):
                c["id"] = i + 1
            cubes = keep
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "inventory", "cover check skipped", exc)
    for what, fn in (("inventory files", lambda: ((d / "inventory.json").write_text(json.dumps(cubes, indent=1)),
                                                  (d / "inventory.txt").write_text(pv.describe_inventory(cubes) + "\n"),
                                                  pv.inventory_sheet(vid, max(0, t0 - 2), cubes).save(d / "inventory.png"))),):
        try:
            fn()
        except Exception as exc:                  # noqa: BLE001
            fallback(fallbacks, log, what, "not written", exc)
    try:
        tracker, snaps = pv.track_video(vid, cubes, start=max(0, t0 - 3), keep_every=5)
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "video tracking", "failed", exc)
        return by_model(f"video tracking failed: {exc!r}")
    if getattr(tracker, "forced_start", False):
        fallback(fallbacks, log, "video tracking", "forced tracker start (heuristic)", tracker.events[-1] if tracker.events else None)
    try:
        track_sheet(vid, p0, tracker, cubes, d / "tracks_final.png")
        (d / "video_tracks.json").write_text(json.dumps(tracker.summary(), indent=1, default=str))
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "track files", "not written", exc)
    log(f"evidence: {time.time() - t:.1f} s; drop at frame {t0}; {len(cubes)} cubes "
        f"{[(c['id'], c['colour']) for c in cubes]}; tracker started {tracker.started} at {tracker.start_step}, "
        f"{len(tracker.tracks)} tracks, {len(tracker.merges)} identity merges {tracker.merges[:6]}; unseen at the end "
        f"{ {str(tt.key): tt.miss for tt in tracker.tracks if tt.miss} }")
    if not tracker.started:
        fallback(fallbacks, log, "video tracking", "not started", "the container tracker did not start")
        return by_model("the container tracker did not start in the video")
    checks = []
    try:
        checks = evidence_checks(instr, cubes, tracker, vus_compile._same)
        dis = rec.get("inventory_disagreement")
        if dis:
            checks.append(f"geometry finds {len(dis['geo'])} objects before the drop, colour segmentation "
                          f"{len(dis['colour'])}: {dis['colour']}")
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "evidence checks", "skipped", exc)
    extra_images, inv_text = [], None
    if checks:
        trig.append({"trigger": "evidence check failed", "checks": checks})
        log(f"evidence checks failed: {checks}")
        try:
            import vus_ask
            ta = max(0, min(t0 - 2, (t0 - 1) // 2 + 1))
            tiles = [vus_ask.draw(vid[ta], [], scale=2, caption=f"video frame {ta} (cubes, raw)"),
                     vus_ask.draw(vid[max(0, t0 - 1)], [], scale=2, caption=f"video frame {max(0, t0 - 1)} (cubes, raw)")]
            vus_ask.sheet(tiles, cols=1).save(d / "inventory_raw.png")
            extra_images = [d / "inventory_raw.png"]
        except Exception as exc:                  # noqa: BLE001
            fallback(fallbacks, log, "evidence checks", "no raw frames", exc)
        inv_text = (pv.describe_inventory(cubes) + "\n\nEvidence checks that FAILED (the inventory may miss an object or "
                    "contain clutter; look at the images yourself; inventory_raw.png shows two raw frames before the "
                    "drop):\n" + "".join(f"- {c}\n" for c in checks))
    compiled = None
    try:
        compiled = vus_compile.compile_vus(d, instr, cubes, SKILL, log, inventory_text=inv_text,
                                           extra_images=extra_images)
        rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "compile", "colour heuristic", exc)
    keys = [k for k in (compiled or {}).get("targets", []) or [] if k in tracker.by_key]
    if compiled is not None and len(keys) < len(compiled.get("targets") or []):
        fallback(fallbacks, log, "binding", "targets dropped", f"{compiled.get('targets')} -> {keys}")
    if not keys:
        h, why = vus_compile.heuristic_targets(instr, cubes)
        keys = [k for k in (h or []) if k in tracker.by_key]
        if compiled is not None:
            fallback(fallbacks, log, "compile", "colour heuristic", f"no usable model targets; heuristic {h} ({why})")
        compiled = dict(compiled or {}, targets=keys, heuristic=why, fallback="heuristic")
        (d / "compiled.json").write_text(json.dumps(compiled, indent=1, default=str))
    if not keys:
        fallback(fallbacks, log, "binding", "no target bound", "no target bound to a container track")
        return by_model("no target bound to a container track")
    col = {c["id"]: c["colour"] for c in cubes}
    words = [w for w, every in vus_compile.instruction_steps(instr) for _ in
             ([0] if not every else [c for c in cubes if vus_compile._same(c["colour"], w)])]
    colours = words if len(words) == len(keys) else [col.get(k, "") for k in keys]
    try:
        field = build(tracker, keys, colours, cubes, max(0, t0 - 2), make_resolve(out, vid, snaps, cubes, log, calls))
    except Exception as exc:                      # noqa: BLE001
        fallback(fallbacks, log, "field", "policy alone", exc)
        log(traceback.format_exc())
        return policy(f"field construction failed: {exc!r}")
    log(f"targets {keys} colours {colours}; occluders {[np.round(c, 3).tolist() for c, _ in field.occluders]}; "
        f"identities ambiguous at the start: { {str(k): [str(t.key) for t in tracker.candidates(k)] for k in keys if tracker.ambiguous(k)} }")
    return SafeField(field, instr, log), compiled


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None,
                     full_video=False):
    """Run one Plus VideoUnmaskSwap episode under COMPASS2 and return its record (also out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (front | wrist).
        opts: Task options added to the skill's opts.json.
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
        variant: "plus" (default) or "c1" (Compass1 baseline); default from COMPASS_VUS_VARIANT.
        full_video: Also save full_episode.mp4 (conditioning video, then the execution).
    """
    variant = variant or os.environ.get("COMPASS_VUS_VARIANT", "plus")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    rec = {"reset_kwargs": reset_kwargs, "t_start": time.time(), "task": TASK, "variant": variant}
    fallbacks = []
    ep = None
    tracef = None
    vid = []
    try:
        if client is None:
            if os.environ.get("ROBOMME_POLICY_REPO"):
                sys.path.insert(0, os.path.join(os.environ["ROBOMME_POLICY_REPO"], "examples", "robomme"))
            from openpi_client import websocket_client_policy as wcp
            client = wcp.MMEVLAWebsocketClientPolicy("127.0.0.1", int(os.environ.get("COMPASS_POLICY_PORT", 8001)))
        if reset_kwargs is not None:
            log(f"reset {reset_kwargs}")
            reply = sim.reset(**reset_kwargs)
        else:
            reply = sim.observe()
        (out / "packet_reset.json").write_text(json.dumps(describe_packet(reply), indent=1))
        p0 = parse_packet(reply)
        log(f"parsed: rgb {None if p0['rgb'] is None else p0['rgb'].shape} depth {None if p0['depth'] is None else p0['depth'].shape} "
            f"wrist depth {None if p0['wrist_depth'] is None else p0['wrist_depth'].shape} goal {p0['goal']!r} "
            f"step_limit {p0['step_limit']} tcp {None if p0['eef'] is None else np.round(p0['eef'][:3], 3).tolist()}")
        log(f"front extrinsic from {p0['extrinsic_source']}: max difference to the RoboMME constant "
            f"{np.abs(p0['extrinsic'] - FRONT_EXTRINSIC).max():.4f}")
        if p0["intrinsics"] is not None and p0["intrinsics"].shape == (3, 3):
            import perception
            perception.K_DEFAULT[:] = p0["intrinsics"]     # in place: every default argument refers to this array
        t = time.time()
        try:
            vid, raw_first = fetch_video(sim, log=log)
            (out / "packet_frames.json").write_text(json.dumps(describe_packet(raw_first), indent=1))
        except Exception as exc:                  # noqa: BLE001
            fallback(fallbacks, log, "video", "no conditioning video", exc)
            vid = []
        log(f"video: {len(vid)} frames in {time.time() - t:.1f} s; wrist depth in video "
            f"{'yes' if vid and vid[0].get('wrist_depth') is not None else 'no'}")
        ep = PlusEpisode(sim, reply, client, video=video)
        rec["instruction"] = ep.instruction
        rec["step_limit"] = ep.step_limit
        dump_root = out / "dump"
        d = dump_root / "ep0"
        try:
            write_layout_dump(d, vid, p0, ep.instruction, task=TASK, extra={"source": "plus_sim", "reset_kwargs": reset_kwargs,
                                                                             "step_limit": ep.step_limit})
            regions = json.loads((d / "regions.json").read_text())
        except Exception as exc:                  # noqa: BLE001
            fallback(fallbacks, log, "layout dump", "no front regions (no pillar)", exc)
            regions = []
        calls = []
        rec["model_calls"] = calls
        rec["fallbacks"] = fallbacks
        if variant == "c1":
            compiled = compile_c1(dump_root, log)
            rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
            from tasks.videounmask import VideoUnmaskField
            o = json.loads((SKILL_C1 / "opts.json").read_text())
            o.update(opts or {})
            task = VideoUnmaskField(compiled, regions, ep.instruction, **o)
        else:
            task, compiled = prepare_plus(vid, p0, ep, d, regions, out, log, calls, fallbacks, opts, rec)
        rec["compiled"] = compiled
        if not full_video:
            vid = []
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start)")
        res = run_guarded(ep, task, min(max_steps, ep.step_limit or max_steps), log, fallbacks)
        rec.update(res)
        rec["final_packet"] = {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                               for k, v in ep.last_packet.items()
                               if k in ("terminated", "truncated", "status", "success", "failure_reason", "error_message")}
        rec["error_messages"] = ep.errors
        log(f"episode ended: status {ep.status} steps {ep.steps} final {rec['final_packet']}")
    except Exception as exc:
        rec.update(status="error", error=repr(exc), traceback=traceback.format_exc())
        log(rec["traceback"])
        if ep is not None and not ep.terminal and variant != "c1":
            # an error before control (or outside the guarded loop): the policy acts alone until the step limit
            fallback(fallbacks, log, "runner", "policy alone with the task instruction", exc)
            try:
                from tasks.safe_field import GuardField as SafeField
                res = run_guarded(ep, SafeField(None, ep.instruction, log, why=f"runner error {exc!r}"),
                                  min(max_steps, ep.step_limit or max_steps), log, fallbacks)
                rec.update(res, status=res.get("status"), error_before_control=rec.pop("error"))
            except Exception as exc2:             # noqa: BLE001
                rec["error_policy_fallback"] = repr(exc2)
    finally:
        rec["t_end"] = time.time()
        sh = rec.pop("_sheet", None)
        if sh is not None:
            try:
                rec["ask_stats"] = sh.stats()
            except Exception as exc:              # noqa: BLE001
                rec["ask_stats"] = repr(exc)
        tf = rec.pop("_tracef", None) or tracef
        (out / "record.json").write_text(json.dumps(rec, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        if tf is not None:
            tf.close()
        if ep is not None and video and ep.frames:
            try:
                from runtime import save_video
                save_video(ep.frames, out / "episode.mp4")
                if full_video and vid:
                    red = [np.pad(front_wrist(f["rgb"], f["wrist"])[4:-4, 4:-4], ((4, 4), (4, 4), (0, 0)), constant_values=0)
                           for f in vid]
                    for r in red:
                        r[:4], r[-4:], r[:, :4], r[:, -4:] = (255, 0, 0), (255, 0, 0), (255, 0, 0), (255, 0, 0)
                    save_video(red + ep.frames, out / "full_episode.mp4")
            except Exception as exc:
                log(f"video not written: {exc!r}")
        if ep is not None:
            ep.close()
        logf.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--episode", type=int)
    ap.add_argument("--revision", help="code revision passed to reset (required unless --no-reset)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-reset", action="store_true", help="the caller has reset the episode already")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--opts", default="{}", help="JSON task options added to the skill's opts.json")
    args = ap.parse_args()
    tools = os.environ.get("PLUS_SIM_TOOLS")
    if tools:
        sys.path.insert(0, tools)
    from plus_sim import PlusSim
    sim = PlusSim()
    kw = None
    if not args.no_reset:
        kw = {"policy_revision": args.revision}
        if args.seed is not None:
            kw["seed"] = args.seed
        if args.episode is not None:
            kw["episode"] = args.episode
    rec = run_plus_episode(sim, args.out, reset_kwargs=kw, video=not args.no_video, opts=json.loads(args.opts),
                           variant=args.variant, full_video=not args.no_video)
    print(json.dumps({k: rec.get(k) for k in ("status", "steps", "counts", "compile_calls", "error")}, default=str))
    led = rec.get("ledger") or {}
    print(json.dumps({k: led.get(k) for k in ("picks", "premise")}, default=str))


if __name__ == "__main__":
    main()
