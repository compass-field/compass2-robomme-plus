#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus VideoRepick episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. read the conditioning video (frames(): front and wrist RGB-D of every frame), write the layout dump
  3. evidence tool tools/videorepick/plus_vr_video.py: button and pillar from the grey structures, the object tracker
     (tasks/plus_objects.py) over the whole video, the object the video picks (nearest the TCP when the fingers stop
     closed on it), followed through the wander; pick sheet
  4. compile: the cycle count N from the instruction (a model call only if the wording is not understood)
  5. the frozen policy under tasks/videorepick_plus.VideoRepickPlusField (runtime.run_episode) until the episode
     ends; the same tracker keeps following the objects every step; premise checks without model calls; a target
     whose identity is merged gets one model rebuild (contact sheet of the frames around the merge,
     skills/sim/robomme/videorepick/plus/rebuild)

Variants (COMPASS_VR_VARIANT or run_plus_episode(variant=...)):
  plus  (default, the delivered method) as above
  c1    the Compass1 skill unchanged (tools/videorepick/repick_tracks.py on the front video, skills/.../videorepick
        compile with crosscheck.py, tasks/videorepick.VideoRepickField); baseline only

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_vr.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, packet_frames.json, dump/ep0/ (layout dump, pick sheet, tracks), record.json
(run record, timing, model calls), log.txt, premise_trace.jsonl (plus), episode.mp4 (front | wrist, every control
step) and full_episode.mp4 (conditioning video with a red border, then the execution) unless --no-video.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools" / "videorepick"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, front_wrist, parse_packet, write_layout_dump  # noqa: E402
from plus_run_vus import _args, fetch_video  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL_C1 = SKILLS / "videorepick"
SKILL = SKILLS / "videorepick" / "plus"
TASK = "VideoRepick"
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "once": 1, "twice": 2, "thrice": 3}


def parse_repeat(instruction: str):
    """Pick / put-down cycles the instruction asks for, or None if the wording is not understood."""
    s = instruction.lower()
    m = re.search(r"\b(one|two|three|four|five|\d)\s+times\b", s)
    if m:
        w = m.group(1)
        return int(w) if w.isdigit() else NUM[w]
    for w in ("once", "twice", "thrice"):
        if re.search(rf"\b{w}\b", s):
            return NUM[w]
    if re.search(r"\bagain\b", s):
        return 1
    return None


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compile_c1(dump_root: Path, log):
    """Compass1 compile: repick_tracks.py on the front video, one model call, crosscheck.py, a second call on a dispute."""
    import compile_codex
    d = dump_root / "ep0"
    t = time.time()
    p = subprocess.run([sys.executable, str(HERE / "tools" / "videorepick" / "repick_tracks.py"), str(d)],
                       capture_output=True, text=True, cwd=str(HERE))
    log(f"tracker (c1): {time.time() - t:.1f} s; {(p.stdout + p.stderr)[-300:]!r}")
    extra = json.loads((SKILL_C1 / "compile.json").read_text())
    args = _args(SKILL_C1, dump_root, extra)
    t = time.time()
    _, goal, out, u1 = compile_codex.compile_one(args, 0)
    usage = [u1]
    if "error" in out:
        raise RuntimeError(f"no model decision: {out}")
    cc = _load(HERE / "tools" / "videorepick" / "crosscheck.py", "vr_crosscheck")
    r = cc.rule(d)
    mine = dict(out, non_target_cubes=sorted(out.get("non_target_cubes", [])))
    bad = [k for k in ("target_cube", "button", "repeat", "non_target_cubes") if r[k] is not None and mine.get(k) != r[k]]
    final = out
    if bad:
        (d / "disagreement.txt").write_text("A mechanical cross-check of your first answer disagrees on: " + ", ".join(
            f"{k} (you said {mine.get(k)}, the check reads {r[k]})" for k in bad)
            + ". The check can be wrong too (it trusts the tracking tool). Look again at the frames and give your "
            "final answer; keep your first answer if the frames support it.\n")
        (d / "compiled.json").replace(d / "compiled_first.json")
        args.extra_text = list(args.extra_text) + ["disagreement.txt"]
        _, _, final, u2 = compile_codex.compile_one(args, 0)
        usage.append(u2)
        if "error" in final:
            raise RuntimeError(f"no model decision on the second call: {final}")
    log(f"compile (c1): {time.time() - t:.1f} s: target {out.get('target_cube')} repeat {out.get('repeat')}"
        + (f" -> second {final.get('target_cube')} (disagreed on {bad})" if bad else "") + f" | notes {final.get('notes', '')[:140]}")
    c = dict(final, crosscheck={"issues": bad, "usage": usage, "first": out})
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    return c


def compile_repeat(d: Path, instruction: str, log, calls):
    """N from the instruction; one model call (skills/.../videorepick/plus) only when the wording is not understood."""
    n = parse_repeat(instruction)
    if n is not None:
        return n, "instruction"
    sys.path.insert(0, str(HERE / "tools" / "videounmaskswap"))
    import vus_compile
    t0 = time.time()
    ans, usage = vus_compile.model_call(d, (SKILL / "compile_prompt.md").read_text(), f"Instruction: {instruction}\n", [],
                               SKILL / "compiled.schema.json", "compile")
    calls.append({"kind": "compile", "wall_s": round(time.time() - t0, 1), "answer": ans, "usage": usage})
    log(f"compile model call: {ans}")
    try:
        return max(1, int(ans["repeat"])), "model"
    except Exception:
        return 2, "default"


def make_resolve(out: Path, video, snaps, log, calls):
    """Model rebuild of a merged target identity: one call on a contact sheet of the frames around the merge, with the
    candidate objects lettered at their tracked positions in every frame.

    Returns callable(field, key, candidate keys) -> chosen candidate key or None.
    """
    from PIL import Image, ImageDraw
    from perception import K_DEFAULT, project
    sys.path.insert(0, str(HERE / "tools" / "videounmaskswap"))
    import vus_compile

    def draw(rgb, E, K, pos, letters, scale=1.5):
        im = Image.fromarray(rgb).resize((int(rgb.shape[1] * scale), int(rgb.shape[0] * scale)), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        for key, L in letters.items():
            if key not in pos:
                continue
            u, v = project(np.array([pos[key][0], pos[key][1], 0.041]), np.asarray(E, float), K) * scale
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
        letters = {c: "ABCDEFGHIJ"[i] for i, c in enumerate(cands)}
        n = len(video)
        pool = [(t - n, video[t], s) for t, s in snaps]
        pool += [(s, f, snap) for s, f, snap in field.kept]
        lo = (m_step if m_step is not None else pool[-1][0]) - 60
        sel = [p for p in pool if p[0] >= lo]
        if len(sel) > 16:
            sel = [sel[i] for i in np.linspace(0, len(sel) - 1, 16).round().astype(int)]
        tiles = []
        for step, f, snap in sel:
            pos = {c: snap[str(c)][:2] for c in cands if str(c) in snap}
            parts = []
            for cam in ("front", "wrist"):
                rgb = f.get("rgb" if cam == "front" else "wrist")
                E = f.get("extrinsic" if cam == "front" else "wrist_extrinsic")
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
        sheet.save(d / "sheet.jpg", quality=85)
        prompt = (SKILL / "rebuild" / "compile_prompt.md").read_text()
        text = (f"The target is the object the video picked up (tracked as {key}).\n"
                f"Candidates (letters drawn at the tracked object positions in every frame): "
                + ", ".join(f"{letters[c]} = track {c}" for c in cands) + "\n"
                f"The tracking tool lost certainty at step {m_step} (negative steps are video frames; step 0 is the "
                f"first control step). The tool's most likely answer is {letters[cands[0]] if cands else '?'}.\n")
        t0 = time.time()
        ans, usage = vus_compile.model_call(d, prompt, text, [d / "sheet.jpg"], SKILL / "rebuild" / "compiled.schema.json",
                                            "rebuild")
        calls.append({"kind": "rebuild", "key": str(key), "wall_s": round(time.time() - t0, 1), "answer": ans, "usage": usage})
        log(f"model rebuild {k} for target {key}: {time.time() - t0:.1f} s: {ans}")
        if "error" in ans or not ans.get("confident", False):
            return None
        inv = {v: c for c, v in letters.items()}
        return inv.get(str(ans.get("letter", "")).strip().upper())
    return resolve


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None,
                     full_video=None):
    """Run one Plus VideoRepick episode under COMPASS2 and return its record (also out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (front | wrist).
        opts: Task options added to the skill's opts.json.
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
        variant: "plus" (default) or "c1" (Compass1 baseline); default from COMPASS_VR_VARIANT.
        full_video: Also save full_episode.mp4 (default: with video).
    """
    variant = variant or os.environ.get("COMPASS_VR_VARIANT", "plus")
    full_video = video if full_video is None else full_video
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    rec = {"reset_kwargs": reset_kwargs, "t_start": time.time(), "task": TASK, "variant": variant}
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
        vid, raw_first = fetch_video(sim, log=log)
        (out / "packet_frames.json").write_text(json.dumps(describe_packet(raw_first), indent=1))
        log(f"video: {len(vid)} frames in {time.time() - t:.1f} s; wrist depth in video "
            f"{'yes' if vid and vid[0].get('wrist_depth') is not None else 'no'}")
        ep = PlusEpisode(sim, reply, client, video=video)
        rec["instruction"] = ep.instruction
        rec["step_limit"] = ep.step_limit
        dump_root = out / "dump"
        d = dump_root / "ep0"
        write_layout_dump(d, vid, p0, ep.instruction, task=TASK, extra={"source": "plus_sim", "reset_kwargs": reset_kwargs,
                                                                         "step_limit": ep.step_limit})
        regions = json.loads((d / "regions.json").read_text())
        calls = []
        rec["model_calls"] = calls
        if variant == "c1":
            compiled = compile_c1(dump_root, log)
            rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
            from tasks.videorepick import VideoRepickField
            o = json.loads((SKILL_C1 / "opts.json").read_text())
            o.update(opts or {})
            task = VideoRepickField(compiled, regions, ep.instruction, **o)
        else:
            import plus_vr_video as pv
            from tasks.videorepick_plus import VideoRepickPlusField, colour_word
            t = time.time()
            last = {"rgb": p0["rgb"], "wrist": p0["wrist"], "depth": p0["depth"], "wrist_depth": p0["wrist_depth"],
                    "extrinsic": p0["extrinsic"], "wrist_extrinsic": p0["wrist_extrinsic"],
                    "wrist_intrinsics": p0["wrist_intrinsics"]}
            exc, buttons, pillars = pv.scene_exclusions(last)
            if not buttons and vid:
                exc, buttons, pillars = pv.scene_exclusions(vid[0])
            tracker, picked, pick, snaps = pv.track_video(vid, exc, log=log, keep_every=5)
            if picked is None:
                raise RuntimeError("the video's pick was not found")
            pv.pick_sheet(vid, pick, tracker, picked, last, snaps).save(d / "pick_sheet.png")
            (d / "video_tracks.json").write_text(json.dumps({"pick": pick, "summary": tracker.summary()}, indent=1, default=str))
            log(f"evidence: {time.time() - t:.1f} s; {len(tracker.tracks)} objects; picked {picked} ({pick}); "
                f"identity merges {tracker.merges[:6]}; target unseen at the end {tracker.unseen(picked)}; "
                f"button {[np.round(b[0], 3).tolist() for b in buttons]} pillars {[np.round(q[0], 3).tolist() for q in pillars]}")
            hue = tracker.hue if tracker.hue is not None else tracker.by_key[picked].hue
            n, how = compile_repeat(d, ep.instruction, log, calls)
            rec["compile_calls"] = len([c for c in calls if c["kind"] == "compile"])
            compiled = {"target": str(picked), "repeat": n, "repeat_from": how, "pick": pick,
                        "button": None if not buttons else np.round(buttons[0][0], 4).tolist(),
                        "pillars": [np.round(q[0], 4).tolist() for q in pillars], "hue": hue,
                        "colour": colour_word(hue) if hue is not None else "green"}
            (d / "compiled.json").write_text(json.dumps(compiled, indent=1, default=str))
            o = json.loads((SKILL / "opts.json").read_text())
            o.update(opts or {})
            # model rebuild of a merged target identity: off (original-RoboMME injection runs: the model's answer
            # disagreed with the tracker's most likely track 12 times, and was wrong all 12 times)
            rebuild = bool(o.pop("rebuild", False))
            tracef = (out / "premise_trace.jsonl").open("a")

            def trace(dct):
                tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

            task = VideoRepickPlusField(tracker, picked, n, ep.instruction, home=ep.obs.p,
                                        button=None if not buttons else buttons[0][0], pillars=pillars,
                                        step_limit=ep.step_limit, log=log, trace=trace,
                                        resolve=make_resolve(out, vid, snaps, log, calls) if rebuild else None,
                                        colour=compiled["colour"], **o)
            task.ep = ep
            log(f"target {picked}, {n} cycles ({how}); colour {compiled['colour']} (hue {hue}); "
                f"prompt {task.pick_prompt!r}; step limit {ep.step_limit}")
        rec["compiled"] = compiled
        if not full_video:
            vid = []
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start)")
        from runtime import run_episode
        res = run_episode(ep, task, mode="field", max_steps=min(max_steps, ep.step_limit or max_steps), log=log)
        rec.update(res)
        rec["final_packet"] = {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                               for k, v in ep.last_packet.items()
                               if k in ("terminated", "truncated", "status", "success", "failure_reason", "error_message")}
        rec["error_messages"] = ep.errors
        log(f"episode ended: status {ep.status} steps {ep.steps} final {rec['final_packet']}")
    except Exception as exc:
        rec.update(status="error", error=repr(exc), traceback=traceback.format_exc())
        log(rec["traceback"])
    finally:
        rec["t_end"] = time.time()
        (out / "record.json").write_text(json.dumps(rec, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        if tracef is not None:
            tracef.close()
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
                           variant=args.variant)
    print(json.dumps({k: rec.get(k) for k in ("status", "steps", "counts", "compile_calls", "error")}, default=str))
    led = rec.get("ledger") or {}
    print(json.dumps({k: led.get(k) for k in ("cycles", "premise", "count")}, default=str))


if __name__ == "__main__":
    main()
