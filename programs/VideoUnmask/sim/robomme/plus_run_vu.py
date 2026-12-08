#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus VideoUnmask episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. read the conditioning video (frames(): front and wrist RGB-D of every frame), write the layout dump
  3. evidence tool tools/videounmask/vu_video.py (no model call): cubes seen over the whole video (they appear in
     waves; a container comes down on each wave), container tops at the start of control, which container covers
     which cube (containers are static), the inventory sheet (one crop per cube from its best frame)
  4. compile (tools/videounmaskswap/vus_compile.py with skills/sim/robomme/videounmask/plus): one model call maps
     the instruction to inventory numbers; a second call only if the colour-name cross-check disagrees
  5. the frozen policy under tasks/videounmask_plus.VideoUnmaskPlusField (the VideoUnmaskSwap Plus stage set:
     pick, grasp check, put-down, premises every step without model calls) on a container tracker started on the
     static containers, until the episode ends

Variants (COMPASS_VU_VARIANT, COMPASS_VPO_VARIANT or run_plus_episode(variant=...)):
  plus  (default, the delivered method) as above
  plus_nocall  ablation of plus: no evidence self-check rebuilds and no lost-target look-and-answer calls
  c1    the Compass1 skill unchanged (tools/videounmask/cube_map.py on the front video, skills/.../videounmask
        compile with its crosscheck.py, tasks/videounmask.VideoUnmaskField with ladder); baseline only

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_vu.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, packet_frames.json, dump/ep0/ (layout dump, inventory, containers, compile
inputs/outputs), record.json, log.txt, premise_trace.jsonl (plus), episode.mp4 (front | wrist, every control step)
unless --no-video, and full_episode.mp4 (conditioning video with a red border, then the execution).
"""
from __future__ import annotations

import argparse
import importlib.util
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
sys.path.insert(0, str(HERE / "tools" / "videounmask"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, front_wrist, parse_packet, write_layout_dump  # noqa: E402
from plus_run_vus import _args, fetch_video, track_sheet  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL_C1 = SKILLS / "videounmask"
SKILL = SKILLS / "videounmask" / "plus"
TASK = "VideoUnmask"
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compile_c1(dump_root: Path, log):
    """Compass1 compile: cube_map.py, one model call, crosscheck.py, a second call on a dispute."""
    import subprocess
    import compile_codex
    cc = _load("vu_crosscheck", HERE / "tools" / "videounmask" / "crosscheck.py")
    d = dump_root / "ep0"
    t = time.time()
    p = subprocess.run([sys.executable, str(HERE / "tools" / "videounmask" / "cube_map.py"), str(d)], capture_output=True,
                       text=True, cwd=str(HERE))
    log(f"cube map (c1): {time.time() - t:.1f} s; {(p.stdout + p.stderr)[-300:]!r}")
    extra = json.loads((SKILL_C1 / "compile.json").read_text())
    args = _args(SKILL_C1, dump_root, extra)
    t = time.time()
    _, goal, out, u1 = compile_codex.compile_one(args, 0)
    usage = [u1]
    if "error" in out:
        raise RuntimeError(f"no model decision: {out}")
    c, issues = cc.check(d)
    cc.report(d, 0, c, issues)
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


def evidence(vid, p0, regions, d: Path, log):
    """Cube inventory, containers and binding (no model call). Returns (cubes, classes, tracker, occluders)."""
    import vu_video as vv
    from tasks.videounmaskswap_plus import pillars
    t = time.time()
    occ = [(c, r) for c, r, _ in pillars(regions)]
    cubes = vv.inventory(vid, occ)
    tops = vv.final_containers(vid, p0, occ)
    classes = vv.classify(vid, cubes, tops, occ)
    bound = {c["cube"] for c in classes if c["cube"] is not None}
    loose = [c["id"] for c in cubes if c["id"] not in bound]
    (d / "inventory.json").write_text(json.dumps(cubes, indent=1, default=str))
    (d / "containers.json").write_text(json.dumps(classes, indent=1, default=str))
    (d / "inventory.txt").write_text(vv.describe_inventory(cubes, classes) + "\n")
    vv.inventory_sheet(vid, [c for c in cubes if c["id"] in bound]).save(d / "inventory.png")
    tracker = vv.static_tracker(classes, occ, step=0)
    try:
        track_sheet(vid, p0, tracker, cubes, d / "tracks_final.png")
    except Exception as exc:
        log(f"track sheet not written: {exc!r}")
    log(f"evidence: {time.time() - t:.1f} s; {len(cubes)} cubes {[(c['id'], c['colour']) for c in cubes]}; "
        f"{len(classes)} containers: {sum(c['cube'] is not None for c in classes)} over cubes, "
        f"{sum(c['state'] == 'empty' for c in classes)} seen empty, {sum(c['state'] == 'unseen' for c in classes)} unseen; "
        f"cubes under no container {loose}; pillars {[np.round(c, 3).tolist() for c, _ in occ]}")
    return [c for c in cubes if c["id"] in bound], classes, tracker, occ, cubes


def make_ask(out: Path, vid, cubes, classes, log, calls, max_calls=4):
    """Look-and-answer call for a lost or failing VideoUnmask target, through the shared tasks/answer_sheet: the
    current front frame with the candidates numbered (boxes projected from their tracked xy), video key frames (the
    last frame with the target cube visible, the frame after its container came down), the field's kept frames of the
    robot's work since the target was last seen on its spot, one blend and crops. Key frames are not marked with the
    current boxes (the containers moved since the video).

    Returns callable(field, key, candidates [(kind, ref, xy, tipped)]) -> candidate index or None."""
    from perception import project
    from tasks.answer_sheet import AnswerSheet
    sheet = AnswerSheet(max_calls=max_calls, max_seconds=420, timeout=120, cache_dir=out / "looks", log=log)
    by_id = {c["id"]: c for c in cubes}
    drop = {c["cube"]: c.get("drop") for c in classes or [] if c.get("cube") is not None}
    kinds = {"own": "the target's own spot (where the tool last saw its container)",
             "new": "a container top or side face no track explains", "track": "a container the tool tracks as another one"}

    def ask(field, key, cands):
        o = field._last_o
        cur = getattr(o, "rgb", None)
        E, K = getattr(o, "extrinsic", None), getattr(o, "K", None)
        if cur is None or E is None:
            return None
        from perception import K_DEFAULT
        K = K_DEFAULT if K is None or np.asarray(K).shape != (3, 3) else np.asarray(K, float)
        items = []
        for i, (kind, ref, xy, tipped) in enumerate(cands):
            pts = []
            for dx in (-0.03, 0.03):
                for dy in (-0.03, 0.03):
                    for z in (0.0, 0.0735):
                        pts.append(project(np.array([xy[0] + dx, xy[1] + dy, z]), np.asarray(E, float), K))
            pts = np.array(pts)
            bb = [int(max(0, pts[:, 0].min())), int(max(0, pts[:, 1].min())), int(min(cur.shape[1] - 1, pts[:, 0].max())),
                  int(min(cur.shape[0] - 1, pts[:, 1].max()))]
            items.append({"id": i + 1, "bbox": bb, "what": kinds[kind] + (" (lying on its side)" if tipped else "")
                          + (f", tracked as {ref}" if kind == "track" else ""),
                          "xy": f"({xy[0]:+.3f}, {xy[1]:+.3f})"})
        n = len(vid)
        cube = by_id.get(key)
        keys = []
        if n:
            if cube is not None:
                t_before = int(min(max(0, cube.get("last", 0)), n - 1))
                t_after = int(min(n - 1, cube.get("cover") or drop.get(key) or t_before + 1))
                keys += [(f"video: last frame with the target {cube['colour']} cube visible", vid[t_before].get("rgb")),
                         ("video: just after its container came down", vid[t_after].get("rgb"))]
            else:
                keys += [("video: last frame", vid[-1].get("rgb"))]
        t = field.tracker.by_key[key]
        since = (t.last_seen if t.last_seen is not None else 0) - 10
        kept = [x for x in field.kept if x[0] >= since]
        if kept:
            sel = [kept[0]] + ([kept[len(kept) // 2]] if len(kept) > 2 else [])
            keys += [(f"robot work, step {st}" + (" (target last seen on its spot)" if j == 0 else ""), f.get("rgb"))
                     for j, (st, f, _) in enumerate(sel)]
        guess = next((i + 1 for i, q in enumerate(cands) if q[0] == "new"), 1)
        colour = field.colours[field.i] if field.i < len(field.colours) else ""
        q = (f"In the video, a white container came down over the {colour} cube (inventory object {key}); containers never "
             f"move by themselves, but the robot may have pushed it, knocked it onto its side or dropped it. Which "
             f"numbered candidate is now the container that hides the {colour} cube?")
        t0 = time.time()
        ans = sheet.ask(q, items, cur, keys=keys, hint=f"candidate {guess}", n_answers=1, tag=f"lost_{key}",
                        mark_keys=False, blends=1, crops=1)
        calls.append({"kind": "lost", "key": str(key), "wall_s": round(time.time() - t0, 1), "ok": ans.ok,
                      "ids": list(ans.ids or []), "confidence": getattr(ans, "confidence", None),
                      "reason": str(getattr(ans, "reason", ""))[:200], "usage": getattr(ans, "usage", None)})
        log(f"look-and-answer for target {key}: {time.time() - t0:.1f} s: ok {ans.ok} ids {ans.ids} ({str(ans.reason)[:120]})")
        if not ans.ok or not ans.ids:
            return None
        j = int(ans.ids[0]) - 1
        return j if 0 <= j < len(cands) else None
    return ask


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None,
                     full_video=False):
    """Run one Plus VideoUnmask episode under COMPASS2 and return its record (also out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (front | wrist).
        opts: Task options added to the skill's opts.json.
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
        variant: "plus" (default) or "c1" (Compass1 baseline).
        full_video: Also save full_episode.mp4 (conditioning video, then the execution).
    """
    variant = variant or os.environ.get("COMPASS_VU_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT") or "plus"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    rec = {"reset_kwargs": reset_kwargs, "t_start": time.time(), "task": TASK, "variant": variant, "fallbacks": []}
    ep = None
    vid = []
    closers = []
    try:
        # ---- the episode itself (without it nothing can act)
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
        ep = PlusEpisode(sim, reply, client, video=video)
        rec["instruction"] = ep.instruction
        rec["step_limit"] = ep.step_limit

        # ---- preparation: any failure hands the episode to the policy with the task prompt
        task, compiled = None, None
        try:
            vid, task, compiled = _prepare(sim, ep, p0, out, rec, variant, opts, log, closers)
        except Exception as exc:
            tb = traceback.format_exc()
            log(f"preparation failed: {exc!r}; the policy acts on the task instruction\n{tb}")
            rec["fallbacks"].append({"kind": "policy only (preparation failed)", "detail": repr(exc)})
            rec["prep_error"] = tb
        from tasks.safe_field import PolicyOnly, SafeField
        if task is None:
            if not any(f["kind"].startswith("policy only") for f in rec["fallbacks"]):
                rec["fallbacks"].append({"kind": "policy only (no targets)", "detail": ""})
            task = PolicyOnly(ep.instruction, reason="no compiled field")
        else:
            task = SafeField(task, ep.instruction, log=log)
        rec["compiled"] = compiled
        if not full_video:
            vid = []

        # ---- control until the step limit, whatever fails
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start)")
        from runtime import run_episode
        cap = min(max_steps, ep.step_limit or max_steps)
        res = {}
        try:
            res = run_episode(ep, task, mode="field", max_steps=cap, log=log)
        except Exception as exc:
            tb = traceback.format_exc()
            log(f"control loop exception: {exc!r}; the policy continues on the task instruction\n{tb}")
            rec["fallbacks"].append({"kind": "policy only (control loop exception)", "detail": repr(exc)})
            rec["control_error"] = tb
            if ep.steps < cap and not getattr(ep, "terminal", False):
                try:
                    res = run_episode(ep, PolicyOnly(ep.instruction, reason="control loop exception"), mode="field",
                                      max_steps=cap, log=log)
                except Exception as exc2:
                    log(f"policy-only control failed too: {exc2!r}")
                    rec["control_error2"] = traceback.format_exc()
        if isinstance(task, SafeField) and task.errors:
            rec["fallbacks"].append({"kind": "policy only (field exception)", "detail": task.errors[0]["error"]})
            rec["field_errors"] = task.errors
        rec.update(res)
        rec["final_packet"] = {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                               for k, v in ep.last_packet.items()
                               if k in ("terminated", "truncated", "status", "success", "failure_reason", "error_message")}
        rec["error_messages"] = ep.errors
        log(f"episode ended: status {ep.status} steps {ep.steps} final {rec['final_packet']}"
            + (f"; fallbacks {[f['kind'] for f in rec['fallbacks']]}" if rec["fallbacks"] else ""))
    except Exception as exc:
        rec.update(status="error", error=repr(exc), traceback=traceback.format_exc())
        log(rec["traceback"])
    finally:
        rec["t_end"] = time.time()
        (out / "record.json").write_text(json.dumps(rec, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        for f in closers:
            try:
                f.close()
            except Exception:
                pass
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
            try:
                ep.close()
            except Exception:
                pass
        logf.close()
    return rec


def _prepare(sim, ep, p0, out, rec, variant, opts, log, closers):
    """Video, layout dump, evidence, compile and the task field. Returns (video frames, field or None, compiled).
    May raise: the caller then hands the episode to the policy."""
    if p0["extrinsic"] is not None:
        log(f"front extrinsic from {p0['extrinsic_source']}: max difference to the RoboMME constant "
            f"{np.abs(p0['extrinsic'] - FRONT_EXTRINSIC).max():.4f}")
    if p0["intrinsics"] is not None and np.asarray(p0["intrinsics"]).shape == (3, 3):
        import perception
        perception.K_DEFAULT[:] = p0["intrinsics"]     # in place: every default argument refers to this array
    t = time.time()
    vid, raw_first = fetch_video(sim, log=log)
    try:
        (out / "packet_frames.json").write_text(json.dumps(describe_packet(raw_first), indent=1))
    except Exception:
        pass
    log(f"video: {len(vid)} frames in {time.time() - t:.1f} s; wrist depth in video "
        f"{'yes' if vid and vid[0].get('wrist_depth') is not None else 'no'}")
    dump_root = out / "dump"
    d = dump_root / "ep0"
    write_layout_dump(d, vid, p0, ep.instruction, task=TASK, extra={"source": "plus_sim", "reset_kwargs": rec["reset_kwargs"],
                                                                     "step_limit": ep.step_limit})
    regions = json.loads((d / "regions.json").read_text())
    rec["model_calls"] = []
    if variant == "c1":
        compiled = compile_c1(dump_root, log)
        rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
        from tasks.videounmask import VideoUnmaskField
        o = json.loads((SKILL_C1 / "opts.json").read_text())
        o.update(opts or {})
        return vid, VideoUnmaskField(compiled, regions, ep.instruction, **o), compiled
    import vu_video as vv
    import vus_compile
    import vu_fallback
    fb = rec["fallbacks"]
    cubes, classes, tracker, occ = [], [], None, []
    try:
        cubes, classes, tracker, occ, all_cubes = evidence(vid, p0, regions, d, log)
    except Exception as exc:
        log(f"evidence failed: {exc!r}\n{traceback.format_exc()}")
        fb.append({"kind": "evidence failed", "detail": repr(exc)})
        all_cubes = []
        from tasks.videounmaskswap_plus import pillars
        occ = [(c, r) for c, r, _ in pillars(regions)]
        try:       # containers of the first control frame alone, no cube binding
            tracker = vv.static_tracker(vv.classify([], [], vv.final_containers([], p0, occ), occ), occ, step=0)
        except Exception as exc2:
            log(f"no container tracker: {exc2!r}")
            tracker = None
    if tracker is None or not tracker.tracks:
        fb.append({"kind": "no containers seen", "detail": ""})
        return vid, None, None
    compiled = None
    if cubes:
        try:
            compiled = vus_compile.compile_vus(d, ep.instruction, cubes, SKILL, log,
                                               inventory_text=vv.describe_inventory(cubes, classes))
            rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
        except Exception as exc:
            log(f"compile failed: {exc!r}")
            fb.append({"kind": "compile failed", "detail": repr(exc)})
    nocall = variant == "plus_nocall"         # ablation: no self-check rebuilds, no lost-target calls
    keys, colours = vu_fallback.resolve(d, vid, p0, ep.instruction, all_cubes, tracker, compiled, SKILL, log, fb,
                                        classes=classes, checks=not nocall)
    if not keys:
        return vid, None, compiled
    words = [w for w, every in vus_compile.instruction_steps(ep.instruction) for _ in
             ([0] if not every else [c for c in all_cubes if vus_compile._same(c["colour"], w)])]
    colours = words if len(words) == len(keys) else [c or (words[0] if words else "") for c in colours]
    from tasks.videounmask_plus import VideoUnmaskPlusField
    o = json.loads((SKILL / "opts.json").read_text())
    o.update(opts or {})
    tracef = (out / "premise_trace.jsonl").open("a")
    closers.append(tracef)

    def trace(dct):
        tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

    home = ep.obs.p if p0.get("eef") is not None else np.array([-0.06, 0.0, 0.52])
    ask = None if nocall else make_ask(out, vid, all_cubes, classes, log, rec["model_calls"])
    task = VideoUnmaskPlusField(tracker, keys, colours, ep.instruction, home=home, front_regions=regions,
                                step_limit=ep.step_limit, log=log, trace=trace, resolve=None, ask=ask, **o)
    task._last_E = p0["extrinsic"]
    rec["targets"] = [str(k) for k in keys]
    rec["target_xy"] = [np.round(tracker.by_key[k].pos, 3).tolist() for k in keys]
    log(f"targets {keys} colours {colours}; occluders {[np.round(c, 3).tolist() for c, _ in task.occluders]}")
    return vid, task, compiled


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
