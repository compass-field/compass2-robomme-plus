#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus InsertPeg episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. read the conditioning video (frames(): front and wrist RGB-D, TCP pose, finger opening of every frame), write
     the layout dump
  3. evidence (no model call): tools/insertpeg/plus_ip_video.py reads the expert's grasp (which peg, which end, the
     grasp yaw) and the insertion side from the robot's own readings in the video; tools/insertpeg/plus_hole.py
     measures the box (top face) and the lying pegs from the reset depth, and the peg's section (its top height)
  4. the frozen policy under tasks/insertpeg_plus.InsertPegPlusField (runtime.run_episode) until the episode ends;
     the hole is measured at run time from the wrist depth (the Plus hole moves between the video and the
     execution); premise checks every step without model calls
Fallback ladder (never raises out of the episode): no grasp in the video or no box -> the Compass1 skill (one model
call on the demonstration sheet, tasks/insertpeg.InsertPegField) -> the policy with the task prompt.

Variants (COMPASS_IP_VARIANT or run_plus_episode(variant=...)):
  plus  (default, the delivered method) as above
  c1    the Compass1 skill unchanged (tools/insertpeg/demo_evidence.py, skills/.../insertpeg compile with
        crosscheck.py, tasks/insertpeg.InsertPegField); baseline only

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_ip.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, packet_frames.json, dump/ep0/ (layout dump, evidence.json, keyframes),
record.json (run record, timing, model calls, ledger), log.txt, premise_trace.jsonl (plus), episode.mp4 (front |
wrist, every control step) and full_episode.mp4 (conditioning video with a red border, then the execution) unless
--no-video.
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
sys.path.insert(0, str(HERE / "tools" / "insertpeg"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, front_wrist, parse_packet, write_layout_dump  # noqa: E402
from plus_run_vus import _args, fetch_video  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL_C1 = SKILLS / "insertpeg"
TASK = "InsertPeg"
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")
# The policy's training wording of InsertPeg (the Plus instruction words it differently)
ORIG_PROMPT = os.environ.get("COMPASS_IP_PROMPT", "")


def _ip_tool(name):
    """A module of tools/insertpeg by file (module names collide across the task tool directories)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"insertpeg_{name}", HERE / "tools" / "insertpeg" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def evidence_from_c1(ev, c1, log):
    """Fill the video evidence the tracker could not read (grasp, insert direction, side) from the Compass1 model
    compile (grasp and insert end centres, side). The hand yaw is set along the insert direction (sigma +1)."""
    g, i = c1.get("grasp_xy"), c1.get("insert_xy")
    if ev.get("grasp") is None:
        if not (g and i):
            raise RuntimeError(f"the Compass1 compile has no peg ends: {c1}")
        v = np.asarray(i, float) - np.asarray(g, float)
        if np.linalg.norm(v) < 0.02:
            raise RuntimeError(f"the Compass1 peg ends coincide: {c1}")
        v = v / np.linalg.norm(v)
        ev["grasp"] = {"p": [float(g[0]), float(g[1]), 0.01], "yaw": float(np.degrees(np.arctan2(v[1], v[0]))),
                       "from": "Compass1 compile"}
        ev["e_ins"] = v.tolist()
        ev["sigma_e"] = 1.0
    if ev.get("side") is None and c1.get("side") in ("left", "right"):
        ev["side"] = c1["side"]
    log(f"evidence from the Compass1 compile: grasp {ev['grasp']}, e_ins {ev.get('e_ins')}, side {ev.get('side')}")
    return ev


def compile_c1(dump_root: Path, log, calls):
    """Compass1 compile: demo_evidence.py, one model call, crosscheck.py, a second call on a dispute."""
    import compile_codex
    crosscheck = _ip_tool("crosscheck")       # tools/videounmaskswap (put first on sys.path by plus_run_vus) has one too
    demo_evidence = _ip_tool("demo_evidence")
    d = dump_root / "ep0"
    t = time.time()
    try:
        demo_evidence.one(d)
    except Exception as exc:
        log(f"demo evidence (c1) failed: {exc!r}")
    extra = json.loads((SKILL_C1 / "compile.json").read_text())
    extra["extra_images"] = [x for x in extra["extra_images"] if (d / x).exists()]
    extra["extra_text"] = [x for x in extra["extra_text"] if (d / x).exists()]
    args = _args(SKILL_C1, dump_root, extra)
    _, goal, out, u1 = compile_codex.compile_one(args, 0)
    calls.append({"kind": "compile", "wall_s": round(time.time() - t, 1), "usage": u1})
    if "error" in out:
        raise RuntimeError(f"no model decision: {out}")
    reg = {r["id"]: r for r in json.loads((d / "regions.json").read_text())}
    try:
        issues = crosscheck.check(out, reg, d)
    except Exception as exc:
        issues = []
        log(f"crosscheck failed: {exc!r}")
    crosscheck.report(d, 0, issues, out)
    final = out
    if issues:
        (d / "compiled.json").replace(d / "compiled_first.json")
        args.extra_text = list(args.extra_text) + ["disagreement.txt"]
        t2 = time.time()
        _, _, final, u2 = compile_codex.compile_one(args, 0)
        calls.append({"kind": "compile", "wall_s": round(time.time() - t2, 1), "usage": u2})
        if "error" in final:
            final = out
    log(f"compile (c1): {time.time() - t:.1f} s: {json.dumps(final)[:300]}" + (f" | disputed: {issues}" if issues else ""))
    (d / "compiled.json").write_text(json.dumps(final, indent=1))
    return final, json.loads((d / "regions.json").read_text())


def build_c1(ep, d, dump_root, opts, log, calls):
    from tasks.insertpeg import InsertPegField
    compiled, regions = compile_c1(dump_root, log, calls)
    o = json.loads((SKILL_C1 / "opts.json").read_text())
    o.update({k: v for k, v in (opts or {}).items() if k in InsertPegField.__init__.__code__.co_varnames})
    return InsertPegField(compiled, regions, ep.instruction, **o), compiled


def peg_section(p0, G, log):
    """The peg's section (its top height, m) near the video's grasp point, from the reset depth (wrist, then front)."""
    from plus_hole import _world
    for dk, ek, kk in (("wrist_depth", "wrist_extrinsic", "wrist_intrinsics"), ("depth", "extrinsic", None)):
        if p0.get(dk) is None or p0.get(ek) is None:
            continue
        try:
            w = _world(p0[dk], p0[ek], p0.get(kk) if kk else None)
            r = np.linalg.norm(w[..., :2] - np.asarray(G[:2]), axis=-1)
            z = w[..., 2][(r < 0.02) & np.isfinite(w[..., 2]) & (w[..., 2] > 0.008) & (w[..., 2] < 0.035)]
            if len(z) >= 10:
                top = float(np.percentile(z, 90))
                log(f"peg section from the {dk}: top {top * 1000:.1f} mm ({len(z)} pts)")
                return top, dk
        except Exception as exc:
            log(f"peg section from the {dk} failed: {exc!r}")
    return 0.0205, "default"


def build_plus_field(ep, p0, vid, d: Path, out: Path, opts, log, calls, rec):
    """Evidence and the Plus field, each step degrading instead of failing:
    grasp = grasp event -> relaxed grasp event -> Compass1 (model) -> the policy with the task prompt;
    box = wrist depth -> front depth -> Compass1 -> the policy. Returns (task, compiled, trace file or None)."""
    from tasks.plus_fallback import PolicyTask
    fb = rec["fallbacks"]
    compiled = {}
    try:
        import plus_hole as ph
        import plus_ip_video as pv
        t = time.time()
        reset = {"rgb": p0["rgb"], "wrist": p0["wrist"], "depth": p0["depth"], "wrist_depth": p0["wrist_depth"],
                 "extrinsic": p0["extrinsic"], "wrist_extrinsic": p0["wrist_extrinsic"],
                 "intrinsics": p0.get("intrinsics"), "wrist_intrinsics": p0["wrist_intrinsics"], "eef": p0["eef"],
                 "finger": p0.get("finger")}
        box, how_box = None, None
        # front depth first (original-RoboMME check of 12 layouts: front yaw error <= 0.4 deg, centre <= 2 mm; wrist
        # yaw <= 1.5 deg, centre biased ~2 mm)
        for dk, ek, kk in (("depth", "extrinsic", None), ("wrist_depth", "wrist_extrinsic", "wrist_intrinsics")):
            if box is None and p0.get(dk) is not None and p0.get(ek) is not None:
                try:
                    box = ph.box_top(p0[dk], p0[ek], p0.get(kk) if kk else None)
                    how_box = dk
                except Exception as exc:
                    log(f"box from the {dk} failed: {exc!r}")
        if box is not None and how_box != "depth":
            fb.append(f"box from the {how_box}")
        ev = pv.analyse(vid, reset, box=box)
        try:
            pv.keyframes(vid, ev, d / "keyframes.png")
        except Exception as exc:
            log(f"keyframes not drawn: {exc!r}")
        pegs = []
        try:
            pegs = ph.pegs(p0["depth"], p0["extrinsic"], None)
        except Exception as exc:
            log(f"pegs not measured: {exc!r}")
        compiled = {"evidence": ev, "box": box, "box_from": how_box, "pegs": pegs}
        log(f"evidence: {time.time() - t:.1f} s; grasp {ev.get('grasp')}; side {ev.get('side')}; e_ins "
            f"{np.round(ev.get('e_ins') or [], 3).tolist()}; sigma {ev.get('sigma_e')}; premise {ev.get('premise')}; "
            f"side from the box {ev.get('side_box')}; errors {ev.get('errors')}; box {None if box is None else {k: np.round(v, 4).tolist() for k, v in box.items() if k in ('centre', 'axis', 'half', 'top_z')}} "
            f"from {how_box}; {len(pegs)} lying pegs")
        if box is None:
            raise RuntimeError("no box in the reset depth")
        if ev.get("grasp") is None or ev.get("side") is None:
            fb.append(f"video evidence incomplete (grasp {ev.get('grasp') is not None}, side {ev.get('side')}; "
                      f"{ev.get('errors')}): the Compass1 model compile fills it")
            try:
                c1, _ = compile_c1(d.parent, log, calls)
                compiled["c1"] = c1
                ev = evidence_from_c1(ev, c1, log)
            except Exception as exc:
                log(f"Compass1 compile for the evidence failed: {exc!r}")
                if ev.get("grasp") is None:
                    raise RuntimeError(f"no grasp in the video ({ev.get('errors')}) nor from Compass1 ({exc!r})")
        if ev.get("side") is None:
            # side from the box: the hand at the video's line end, else the default +axis side
            fb.append("side unknown: left")
        peg_top, how_top = peg_section(p0, ev["grasp"]["p"], log)
        compiled["peg_top"], compiled["peg_top_from"] = peg_top, how_top
        (d / "evidence.json").write_text(json.dumps(compiled, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        o = {}
        f = SKILL_C1 / "plus" / "opts.json"
        if f.exists():
            o.update(json.loads(f.read_text()))
        o.update(opts or {})
        if ORIG_PROMPT and "prompt" not in o:
            o["prompt"] = ORIG_PROMPT
        tracef = (out / "premise_trace.jsonl").open("a")

        def trace(dct):
            tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

        from tasks.insertpeg_plus import InsertPegPlusField
        task = InsertPegPlusField(ev, box, pegs, ep.instruction, home=ep.obs.p, step_limit=ep.step_limit, log=log,
                                  trace=trace, peg_top=peg_top, **o)
        task.ep = ep
        log(f"field: grasp {np.round(task.G, 4).tolist()} yaw {task.yaw_e:+.1f}, insert end toward "
            f"{np.round(task.e_ins, 3).tolist()}, side {task.side}, peg top {peg_top * 1000:.1f} mm; prompt "
            f"{task.prompt!r}; step limit {ep.step_limit}; opts {o}")
        return task, compiled, tracef
    except Exception as exc:
        log(f"no Plus field: {exc!r}\n{traceback.format_exc()}")
        fb.append(f"no Plus field ({exc!r}): Compass1 skill")
        try:
            task, c1 = build_c1(ep, d, d.parent, opts, log, calls)
            compiled["c1"] = c1
            return task, compiled, None
        except Exception as exc2:
            fb.append(f"no Compass1 field ({exc2!r}): the policy with the task prompt")
            log(f"no Compass1 field: {exc2!r}; the policy acts with the task prompt\n{traceback.format_exc()}")
            return PolicyTask(fallback_prompt(ep), ep.obs.p, why=repr(exc2)), compiled, None


def fallback_prompt(ep):
    from tasks.insertpeg_plus import ORIG_PROMPT as P
    return ORIG_PROMPT or P


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None,
                     full_video=None):
    """Run one Plus InsertPeg episode under COMPASS2 and return its record (also out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (front | wrist).
        opts: Task options (InsertPegPlusField keyword arguments).
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
        variant: "plus" (default) or "c1" (Compass1 baseline); default from COMPASS_IP_VARIANT.
        full_video: Also save full_episode.mp4 (default: with video).
    """
    variant = variant or os.environ.get("COMPASS_IP_VARIANT", "plus")
    if variant == "ip2":          # comparison line ip2 (video-line copy), plus_run_ip2.py
        from plus_run_ip2 import run_plus_episode as run_ip2
        return run_ip2(sim, out_dir, reset_kwargs=reset_kwargs, client=client, video=video, opts=opts, max_steps=max_steps,
                       variant="plus", full_video=full_video)
    full_video = video if full_video is None else full_video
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
        log(f"parsed: rgb {None if p0['rgb'] is None else p0['rgb'].shape} wrist depth "
            f"{None if p0['wrist_depth'] is None else p0['wrist_depth'].shape} goal {p0['goal']!r} step_limit "
            f"{p0['step_limit']} tcp {None if p0['eef'] is None else np.round(p0['eef'][:6], 3).tolist()}")
        log(f"front extrinsic from {p0['extrinsic_source']}: max difference to the RoboMME constant "
            f"{np.abs(p0['extrinsic'] - FRONT_EXTRINSIC).max():.4f}")
        if p0["intrinsics"] is not None and np.asarray(p0["intrinsics"]).shape == (3, 3):
            import perception
            perception.K_DEFAULT[:] = p0["intrinsics"]     # in place: every default argument refers to this array
        t = time.time()
        try:
            vid, raw_first = fetch_video(sim, log=log)
            (out / "packet_frames.json").write_text(json.dumps(describe_packet(raw_first), indent=1))
        except Exception as exc:
            vid = []
            rec["fallbacks"].append("video not read")
            log(f"video not read: {exc!r}")
        log(f"video: {len(vid)} frames in {time.time() - t:.1f} s; proprioception in video "
            f"{'yes' if vid and vid[0].get('eef') is not None else 'no'}")
        ep = PlusEpisode(sim, reply, client, video=video)
        rec["instruction"] = ep.instruction
        rec["step_limit"] = ep.step_limit
        dump_root = out / "dump"
        d = dump_root / "ep0"
        try:
            write_layout_dump(d, vid, p0, ep.instruction, task=TASK, extra={"source": "plus_sim", "reset_kwargs": reset_kwargs,
                                                                             "step_limit": ep.step_limit})
        except Exception as exc:
            d.mkdir(parents=True, exist_ok=True)
            log(f"layout dump not written: {exc!r}")
        calls = []
        rec["model_calls"] = calls
        if variant == "c1":
            task, compiled = build_c1(ep, d, dump_root, opts, log, calls)
        else:
            task, compiled, tracef = build_plus_field(ep, p0, vid, d, out, opts, log, calls, rec)
        rec["compiled"] = compiled
        rec["compile_calls"] = len(calls)
        if not full_video:
            vid = []
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start)")
        from runtime import run_episode
        from tasks.plus_fallback import PolicyTask, SafeTask
        limit = min(max_steps, ep.step_limit or max_steps)
        prompt = fallback_prompt(ep)
        safe = SafeTask(task, lambda: PolicyTask(prompt, ep.obs.p), log=log, fallbacks=rec["fallbacks"])
        res = None
        for attempt in range(3):
            try:
                r = run_episode(ep, safe, mode="field", max_steps=limit, log=log)
                res = r if res is None else dict(r, steps=ep.steps, events=res["events"] + r["events"])
                break
            except Exception as exc:
                rec["fallbacks"].append(f"runtime exception at step {ep.steps}: policy with the task prompt")
                log(f"runtime exception at step {ep.steps}: {exc!r}\n{traceback.format_exc()}")
                if getattr(ep, "terminal", False) or ep.steps >= limit:
                    break
                safe = PolicyTask(prompt, ep.obs.p, why=repr(exc))
        rec.update(res or {"status": ep.status, "steps": ep.steps})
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
    ap.add_argument("--opts", default="{}", help="JSON task options")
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
    print(json.dumps({k: rec.get(k) for k in ("status", "steps", "compile_calls", "fallbacks", "error")}, default=str))
    led = rec.get("ledger") or {}
    print(json.dumps({k: led.get(k) for k in ("stage", "grasps", "hole", "inserts", "tries")}, default=str))


if __name__ == "__main__":
    main()
