#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus VideoPlaceOrder episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. read the conditioning video (frames()), write the layout dump, run the evidence tool
  3. compile the field: one model call (a second call only on a cross-check disagreement, as in COMPASS)
  4. run the frozen policy under the field (runtime.run_episode) until the episode ends

Variants (COMPASS_VPO_VARIANT or run_plus_episode(variant=...)):
  plus  (default, the delivered method) evidence tool tools/videoplaceorder/order_tracks.py (disk exchanges and
        cube rests through the whole video), compile tools/videoplaceorder/vpo_compile.py with the skill
        skills/sim/robomme/videoplaceorder/plus/, field tasks/videoplaceorder_plus.py (premise check of the disk
        places on every step, model rebuild only when a break cannot be read mechanically; retreat after the
        release)
  c1    the Compass1 skill unchanged (tools/videoplaceorder/demo_order.py + crosscheck.py, the compile prompt of
        skills/sim/robomme/videoplaceorder/, tasks/videoplaceorder.py); kept as the baseline of the Plus port

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_vpo.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, packet_frames.json, dump/ep0/ (layout dump, tracker files, compile
inputs/outputs), record.json (run record plus timing, model calls and rebuilds), log.txt, premise_trace.jsonl
(plus variant) and episode.mp4 (front | wrist) unless --no-video.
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
sys.path.insert(0, str(HERE / "tools" / "videoplaceorder"))
sys.path.insert(0, str(HERE / "tools" / "videoplacebutton"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, fetch_video, parse_packet, write_layout_dump  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL_C1 = SKILLS / "videoplaceorder"             # Compass1 skill (baseline)
SKILL = SKILLS / "videoplaceorder" / "plus"       # the Plus skill
TASK = "VideoPlaceOrder"
# The harness LLM broker accepts image paths only under <SIM_BENCH_ROOT>/, and run directories may live elsewhere
# (bulky outputs go to /home): send the compile images inline unless the caller chose otherwise.
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")


def _args(skill: Path, dump_root: Path, extra: dict, retries=None):
    return argparse.Namespace(
        skill=skill.resolve(), resets=dump_root.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort="medium", extra_images=extra["extra_images"], extra_text=extra["extra_text"],
        timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)),
        retries=int(os.environ.get("COMPILE_RETRIES", 3)) if retries is None else retries,
        backoff=float(os.environ.get("COMPILE_BACKOFF", 20)))


def compile_c1(dump_root: Path, log):
    """Compass1 compile: tracker demo_order.py, one model call, crosscheck.py, a second call on a dispute."""
    import compile_codex
    import crosscheck
    import demo_order
    d = dump_root / "ep0"
    t = time.time()
    line = demo_order.process(d)
    log(f"tracker (c1): {time.time() - t:.1f} s; {line}")
    extra = json.loads((SKILL_C1 / "compile.json").read_text())
    args = _args(SKILL_C1, dump_root, extra)
    t = time.time()
    _, _, out, u1 = compile_codex.compile_one(args, 0)
    usage = [u1]
    if "error" in out:
        raise RuntimeError(f"no model decision: {out}")
    reg = {r["id"]: r for r in json.loads((d / "regions.json").read_text())}
    goal = json.loads((d / "meta.json").read_text())["task_goal"][0]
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
    log(f"compile (c1): {time.time() - t:.1f} s: target {out.get('target')}"
        + (f" -> second {final.get('target')} (issues {issues})" if issues else "") + f" | notes {final.get('notes', '')[:140]}")
    c = dict(final, crosscheck={"issues": issues, "usage": usage, "first": out})
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    return c


def compile_plus(dump_root: Path, log):
    """Plus compile: tracker order_tracks.py, vpo_compile.one (first call, cross-check, second call on a dispute)."""
    import order_tracks
    import vpo_compile
    d = dump_root / "ep0"
    t = time.time()
    tr = order_tracks.run(d)
    log(f"tracker: {time.time() - t:.1f} s; {tr['n_disks']} disks, {len(tr['motion_windows'])} motion windows, placement "
        f"order {tr['placement_order_tracks']} (releases agree {tr['readings_agree']}), ordinal {tr['ordinal']} -> track "
        f"{tr['chosen_track']} final region {tr['chosen_final_region']} xy {tr['chosen_final_xy']} consistent {tr['consistent']}")
    extra = json.loads((SKILL / "compile.json").read_text())
    args = _args(SKILL, dump_root, extra)
    t = time.time()
    _, line = vpo_compile.one(args, 0)
    log(f"compile: {time.time() - t:.1f} s: {line}")
    f = d / "compiled.json"
    if not f.exists():
        raise RuntimeError(f"no model decision: {line}")
    return json.loads(f.read_text())


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None):
    """Run one Plus VideoPlaceOrder episode under COMPASS2 and return its record (also written to out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (front | wrist).
        opts: Task options added to the skill's opts.json.
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
        variant: "plus" (default) or "c1" (Compass1 baseline); default from COMPASS_VPO_VARIANT.
    """
    variant = variant or os.environ.get("COMPASS_VPO_VARIANT", "plus")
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
        log(f"reset packet keys: {p0['keys'][:40]}")
        log(f"parsed: rgb {None if p0['rgb'] is None else p0['rgb'].shape} depth {None if p0['depth'] is None else p0['depth'].shape} "
            f"joints {p0['joints']} eef {p0['eef']} finger {p0['finger']} goal {p0['goal']!r} step_limit {p0['step_limit']}")
        log(f"front extrinsic from {p0['extrinsic_source']}: max difference to the RoboMME constant "
            f"{np.abs(p0['extrinsic'] - FRONT_EXTRINSIC).max():.4f}; intrinsics "
            f"{None if p0['intrinsics'] is None else np.round(p0['intrinsics'], 2).tolist()}")
        if p0["intrinsics"] is not None and p0["intrinsics"].shape == (3, 3):
            import perception
            if np.abs(p0["intrinsics"] - perception.K_DEFAULT).max() > 1e-3:
                log(f"front intrinsics differ from the default {perception.K_DEFAULT.tolist()}: using the packet's")
            perception.K_DEFAULT[:] = p0["intrinsics"]     # in place: every default argument refers to this array
        t = time.time()
        vid, raw_first = fetch_video(sim, log=log)
        (out / "packet_frames.json").write_text(json.dumps(describe_packet(raw_first), indent=1))
        log(f"video: {len(vid)} frames in {time.time() - t:.1f} s; first src_index {vid[0]['src_index'] if vid else None} "
            f"last {vid[-1]['src_index'] if vid else None}")
        ep = PlusEpisode(sim, reply, client, video=video)
        rec["instruction"] = ep.instruction
        dump_root = out / "dump"
        write_layout_dump(dump_root / "ep0", vid, p0, ep.instruction, task=TASK,
                          extra={"source": "plus_sim", "reset_kwargs": reset_kwargs})
        del vid
        regions = json.loads((dump_root / "ep0" / "regions.json").read_text())
        calls = []
        rec["model_calls"] = calls
        rec["step_limit"] = ep.step_limit
        if variant == "c1":
            compiled = compile_c1(dump_root, log)
            rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
            from tasks.videoplaceorder import VideoPlaceOrderField
            o = json.loads((SKILL_C1 / "opts.json").read_text())
            o.update(opts or {})
            task = VideoPlaceOrderField(compiled, regions, ep.instruction, **o)
        else:
            compiled = compile_plus(dump_root, log)
            rec["compile_calls"] = len(compiled.get("crosscheck", {}).get("usage", []))
            from plus_run import make_rebuild
            from tasks.videoplaceorder_plus import VideoPlaceOrderPlusField
            o = json.loads((SKILL / "opts.json").read_text())
            o.update(opts or {})
            tracef = (out / "premise_trace.jsonl").open("a")

            def trace(dct):       # per-step disk detections of the premise monitor and every resolution
                tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
                tracef.flush()
            task = VideoPlaceOrderPlusField(compiled, regions, ep.instruction,
                                            rebuild=make_rebuild(out, ep.instruction, log, calls, skill=SKILL / "rebuild"),
                                            log=log, step_limit=ep.step_limit, trace=trace, **o)
        rec["compiled"] = compiled
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start)")
        from runtime import run_episode
        res = run_episode(ep, task, mode="field", max_steps=max_steps, log=log)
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
    ap.add_argument("--opts", default="{}", help="JSON task options added to the skill's opts.json")
    ap.add_argument("--variant", choices=("plus", "c1"), default=None)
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
    print(json.dumps({k: rec.get(k) for k in ("status", "steps", "counts", "ledger", "compile_calls", "error")}, default=str))


if __name__ == "__main__":
    main()
