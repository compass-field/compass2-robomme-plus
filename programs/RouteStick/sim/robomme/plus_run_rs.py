#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus RouteStick episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. the conditioning video (frames()) and the layout dump of the reset frame (dump/ep0/)
  3. compile (tools/routestick/plus_compile.build_plan): execution layout and stick tip from the reset RGB-D, video
     layout and route from the video's TCP trace; one model call (skills/sim/robomme/routestick/plus) only when the
     video reading is not sure; no route or no layout: the policy with the task instruction
  4. the field tasks/routestick_plus.RouteStickPlusField under runtime.run_episode (inside tasks.safe_field.SafeField:
     a field error hands the episode to the policy) until the episode ends; board and highlight premises are checked
     every step without model calls

The Compass1 skill (tasks/routestick.py) is run on the original RoboMME by run.py; it needs the original start on
route[0] and has no Plus variant here.

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_rs.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, dump/ep0/ (layout dump, compile record), record.json (run record, timing, model
calls), log.txt, premise_trace.jsonl, episode.mp4 (conditioning video, then the execution; front | wrist) unless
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
sys.path.insert(0, str(HERE / "tools" / "routestick"))

from plus_episode import PlusEpisode, describe_packet, fetch_video, front_wrist, parse_packet, write_layout_dump  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL = SKILLS / "routestick" / "plus"
TASK = "RouteStick"
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")


def _border(img, w=4):
    img = np.array(img, copy=True)
    img[:w], img[-w:], img[:, :w], img[:, -w:] = (255, 0, 0), (255, 0, 0), (255, 0, 0), (255, 0, 0)
    return img


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None):
    """Run one Plus RouteStick episode under COMPASS2 and return its record (also out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (conditioning video with a red border, then the execution; front | wrist).
        opts: Field options added to the skill's opts.json ("always_call": model route call even when sure).
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
        variant: "plus" (only variant; kept for the harness interface).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    variant = variant or os.environ.get("COMPASS_RS_VARIANT") or "plus"
    rec = {"reset_kwargs": reset_kwargs, "t_start": time.time(), "task": TASK, "variant": variant}
    ep, tracef, task, vid = None, None, None, []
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
        log(f"parsed: goal {p0['goal']!r} step_limit {p0['step_limit']} wrist depth "
            f"{'yes' if p0.get('wrist_depth') is not None else 'no'} eef {None if p0.get('eef') is None else np.round(p0['eef'][:3], 3).tolist()}")
        if p0["intrinsics"] is not None and np.asarray(p0["intrinsics"]).shape == (3, 3):
            import perception
            perception.K_DEFAULT[:] = p0["intrinsics"]
        ep = PlusEpisode(sim, reply, client, video=video)
        rec["instruction"] = ep.instruction
        rec["step_limit"] = ep.step_limit
        t = time.time()
        vid, _raw = fetch_video(sim, log=log)
        rec["video_frames"] = len(vid)
        rec["video_s"] = round(time.time() - t, 1)
        log(f"conditioning video: {len(vid)} frames in {rec['video_s']} s")
        dump_root = out / "dump"
        d = dump_root / "ep0"
        write_layout_dump(d, vid, p0, ep.instruction, task=TASK,
                          extra={"source": "plus_sim", "reset_kwargs": reset_kwargs, "step_limit": ep.step_limit})
        tracef = (out / "premise_trace.jsonl").open("a")

        def trace(dct):
            tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

        o = {}
        try:
            o = json.loads((SKILL / "opts.json").read_text())
        except Exception:
            pass
        o.update(opts or {})
        always = bool(o.pop("always_call", False))
        from tasks.safe_field import SafeField
        from plus_compile import build_plan
        plan, crec = build_plan(p0, vid, d, SKILL, log=log, always_call=always, kin=ep.kin)
        rec["compile"] = crec
        rec["compile_calls"] = crec.get("calls", 0)
        (d / "compiled_plan.json").write_text(json.dumps(crec, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        field = None
        why = None
        if plan is not None:
            try:
                from tasks.routestick_plus import BoardWatch, RouteStickPlusField
                watch = BoardWatch(ep.kin, plan["boards"], plan["tip_offset"] if plan["tip_offset"] >= 0.015 else 0.0, u=plan["u"])
                watch.set_reference(ep.obs)
                watch.set_red_baseline(ep.obs, plan["targets"])
                field = RouteStickPlusField(plan, ep.instruction, ep.kin, ep.home_quat, step_limit=ep.step_limit,
                                            tracker=watch, log=log, trace=trace, **o)
            except Exception:
                why = f"field build failed: {traceback.format_exc()[-400:]}"
                log(why)
        else:
            why = "no plan (layout or route missing)"
        task = SafeField(field, ep.instruction, log=log, why=why)
        if field is None:
            log(f"the policy runs alone with the task instruction ({why})")
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start); variant {variant}")
        from runtime import run_episode
        res = run_episode(ep, task, mode="field", max_steps=min(max_steps, ep.step_limit or max_steps), log=log)
        res.pop("decisions", None)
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
        if task is not None and "ledger" not in rec:
            try:
                rec["ledger"] = task.ledger()
            except Exception:
                pass
        (out / "record.json").write_text(json.dumps(rec, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        if tracef is not None:
            tracef.close()
        if ep is not None and video and ep.frames:
            try:
                from runtime import save_video
                cond = [_border(front_wrist(f["rgb"], f.get("wrist"))) for f in vid if f.get("rgb") is not None]
                save_video(cond + list(ep.frames), out / "episode.mp4")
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
    ap.add_argument("--opts", default="{}", help="JSON field options added to the skill's opts.json")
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
    rec = run_plus_episode(sim, args.out, reset_kwargs=kw, video=not args.no_video, opts=json.loads(args.opts))
    print(json.dumps({k: rec.get(k) for k in ("status", "steps", "counts", "compile_calls", "error")}, default=str))
    led = rec.get("ledger") or {}
    print(json.dumps({k: led.get(k) for k in ("hops", "k", "reaches", "waits", "unwinds", "policy_fallback")}, default=str)[:3000])


if __name__ == "__main__":
    main()
