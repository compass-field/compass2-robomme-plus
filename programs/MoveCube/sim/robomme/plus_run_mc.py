#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus MoveCube episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. read the conditioning video (frames()), write the layout dump
  3. compile (tools/movecube/plus_compile.py): evidence tool (plus_evidence.py: closures, the object taken, the
     demonstration's measurements, both layouts read from RGB-D), one model call (method + execution tool), a second
     call only if the mechanical cross-check disagrees
  4. run the frozen policy under the MoveCube-Plus field (tasks/movecube_plus.py) with runtime.run_episode until
     the episode ends (ball and cue: a second trial if the simulator resets the scene)

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_mc.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, packet_frames.json, dump/ep0/ (layout dump, evidence, compile inputs/outputs),
record.json (status, steps, decisions, ledger with the stages and who finished each, calibration, trials, model
calls), log.txt, episode.mp4 (execution, front | wrist) and full_episode.mp4 (conditioning video with a red border,
then the execution) unless --no-video.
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
sys.path.insert(0, str(HERE / "tools" / "movecube"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, fetch_video, front_wrist, parse_packet, write_layout_dump  # noqa: E402

SKILL = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme")) / "movecube" / "plus"
TASK = "MoveCube"
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")


def _bordered(frame):
    f = frame.copy()
    f[:4], f[-4:], f[:, :4], f[:, -4:] = (255, 0, 0), (255, 0, 0), (255, 0, 0), (255, 0, 0)
    return f


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=6000):
    """Run one Plus MoveCube episode under COMPASS2 and return its record (also written to out_dir/record.json)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    rec = {"reset_kwargs": reset_kwargs, "t_start": time.time(), "task": TASK, "variant": "plus"}
    ep = None
    writer = None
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
            f"{np.abs(p0['extrinsic'] - FRONT_EXTRINSIC).max():.4f}")
        if p0["intrinsics"] is not None and p0["intrinsics"].shape == (3, 3):
            import perception
            perception.K_DEFAULT[:] = p0["intrinsics"]
        t = time.time()
        vid, raw_first = fetch_video(sim, log=log)
        (out / "packet_frames.json").write_text(json.dumps(describe_packet(raw_first), indent=1))
        log(f"video: {len(vid)} frames in {time.time() - t:.1f} s")
        if video:
            import imageio
            writer = imageio.get_writer(str(out / "full_episode.mp4"), fps=20)
            for f in vid:
                writer.append_data(_bordered(front_wrist(f["rgb"], f.get("wrist"))))
        ep = PlusEpisode(sim, reply, client, video=video)
        rec["instruction"] = ep.instruction
        dump_root = out / "dump"
        write_layout_dump(dump_root / "ep0", vid, p0, ep.instruction, task=TASK,
                          extra={"source": "plus_sim", "reset_kwargs": reset_kwargs})
        del vid
        rec["step_limit"] = ep.step_limit
        import plus_compile
        compiled, ev = plus_compile.compile_dump(dump_root, log=log, skill=SKILL)
        rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
        rec["model_calls"] = compiled["crosscheck"]["usage"]
        rec["compiled"] = compiled
        from tasks.movecube_plus import MoveCubePlusField
        o = json.loads((SKILL / "opts.json").read_text())
        o.update(opts or {})
        task = MoveCubePlusField(compiled, ev, ep.instruction, ep.kin, ep.obs, log=log, step_limit=ep.step_limit, **o)
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start); method {task.method}, "
            f"calibration {json.dumps(task.calib)}")
        from runtime import run_episode
        res = run_episode(ep, task, mode="field", max_steps=max_steps, log=log)
        rec.update(res)
        rec["final_packet"] = {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                               for k, v in ep.last_packet.items()
                               if k in ("terminated", "truncated", "status", "success", "failure_reason", "error_message")}
        rec["error_messages"] = ep.errors
        rec["phases"] = getattr(ep, "phases", [])
        log(f"simulator phases: {rec['phases'][:30]}")
        led = rec.get("ledger") or {}
        log(f"episode ended: status {ep.status} steps {ep.steps} final {rec['final_packet']}")
        for h in led.get("stages", []):
            log(f"  stage {h['stage']:8s} trial {h['trial']} steps {h['start']}-{h['end']} policy chunks {h['policy_chunks']} "
                f"field chunks {h['field_chunks']} finished by {h['finished_by']}")
    except Exception as exc:
        rec.update(status="error", error=repr(exc), traceback=traceback.format_exc())
        log(rec["traceback"])
    finally:
        rec["t_end"] = time.time()
        (out / "record.json").write_text(json.dumps(rec, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        if ep is not None and video and ep.frames:
            try:
                from runtime import save_video
                save_video(ep.frames, out / "episode.mp4")
                if writer is not None:
                    for f in ep.frames:
                        writer.append_data(f)
            except Exception as exc:
                log(f"video not written: {exc!r}")
        if writer is not None:
            writer.close()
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


if __name__ == "__main__":
    main()
