#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus VideoPlaceButton episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. read the conditioning video (frames()), write the layout dump, run the evidence tool (place_tracks.py)
  3. compile the field: one model call (tools/videoplacebutton/model_compile.py; a second call only on a
     cross-check disagreement, as in COMPASS)
  4. run the frozen policy under the field (runtime.run_episode) until the episode ends; the field checks the
     premises of the compiled decision on the way (tasks/videoplacebutton.py) and rebuilds only where one breaks

Usage (development harness):
  PLUS_SIM_SOCKET=... COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json (structure of the reset reply), packet_frames.json, dump/ep0/ (layout dump,
tracker files, compile inputs/outputs), record.json (the run record of runtime.run_episode plus timing, model
calls and rebuilds), log.txt, premise_trace.jsonl (per-step disk detections of the premise monitor and every
resolution with its inputs and verdict), and episode.mp4 (front | wrist) unless --no-video.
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
sys.path.insert(0, str(HERE / "tools" / "videoplacebutton"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, fetch_video, parse_packet, write_layout_dump  # noqa: E402

SKILL = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme")) / "videoplacebutton"


def compile_layout(dump_root: Path, log):
    """Evidence tool + model decision for the dump in dump_root/ep0; returns the compiled decision (or raises)."""
    import model_compile
    import place_tracks
    t = time.time()
    tr = place_tracks.run(dump_root / "ep0")
    log(f"tracker: {time.time() - t:.1f} s; reading: rest {tr['chosen_rest']} track {tr['chosen_track']} "
        f"final region {tr['chosen_final_region']} xy {tr['chosen_final_xy']} consistent {tr['consistent']}")
    extra = json.loads((SKILL / "compile.json").read_text())
    args = argparse.Namespace(
        skill=SKILL.resolve(), resets=dump_root.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort="medium", extra_images=extra["extra_images"], extra_text=extra["extra_text"],
        timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)), retries=int(os.environ.get("COMPILE_RETRIES", 3)),
        backoff=float(os.environ.get("COMPILE_BACKOFF", 20)))
    t = time.time()
    _, line = model_compile.one(args, 0)
    log(f"compile: {time.time() - t:.1f} s: {line}")
    f = dump_root / "ep0" / "compiled.json"
    if not f.exists():
        raise RuntimeError(f"no model decision: {line}")
    return json.loads(f.read_text())


def make_rebuild(out: Path, instruction: str, log, calls: list, skill: Path | None = None):
    """Model rebuild for a premise break the exchange reading cannot resolve (tasks/vpb_premises.py).

    One model call (skills/.../videoplacebutton/rebuild) on the execution frames of the motion window. Returns
    a callable(frames, places, target_index, info) -> new target xy or None; `info` is the monitor's mechanical
    reading (occupied, hidden and vacated places, new standing spots, exchanges), given to the model as text.
    `skill`: the rebuild skill directory (default skills/.../videoplacebutton/rebuild; VideoPlaceOrder passes its own).
    """
    import compile_codex

    def fmt(pts):
        return " ".join(f"({p[0]:+.3f},{p[1]:+.3f})" for p in pts) or "none"

    def rebuild(win, places, target, info=None):
        k = len(calls) + 1
        root = out / f"rebuild{k}"
        d = root / "ep0"
        fr = [{"rgb": f["rgb"], "depth": f["depth"], "extrinsic": f["ext"], "finger": f["finger"],
               "eef": np.concatenate([f["p"], np.full(3, np.nan)]), "joints": None, "src_index": f["step"]} for f in win]
        write_layout_dump(d, fr[:-1], fr[-1], instruction, extra={"source": "rebuild", "steps": [win[0]["step"], win[-1]["step"]]})
        (d / "rebuild.txt").write_text(
            f"The chosen disk stood at ({places[target][0]:+.3f}, {places[target][1]:+.3f}) before the motion.\n"
            "All disks stood at: " + " ".join(f"({x:+.3f},{y:+.3f})" for x, y in places) + "\n"
            f"Execution steps {win[0]['step']}-{win[-1]['step']} (frame labels in image 3 are positions in this window).\n"
            + ("" if not info else
               f"Mechanical reading of the last frames (why the rebuild: {info['why']}):\n"
               f"  places still occupied: {fmt(info['occupied'])}\n"
               f"  places hidden (by the arm or the cube): {fmt(info['hidden'])}\n"
               f"  places now empty: {fmt(info['vacated'])}\n"
               f"  disks standing on new spots: {fmt(info['new_spots'])}\n"
               f"  the chosen disk seen standing on its place in {info['target_seen_standing'][0]} of "
               f"{info['target_seen_standing'][1]} frames of the motion; its place seen as bare table: "
               f"{'yes' if info['target_place_seen_bare'] else 'no'}\n"
               f"  places emptied and refilled without a clear exchange: {fmt(info['refilled'])}\n"))
        sk = Path(skill) if skill is not None else SKILL / "rebuild"
        extra = json.loads((sk / "compile.json").read_text())
        args = argparse.Namespace(skill=sk.resolve(), resets=root.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
                                  effort="medium", extra_images=extra["extra_images"], extra_text=extra["extra_text"],
                                  timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)), retries=1, backoff=10.0)
        t = time.time()
        _, _, ans, usage = compile_codex.compile_one(args, 0)
        calls.append({"kind": "rebuild", "wall_s": round(time.time() - t, 1), "answer": ans, "usage": usage})
        log(f"model rebuild {k}: {time.time() - t:.1f} s: {ans}")
        if "error" in ans:
            return None
        if ans.get("confident") is False:       # the model could not follow the disk: the monitor's best guess
            return None
        regs = {r["id"]: r for r in json.loads((d / "regions.json").read_text())}
        r = regs.get(ans.get("place_target"))
        return None if r is None else np.array(r["centre"][:2], dtype=float)
    return rebuild


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000):
    """Run one Plus episode under COMPASS2 and return its record (also written to out_dir/record.json)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    rec = {"reset_kwargs": reset_kwargs, "t_start": time.time()}
    ep = None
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
            f"joints {p0['joints']} eef {p0['eef']} finger {p0['finger']} goal {p0['goal']!r}")
        log(f"front extrinsic from {p0['extrinsic_source']}: {np.round(p0['extrinsic'], 4).tolist()}; "
            f"max difference to the RoboMME constant {np.abs(p0['extrinsic'] - FRONT_EXTRINSIC).max():.4f}; "
            f"intrinsics {None if p0['intrinsics'] is None else np.round(p0['intrinsics'], 2).tolist()}")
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
        write_layout_dump(dump_root / "ep0", vid, p0, ep.instruction, extra={"source": "plus_sim", "reset_kwargs": reset_kwargs})
        del vid
        compiled = compile_layout(dump_root, log)
        rec["compiled"] = compiled
        rec["compile_calls"] = len(compiled.get("crosscheck", {}).get("usage", []))
        regions = json.loads((dump_root / "ep0" / "regions.json").read_text())
        from tasks.videoplacebutton import VideoPlaceButtonField
        o = json.loads((SKILL / "opts.json").read_text())
        o.update(opts or {})
        calls = []
        rec["model_calls"] = calls
        rec["step_limit"] = ep.step_limit
        tracef = (out / "premise_trace.jsonl").open("a")

        def trace(d):       # per-step disk detections of the premise monitor and every resolution with its inputs
            tracef.write(json.dumps(d, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
            tracef.flush()
        task = VideoPlaceButtonField(compiled, regions, ep.instruction,
                                     rebuild=make_rebuild(out, ep.instruction, log, calls), log=log,
                                     step_limit=ep.step_limit, trace=trace, **o)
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
    ap.add_argument("--opts", default="{}", help="JSON task options added to skills/.../opts.json")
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
    print(json.dumps({k: rec.get(k) for k in ("status", "steps", "counts", "ledger", "compile_calls", "error")}, default=str))


if __name__ == "__main__":
    main()
