#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus PatternLock episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. the conditioning video (frames(), at most 512 frames at test) and the layout dump of the first execution frame
  3. compile (tools/patternlock/plus_pattern.py): the video grid and two trackers (A: where the stick tip stops at
     drawing height; B: the order in which nodes light up). When both read the same valid pattern it is used with
     no model call. Otherwise one model call (skills/sim/robomme/patternlock/plus) reads the pattern from the
     contact sheet and the labelled grid with both readings shown; an answer equal to one of the readings is used;
     another answer gets one second call that shows the disagreement, whose answer is used. No model answer: the
     valid tracker reading (A first). No reading at all: the policy with the task prompt.
  4. the field tasks/patternlock_plus.PatternLockPlusField (runtime.run_episode, stick kinematics) until the episode
     ends; it measures the execution grid and the stick tip, turns the stick vertical and draws; premises are
     checked every step without model calls.

Variants (COMPASS_PL_VARIANT, or run_plus_episode(variant=...)):
  plus  (default, the delivered method) as above
  c1    the Compass1 skill unchanged (tools/patternlock/pattern.py trackers, model_compile.py, tasks/patternlock.py
        PatternLockField with the highlight option); baseline only, original RoboMME

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_pl.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, dump/ep0/ (layout dump, pattern evidence, compile inputs/outputs), record.json
(run record, timing, model calls), log.txt, premise_trace.jsonl, episode.mp4 (front | wrist, every control step) and
conditioning.mp4 (the video as served) unless --no-video.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools" / "patternlock"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, fetch_video, parse_packet, write_layout_dump  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL_C1 = SKILLS / "patternlock"
SKILL = SKILLS / "patternlock" / "plus"
TASK = "PatternLock"
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")


def _args(skill: Path, dump_root: Path, extra_images=(), extra_text=(), retries=None):
    return argparse.Namespace(
        skill=skill.resolve(), resets=dump_root.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort="medium", extra_images=list(extra_images), extra_text=list(extra_text),
        timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)),
        retries=int(os.environ.get("COMPILE_RETRIES", 3)) if retries is None else retries,
        backoff=float(os.environ.get("COMPILE_BACKOFF", 20)))


def _valid(seq, nr, nc):
    try:
        s = [(int(a), int(b)) for a, b in seq]
    except Exception:
        return None
    if len(s) < 2 or any(not (1 <= r <= nr and 1 <= c <= nc) for r, c in s):
        return None
    if any(a == b for a, b in zip(s[:-1], s[1:])):
        return None
    return s


def compile_plus(dump_root: Path, frames, goal: str, log):
    """Pattern from the video: trackers, a model call only when they do not agree. Never raises.

    Returns:
        dict(bind={seq, nr, nc, video_nodes, source}, usage, readings).
    """
    from plus_pattern import cell, evidence_files, read_pattern, summary
    d = dump_root / "ep0"
    t = time.time()
    res = read_pattern(frames, log=log)
    try:
        evidence_files(d, frames, res)
    except Exception:
        log(f"evidence files failed: {traceback.format_exc()[-300:]}")
    nr, nc = int(res.get("nr", 5)), int(res.get("nc", 5))
    A = [tuple(cell(k, nc)) for k in res["A"]["seq"]] if "nodes" in res else []
    B = [tuple(cell(k, nc)) for k in res["B"]["seq"]] if "nodes" in res else []
    vA, vB = _valid(A, nr, nc), _valid(B, nr, nc)
    usage, answers, seq, source = [], [], None, None
    if vA and vA == vB:
        seq, source = vA, "trackers agree"
    elif "nodes" in res or frames:
        try:
            import compile_codex
            args = _args(SKILL, dump_root, ["grid_overlay.png", "video_sheet.jpg"], ["pattern.txt"])
            _, _, out, u1 = compile_codex.compile_one(args, 0)
            usage.append(u1)
            m1 = None if "error" in out else _valid(out.get("sequence") or [], nr, nc)
            answers.append({"call": 1, "answer": out, "valid": m1 is not None})
            if m1 is not None and (m1 == vA or m1 == vB):
                seq, source = m1, "model (equals a tracker)"
            elif m1 is not None:
                (d / "compiled.json").replace(d / "compiled_first.json")
                fmt = lambda s: " -> ".join(f"({a},{b})" for a, b in s) if s else "(none)"
                (d / "disagreement.txt").write_text(
                    f"Your first answer was {fmt(m1)}. It differs from both tracker readings (A: {fmt(A)}; B: {fmt(B)}).\n"
                    "Look at the frames again (where the stick tip stops, the order in which nodes turn red) and give "
                    "your final answer; it is used as given. The trackers can be wrong.\n")
                args.extra_text = args.extra_text + ["disagreement.txt"]
                _, _, out2, u2 = compile_codex.compile_one(args, 0)
                usage.append(u2)
                m2 = None if "error" in out2 else _valid(out2.get("sequence") or [], nr, nc)
                answers.append({"call": 2, "answer": out2, "valid": m2 is not None})
                seq, source = (m2, "model (second call)") if m2 is not None else (m1, "model (first call; second failed)")
        except Exception:
            log(f"compile: model call failed: {traceback.format_exc()[-400:]}")
        if seq is None:
            seq, source = (vA, "tracker A (no model answer)") if vA else ((vB, "tracker B (no model answer)") if vB else (None, None))
    bind = {"seq": [list(s) for s in seq] if seq else [], "nr": nr, "nc": nc, "source": source or "none",
            "video_nodes": np.round(res["nodes"], 4).tolist() if "nodes" in res else []}
    log(f"compile: {time.time() - t:.1f} s, {len(usage)} call(s), video grid {nr}x{nc} "
        f"{res.get('grid', {}).get('spacing')}, A {A}, B {B} -> {bind['seq']} ({bind['source']})"
        + (f"; errors {res['errors']}" if res.get("errors") else ""))
    c = {"bind": bind, "readings": summary(res), "answers": answers, "usage": usage}
    (d / "compiled_bind.json").write_text(json.dumps(c, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    return c


def compile_c1(dump_root: Path, log):
    """Compass1: trackers (pattern.py) on the dump, model_compile.one (first call, cross-check, second call)."""
    d = dump_root / "ep0"
    t = time.time()
    r = subprocess.run([sys.executable, str(HERE / "tools" / "patternlock" / "pattern.py"), str(d)],
                       capture_output=True, text=True, cwd=str(HERE))
    log(f"pattern.py: {(r.stdout + r.stderr)[-300:]}")
    import model_compile
    args = _args(SKILL_C1, dump_root, ["grid_overlay.png", "demo_sheet.jpg"], ["pattern.txt"])
    _, line = model_compile.one(args, 0)
    log(f"compile (c1): {time.time() - t:.1f} s: {line}")
    return json.loads((d / "compiled.json").read_text())


def stick_kinematics(ep, log):
    """Replace the gripper Panda model of PlusEpisode by the stick model (same joints, TCP 0.15 m below the hand)."""
    from tasks.plus_stick import StickKinematics
    ep.kin = StickKinematics()
    ep.fk_offset = ep.kin.calibrate(ep.obs.q, ep.obs.p)
    ep.home_quat = ep.kin.fk_pose(ep.obs.q)[1].copy()
    log(f"stick kinematics: FK offset {np.round(ep.fk_offset * 1000, 2).tolist()} mm")


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None):
    """Run one Plus PatternLock episode under COMPASS2 and return its record (also out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (front | wrist).
        opts: Task options added to the skill's opts.json.
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
        variant: "plus" (default) or "c1".
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    variant = variant or os.environ.get("COMPASS_PL_VARIANT") or "plus"
    rec = {"reset_kwargs": reset_kwargs, "t_start": time.time(), "task": TASK, "variant": variant}
    ep = None
    tracef = None
    task = None
    frames_saved = None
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
            f"goal {p0['goal']!r} step_limit {p0['step_limit']}")
        log(f"front extrinsic from {p0['extrinsic_source']}: max difference to the RoboMME constant "
            f"{np.abs(p0['extrinsic'] - FRONT_EXTRINSIC).max():.4f}")
        if p0["intrinsics"] is not None and np.asarray(p0["intrinsics"]).shape == (3, 3):
            import perception
            perception.K_DEFAULT[:] = p0["intrinsics"]
            import plus_grid as _pg1
            from tools.patternlock import plus_grid as _pg2
            _pg1.K_FRONT[:] = p0["intrinsics"]
            _pg2.K_FRONT[:] = p0["intrinsics"]
        t_v = time.time()
        frames, _ = fetch_video(sim, log=log)
        rec["video_frames"] = len(frames)
        frames_saved = frames
        log(f"conditioning video: {len(frames)} frames in {time.time() - t_v:.1f} s")
        ep = PlusEpisode(sim, reply, client, video=video)
        stick_kinematics(ep, log)
        rec["instruction"] = ep.instruction
        rec["step_limit"] = ep.step_limit
        log(f"start TCP {np.round(ep.obs.p, 3).tolist()}")
        dump_root = out / "dump"
        d = dump_root / "ep0"
        write_layout_dump(d, frames if variant == "c1" else [], p0, ep.instruction, task=TASK,
                          extra={"source": "plus_sim", "reset_kwargs": reset_kwargs, "step_limit": ep.step_limit,
                                 "n_video_frames_read": len(frames),
                                 "eef_state_list_last": None if p0["eef"] is None else np.asarray(p0["eef"], dtype=float).tolist()})
        front_regions = json.loads((d / "regions.json").read_text())
        tracef = (out / "premise_trace.jsonl").open("a")

        def trace(dct):
            tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

        from tasks.plus_fallback import PolicyTask, SafeTask
        fallbacks = []
        if variant == "c1":
            compiled = compile_c1(dump_root, log)
            from tasks.patternlock import PatternLockField
            o = json.loads((SKILL_C1 / "opts.json").read_text())
            o.update(opts or {})
            task = PatternLockField(compiled, front_regions, ep.instruction, **o)
            rec["compile_calls"] = len(compiled.get("crosscheck", {}).get("usage", []))
        else:
            compiled = compile_plus(dump_root, frames, ep.instruction, log)
            rec["compile_calls"] = len(compiled["usage"])
            o = {}
            try:
                o = json.loads((SKILL / "opts.json").read_text())
            except Exception:
                pass
            o.update(opts or {})
            if o.get("force_seq"):          # offline step-budget tests only (fake_plus_pl judge): a forced pattern
                compiled["bind"]["seq"] = [list(map(int, rc)) for rc in o.pop("force_seq")]
                log(f"TEST: forced pattern {compiled['bind']['seq']}")
            o.pop("force_seq", None)
            if compiled["bind"]["seq"]:
                from tasks.patternlock_plus import PatternLockPlusField
                try:
                    inner = PatternLockPlusField(compiled["bind"], ep.instruction, ep, step_limit=ep.step_limit, log=log,
                                                 trace=trace, **o)
                except Exception:
                    log(f"field construction failed: {traceback.format_exc()[-400:]}")
                    inner = PolicyTask(ep.instruction, ep.obs.p, why="field construction failed")
                    fallbacks.append("field construction failed: policy with the task prompt")
            else:
                inner = PolicyTask(ep.instruction, ep.obs.p, why="no pattern read from the video")
                fallbacks.append("no pattern: policy with the task prompt")
                log("compile: no pattern read; the policy runs with the task prompt")
            task = SafeTask(inner, lambda: PolicyTask(ep.instruction, ep.obs.p), log=log, fallbacks=fallbacks)
        rec["compiled"] = compiled
        rec["fallbacks"] = fallbacks
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start); variant {variant}")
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
        if task is not None and "ledger" not in rec:
            try:
                rec["ledger"] = task.ledger()
            except Exception:
                pass
        rec.pop("decisions", None)
        (out / "record.json").write_text(json.dumps(rec, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        if tracef is not None:
            tracef.close()
        if video and frames_saved is not None and len(frames_saved):
            try:
                from runtime import save_video
                save_video([f["rgb"] for f in frames_saved if f.get("rgb") is not None], out / "conditioning.mp4")
            except Exception as exc:
                log(f"conditioning video not written: {exc!r}")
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
    print(json.dumps({k: led.get(k) for k in ("sequence", "k", "lit", "touches", "skipped", "tip_h", "tip_src", "grid")},
                     default=str)[:3000])


if __name__ == "__main__":
    main()
