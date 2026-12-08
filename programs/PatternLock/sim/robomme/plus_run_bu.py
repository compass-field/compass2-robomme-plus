#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus ButtonUnmask episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. layout dump of the reset frame: front RGB-D and WRIST RGB-D (top-down view of the whole table), region tables
     and numbered overlays of both (no conditioning video in this task)
  3. compile: one model call (skills/sim/robomme/buttonunmask/plus) naming the button (wrist region id) and the
     target entries in instruction order ({"colour", "all"}); a second call only if the mechanical cross-check
     (tools/buttonunmask/plus_bind.check_compile) disagrees; a mechanical decision if no call answers. The cubes
     are not bound here: on Plus they are not visible yet.
  4. the frozen policy under tasks/buttonunmask_plus.ButtonUnmaskPlusField (runtime.run_episode) until the episode
     ends. The cube memory, the press, the binding at the end of the reveal phase and the premise checks run
     without model calls; a binding model call (skills/.../buttonunmask/plus/bind, bounded to 60 s and one retry)
     only when the memory does not give exactly one cube per named cube or none for a group.

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_bu.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, dump/ep0/ (layout dump, compile inputs/outputs), dump_bind/ep0/ (only if
the binding call is made), record.json (run record, timing, model calls), log.txt, premise_trace.jsonl and
episode.mp4 (front | wrist, every control step) unless --no-video.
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
sys.path.insert(0, str(HERE / "tools" / "buttonunmask"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, parse_packet, write_layout_dump  # noqa: E402
from plus_run_bus import write_wrist_dump  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL = SKILLS / "buttonunmask" / "plus"
TASK = "ButtonUnmask"
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")


def _args(dump_root: Path, extra: dict, retries=None):
    return argparse.Namespace(
        skill=SKILL.resolve(), resets=dump_root.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort="medium", extra_images=extra["extra_images"], extra_text=list(extra["extra_text"]),
        timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)),
        retries=int(os.environ.get("COMPILE_RETRIES", 3)) if retries is None else retries,
        backoff=float(os.environ.get("COMPILE_BACKOFF", 20)))


def compile_bu(dump_root: Path, log):
    """One model call; the cross-check; a second call on a disagreement (its answer is used as given); the
    mechanical decision when no call answers."""
    import compile_codex
    import plus_bind
    d = dump_root / "ep0"
    extra = json.loads((SKILL / "compile.json").read_text())
    args = _args(dump_root, extra)
    wreg = json.loads((d / "wrist_regions.json").read_text())
    t = time.time()
    _, goal, out, u1 = compile_codex.compile_one(args, 0)
    usage = [u1]
    issues = []
    if "error" in out:
        log(f"compile: no model decision ({out}); mechanical decision used")
        final = plus_bind.mechanical_compile(wreg, goal)
        first = out
    else:
        issues = plus_bind.check_compile(out, wreg, goal)
        final, first = out, out
        if issues:
            (d / "compiled.json").replace(d / "compiled_first.json")
            (d / "disagreement.txt").write_text(
                "A mechanical cross-check disagrees with your first answer: " + "; ".join(issues) + ".\n"
                f"Your first answer was: {json.dumps(out)}\nThe check can be wrong. Look at the instruction and the "
                "images again and give your final answer; it is used as given.\n")
            args.extra_text = args.extra_text + ["disagreement.txt"]
            _, _, final, u2 = compile_codex.compile_one(args, 0)
            usage.append(u2)
            if "error" in final:
                log(f"compile: no model decision on the second call ({final}); the first answer is used")
                final = out
    log(f"compile: {time.time() - t:.1f} s, {len(usage)} call(s): button {final.get('button')} targets "
        f"{final.get('targets')}" + (f" (first answer disputed: {issues})" if issues else "")
        + f" | notes {str(final.get('notes', ''))[:160]}")
    c = dict(final, crosscheck={"issues": issues, "usage": usage, "first": first})
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    return c


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000):
    """Run one Plus ButtonUnmask episode under COMPASS2 and return its record (also out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (front | wrist).
        opts: Task options added to the skill's opts.json.
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
    """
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
    tracef = None
    task = None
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
            f"wrist depth {None if p0['wrist_depth'] is None else p0['wrist_depth'].shape} wrist extrinsic "
            f"{'yes' if p0['wrist_extrinsic'] is not None else 'no'} goal {p0['goal']!r} step_limit {p0['step_limit']}")
        log(f"front extrinsic from {p0['extrinsic_source']}: max difference to the RoboMME constant "
            f"{np.abs(p0['extrinsic'] - FRONT_EXTRINSIC).max():.4f}")
        if p0["intrinsics"] is not None and p0["intrinsics"].shape == (3, 3):
            import perception
            perception.K_DEFAULT[:] = p0["intrinsics"]
        ep = PlusEpisode(sim, reply, client, video=video)
        rec["instruction"] = ep.instruction
        rec["step_limit"] = ep.step_limit
        dump_root = out / "dump"
        d = dump_root / "ep0"
        write_layout_dump(d, [], p0, ep.instruction, task=TASK, extra={"source": "plus_sim", "reset_kwargs": reset_kwargs,
                                                                         "step_limit": ep.step_limit})
        write_wrist_dump(d, p0)
        wrist_regions = json.loads((d / "wrist_regions.json").read_text())
        front_regions = json.loads((d / "regions.json").read_text())
        compiled = compile_bu(dump_root, log)
        rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
        rec["compiled"] = compiled
        from tasks.buttonunmask_plus import ButtonUnmaskPlusField
        import plus_bind
        o = json.loads((SKILL / "opts.json").read_text())
        o.update(opts or {})
        tracef = (out / "premise_trace.jsonl").open("a")

        def trace(dct):
            tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

        rebind = plus_bind.model_bind(SKILL / "bind", out / "dump_bind", ep.instruction, log)
        task = ButtonUnmaskPlusField(compiled, wrist_regions, ep.instruction, front_regions=front_regions,
                                     step_limit=ep.step_limit, log=log, trace=trace, rebind=rebind, **o)
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start); target spec "
            f"{task.spec}; button {np.round(task.buttons[0], 3).tolist()}; occluders "
            f"{[np.round(c[0], 3).tolist() for c in task.occluders]}")
        from runtime import run_episode
        res = run_episode(ep, task, mode="field", max_steps=min(max_steps, ep.step_limit or max_steps), log=log)
        rec.update(res)
        rec["bind_calls"] = rebind.calls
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
    print(json.dumps({k: led.get(k) for k in ("presses", "picks", "premise", "binding")}, default=str))


if __name__ == "__main__":
    main()
