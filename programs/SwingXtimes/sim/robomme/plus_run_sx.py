#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus SwingXtimes episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. layout dump of the reset frame: front RGB-D and WRIST RGB-D (the start pose looks down on the whole table),
     region tables and numbered overlays of both (no conditioning video in this task)
  3. compile: the mechanical reading of the scene (tools/swingxtimes/plus_check.scene: the two target disks, the
     cubes, the button, from depth) and of the instruction (colour, n, start side); one model call
     (skills/sim/robomme/swingxtimes/plus) names the cube to carry and the button (wrist region ids) and reads n
     and the start side; a second call only if the cross-check disagrees (its answer is used as given); the
     mechanical decision if no call answers
  4. the frozen policy under tasks/swingxtimes_plus.SwingXtimesPlusField (runtime.run_episode) until the episode
     ends; the disk tracker, the visit ledger and the premise checks run every step without model calls

Variants (COMPASS_SX_VARIANT, else COMPASS_VPO_VARIANT, or run_plus_episode(variant=...)):
  plus  (default, the delivered method) as above
  c1    the Compass1 skill unchanged (skills/sim/robomme/swingxtimes compile with tools/swingxtimes/crosscheck.py,
        tasks/swingxtimes.SwingXtimesField with its gripper term); baseline only

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_sx.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, dump/ep0/ (layout dump, compile inputs/outputs), record.json (run record, timing,
model calls), log.txt, premise_trace.jsonl, episode.mp4 (front | wrist, every control step) unless --no-video.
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
sys.path.insert(0, str(HERE / "tools" / "swingxtimes"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, parse_packet, write_layout_dump  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL_C1 = SKILLS / "swingxtimes"
SKILL = SKILLS / "swingxtimes" / "plus"
TASK = "SwingXtimes"
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")


def _args(skill: Path, dump_root: Path, extra=None, retries=None):
    extra = extra or {}
    return argparse.Namespace(
        skill=skill.resolve(), resets=dump_root.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort="medium", extra_images=list(extra.get("extra_images", [])), extra_text=list(extra.get("extra_text", [])),
        timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)),
        retries=int(os.environ.get("COMPILE_RETRIES", 3)) if retries is None else retries,
        backoff=float(os.environ.get("COMPILE_BACKOFF", 20)))


def write_wrist_dump(d: Path, p0: dict):
    """Wrist region table and overlay of the reset frame (raised regions above the start pose's fingers removed)."""
    from perception import describe, detect_regions, overlay
    K = p0.get("wrist_intrinsics")
    kw = {} if K is None else {"K": np.asarray(K, dtype=float)}
    regs = detect_regions(p0["wrist"], np.asarray(p0["wrist_depth"]).squeeze(), np.asarray(p0["wrist_extrinsic"], dtype=float), **kw)
    regs = [r for r in regs if r.centre[2] < 0.15]
    (d / "wrist_regions.json").write_text(json.dumps([r.to_json() for r in regs], indent=1))
    (d / "wrist_regions.txt").write_text(describe(regs) + "\n")
    overlay(p0["wrist"], regs).save(d / "wrist_overlay.png")
    return [r.to_json() for r in regs]


def compile_plus(dump_root: Path, o, goal: str, log):
    """Scene and instruction readings, one model call, the cross-check, a second call on a disagreement; the
    mechanical decision when no call answers. Returns the binding of the field."""
    import plus_check
    d = dump_root / "ep0"
    rule = plus_check.parse_instruction(goal)
    try:
        sc = plus_check.scene(o, log=log)
    except Exception:
        log(f"scene reading failed: {traceback.format_exc()[-400:]}")
        sc = {"disks": {}, "cubes": [], "button": None, "issues": ["scene reading failed"]}
    try:
        wregs = json.loads((d / "wrist_regions.json").read_text())
    except Exception:
        wregs = []
    (d / "scene.txt").write_text(json.dumps({"disks": {k: np.round(v, 3).tolist() for k, v in sc["disks"].items()},
                                             "cubes": [np.round(c["xy"], 3).tolist() for c in sc["cubes"]],
                                             "button": None if sc["button"] is None else np.round(sc["button"], 3).tolist(),
                                             "issues": sc["issues"], "rule": rule}, indent=1))
    usage, issues, first, out = [], [], None, None
    t = time.time()
    try:
        import compile_codex
        extra = json.loads((SKILL / "compile.json").read_text())
        args = _args(SKILL, dump_root, extra)
        _, _, out, u1 = compile_codex.compile_one(args, 0)
        usage.append(u1)
        first = out
        if "error" in out:
            log(f"compile: no model decision ({str(out)[:200]}); mechanical decision used")
            out = None
        else:
            issues = plus_check.check_compile(out, wregs, goal, sc)
            if issues:
                (d / "compiled.json").replace(d / "compiled_first.json")
                (d / "disagreement.txt").write_text(
                    "A mechanical cross-check disagrees with your first answer: " + "; ".join(issues) + ".\n"
                    f"Your first answer was: {json.dumps(out)}\nThe check can be wrong. Look at the instruction and "
                    "the images again and give your final answer; it is used as given.\n")
                args.extra_text = args.extra_text + ["disagreement.txt"]
                _, _, out2, u2 = compile_codex.compile_one(args, 0)
                usage.append(u2)
                if "error" in out2:
                    log("compile: no model decision on the second call; the first answer is used")
                else:
                    out = out2
    except Exception:
        log(f"compile: model call failed: {traceback.format_exc()[-400:]}")
        out = None
    mech = plus_check.mechanical_compile(goal, sc)
    bind = {"colour": rule["colour"], "n": rule["n"], "start": rule["start"], "disks": sc["disks"],
            "cube_xy": mech["cube_xy"], "button_xy": mech["button_xy"], "source": "mechanical"}
    if out is not None:
        bind["source"] = "model"
        try:
            if int(out.get("repeat", 0)) >= 1:
                bind["n"] = int(out["repeat"])
        except Exception:
            pass
        if str(out.get("start_side", "")).lower() in ("right", "left"):
            bind["start"] = str(out["start_side"]).lower()
        cxy, _ = plus_check.region_xy(wregs, out.get("target_cube"))
        if cxy is not None:
            near = [c["xy"] for c in sc["cubes"] if np.linalg.norm(c["xy"] - cxy) < 0.04]
            bind["cube_xy"] = (min(near, key=lambda c: np.linalg.norm(c - cxy)) if near else cxy).tolist()
        bxy, _ = plus_check.region_xy(wregs, out.get("button"))
        if bxy is not None:
            bind["button_xy"] = (sc["button"] if sc["button"] is not None and np.linalg.norm(sc["button"] - bxy) < 0.04
                                 else bxy).tolist()
    if bind["cube_xy"] is None:
        # last resort: the cube nearest the table centre, or the table centre itself
        cubes = sc["cubes"]
        bind["cube_xy"] = (min(cubes, key=lambda c: np.linalg.norm(c["xy"] - [-0.1, 0]))["xy"].tolist() if cubes
                           else [-0.1, 0.0])
        log("compile: no target cube bound; nearest cube to the table centre used")
    cxy = np.asarray(bind["cube_xy"], dtype=float)
    bind["others"] = [c["xy"].tolist() for c in sc["cubes"] if np.linalg.norm(c["xy"] - cxy) > 0.03]
    bind["disks"] = {k: np.asarray(v, dtype=float).tolist() for k, v in sc["disks"].items()}
    log(f"compile: {time.time() - t:.1f} s, {len(usage)} call(s), source {bind['source']}: colour {bind['colour']} n "
        f"{bind['n']} start {bind['start']} cube {np.round(cxy, 3).tolist()} button "
        f"{None if bind['button_xy'] is None else np.round(bind['button_xy'], 3).tolist()} disks "
        f"{ {k: np.round(v, 3).tolist() for k, v in bind['disks'].items()} } others {len(bind['others'])}"
        + (f" (first answer disputed: {issues})" if issues else "")
        + (f" | notes {str(out.get('notes', ''))[:160]}" if out else ""))
    c = {"bind": bind, "model": out, "crosscheck": {"issues": issues, "usage": usage, "first": first},
         "scene_issues": sc["issues"], "rule": rule}
    (d / "compiled_bind.json").write_text(json.dumps(c, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    return c


def compile_c1(dump_root: Path, log):
    """Compass1: one call on the front frame, its cross-check, a second call on a disagreement."""
    import compile_codex
    import crosscheck
    d = dump_root / "ep0"
    args = _args(SKILL_C1, dump_root)
    t = time.time()
    _, goal, out, u1 = compile_codex.compile_one(args, 0)
    usage = [u1]
    if "error" in out:
        raise RuntimeError(f"no model decision: {out}")
    issues = crosscheck.disagreements(d)
    final = out
    if issues:
        (d / "compiled.json").replace(d / "compiled_first.json")
        (d / "disagreement.txt").write_text(
            "A mechanical cross-check disagrees with your first answer: " + "; ".join(issues) + ".\n"
            f"Your first answer was: {json.dumps(out)}\nThe check can be wrong. Look at the instruction and the images "
            "again and give your final answer; it is used as given.\n")
        args.extra_text = ["disagreement.txt"]
        _, _, final, u2 = compile_codex.compile_one(args, 0)
        usage.append(u2)
        if "error" in final:
            final = out
    log(f"compile (c1): {time.time() - t:.1f} s, {len(usage)} call(s): {final}")
    c = dict(final, crosscheck={"issues": issues, "usage": usage})
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    return c


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None):
    """Run one Plus SwingXtimes episode under COMPASS2 and return its record (also out_dir/record.json).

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

    variant = variant or os.environ.get("COMPASS_SX_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT") or "plus"
    rec = {"reset_kwargs": reset_kwargs, "t_start": time.time(), "task": TASK, "variant": variant}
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
        if p0["intrinsics"] is not None and np.asarray(p0["intrinsics"]).shape == (3, 3):
            import perception
            perception.K_DEFAULT[:] = p0["intrinsics"]
        ep = PlusEpisode(sim, reply, client, video=video)
        rec["instruction"] = ep.instruction
        rec["step_limit"] = ep.step_limit
        log(f"start TCP {np.round(ep.obs.p, 3).tolist()}")
        dump_root = out / "dump"
        d = dump_root / "ep0"
        write_layout_dump(d, [], p0, ep.instruction, task=TASK, extra={"source": "plus_sim", "reset_kwargs": reset_kwargs,
                                                                         "step_limit": ep.step_limit})
        front_regions = json.loads((d / "regions.json").read_text())
        tracef = (out / "premise_trace.jsonl").open("a")

        def trace(dct):
            tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

        if variant == "c1":
            compiled = compile_c1(dump_root, log)
            from tasks.swingxtimes import SwingXtimesField
            o = json.loads((SKILL_C1 / "opts.json").read_text())
            o.update(opts or {})
            task = SwingXtimesField(compiled, front_regions, ep.instruction, **o)
            # PlusEpisode is not runtime.Episode: the Compass1 gripper term goes through the runtime's gripper hook
            task.gripper = lambda ob, cmd, _t=task: (-1.0 if (_t.hold_gripper() and cmd > 0) else cmd)
            rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
        else:
            ok = False
            if p0.get("wrist") is not None and p0.get("wrist_depth") is not None and p0.get("wrist_extrinsic") is not None:
                try:
                    write_wrist_dump(d, p0)
                    ok = True
                except Exception:
                    log(f"wrist dump failed: {traceback.format_exc()[-300:]}")
            if not ok:
                (d / "wrist_regions.json").write_text("[]")
                (d / "wrist_regions.txt").write_text("(no wrist view)\n")
            compiled = compile_plus(dump_root, ep.obs, ep.instruction, log)
            from tasks.swingxtimes_plus import SwingXtimesPlusField
            o = {}
            try:
                o = json.loads((SKILL / "opts.json").read_text())
            except Exception:
                pass
            o.update(opts or {})
            task = SwingXtimesPlusField(compiled["bind"], ep.instruction, step_limit=ep.step_limit, log=log, trace=trace, **o)
            rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
        rec["compiled"] = compiled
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
        for k in ("decisions", "trace"):
            if k in rec and k == "trace":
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
    print(json.dumps({k: led.get(k) for k in ("visits", "grasps", "drops", "premise")}, default=str)[:3000])


if __name__ == "__main__":
    main()
