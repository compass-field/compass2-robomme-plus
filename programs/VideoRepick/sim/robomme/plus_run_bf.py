#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus BinFill episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. layout dump of the reset frame (front RGB-D, region table, numbered overlay; no conditioning video in this task)
  3. compile: the requested count per colour from the instruction (tasks/binfill_plus.parse_counts; one model call,
     skills/sim/robomme/binfill/plus, only if the wording is not understood); the bin, the button and the board from
     the reset frame (tasks/binfill_plus.parse_scene; the Compass1 compile call names them only if that fails)
  4. the frozen policy under tasks/binfill_plus.BinFillPlusField (runtime.run_episode) until the episode ends; the
     conveyor tracker (tasks/plus_conveyor.py), the counts and the premise checks run every step without model calls

Variants (COMPASS_BF_VARIANT or run_plus_episode(variant=...)):
  plus  (default, the delivered method) as above
  c1    the Compass1 skill unchanged (skills/sim/robomme/binfill compile with tools/binfill/crosscheck.py,
        tasks/binfill.BinFillField); baseline only

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_bf.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}) with any object that has
status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, dump/ep0/ (layout dump, compile inputs/outputs), record.json (run record, timing,
model calls), log.txt, premise_trace.jsonl (plus), episode.mp4 (front | wrist, every control step) unless --no-video.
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
sys.path.insert(0, str(HERE / "tools" / "binfill"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, parse_packet, write_layout_dump  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL_C1 = SKILLS / "binfill"
SKILL = SKILLS / "binfill" / "plus"
TASK = "BinFill"
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")


def _args(skill: Path, dump_root: Path, retries=None):
    return argparse.Namespace(
        skill=skill.resolve(), resets=dump_root.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort="medium", extra_images=[], extra_text=[], timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)),
        retries=int(os.environ.get("COMPILE_RETRIES", 3)) if retries is None else retries,
        backoff=float(os.environ.get("COMPILE_BACKOFF", 20)))


def compile_c1(dump_root: Path, log):
    """Compass1 compile: one model call on the reset frame's region table, crosscheck.py, a second call on a dispute."""
    import compile_codex
    import crosscheck
    d = dump_root / "ep0"
    args = _args(SKILL_C1, dump_root)
    t = time.time()
    _, goal, out, u1 = compile_codex.compile_one(args, 0)
    usage = [u1]
    if "error" in out:
        raise RuntimeError(f"no model decision: {out}")
    dis = crosscheck.disagreements(d)
    final = out
    if dis:
        first = (d / "compiled.json").read_text()
        (d / "disagreement.txt").write_text("A mechanical cross-check disagrees with your first answer: " + "; ".join(dis)
                                            + f".\nYour first answer was: {first.strip()}\nThe check can be wrong. Look at "
                                            "the instruction and the images again and give your final answer; it is used "
                                            "as given.\n")
        (d / "compiled.json").replace(d / "compiled_first.json")
        args.extra_text = ["disagreement.txt"]
        _, _, final, u2 = compile_codex.compile_one(args, 0)
        usage.append(u2)
        if "error" in final:
            raise RuntimeError(f"no model decision on the second call: {final}")
    log(f"compile (c1): {time.time() - t:.1f} s, {len(usage)} call(s): counts {final.get('counts')} bin {final.get('bin')} "
        f"hole {final.get('bin_hole')} button {final.get('button')} | notes {str(final.get('notes', ''))[:140]}")
    c = dict(final, crosscheck={"issues": dis, "usage": usage, "first": out})
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    return c


def compile_counts(d: Path, instruction: str, log, calls):
    """Counts from the instruction; one model call (skills/.../binfill/plus) only when the wording is not understood."""
    from tasks.binfill_plus import parse_counts
    c = parse_counts(instruction)
    if c is not None:
        return c, "instruction"
    sys.path.insert(0, str(HERE / "tools" / "videounmaskswap"))
    import vus_compile
    t0 = time.time()
    ans, usage = vus_compile.model_call(d, (SKILL / "compile_prompt.md").read_text(), f"Instruction: {instruction}\n", [],
                                        SKILL / "compiled.schema.json", "compile")
    calls.append({"kind": "compile", "wall_s": round(time.time() - t0, 1), "answer": ans, "usage": usage})
    log(f"compile model call: {ans}")
    try:
        out = {}
        for e in ans["counts"]:
            if int(e["count"]) > 0:
                out[str(e["colour"]).lower()] = out.get(str(e["colour"]).lower(), 0) + int(e["count"])
        if out:
            return out, "model"
    except Exception:
        pass
    raise RuntimeError(f"the requested counts could not be read from {instruction!r}")


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None):
    """Run one Plus BinFill episode under COMPASS2 and return its record (also out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (front | wrist).
        opts: Task options added to the skill's opts.json.
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
        variant: "plus" (default) or "c1" (Compass1 baseline); default from COMPASS_BF_VARIANT.
    """
    variant = variant or os.environ.get("COMPASS_BF_VARIANT", "plus")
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
        regions = json.loads((d / "regions.json").read_text())
        calls = []
        rec["model_calls"] = calls
        if variant == "c1":
            compiled = compile_c1(dump_root, log)
            rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
            from tasks.binfill import BinFillField
            o = json.loads((SKILL_C1 / "opts.json").read_text())
            o.update(opts or {})
            task = BinFillField(compiled, regions, ep.instruction, **o)
        else:
            from tasks.binfill_plus import BinFillPlusField, parse_scene
            t = time.time()
            counts, how = compile_counts(d, ep.instruction, log, calls)
            scene = parse_scene(ep.obs)
            if scene["bin"] is None or scene["button"] is None:
                # the mechanical scene reading failed: the Compass1 compile call names the bin and the button
                log(f"scene: bin {scene['bin']} button {scene['button']}: Compass1 compile call for the layout")
                c1 = compile_c1(dump_root, log)
                calls.append({"kind": "layout", "usage": c1["crosscheck"]["usage"]})
                reg = {r["id"]: r for r in regions}
                if scene["bin"] is None and c1.get("bin") in reg:
                    scene["bin"] = np.array(reg[c1["bin"]]["centre"][:2])
                    scene["bin_top"] = max(float(reg[c1["bin"]]["top_z"]), 0.03)
                    scene["exclude"].append((scene["bin"], 0.085))
                if scene["button"] is None and c1.get("button") in reg:
                    scene["button"] = np.array(reg[c1["button"]]["centre"][:2])
                    scene["exclude"].append((scene["button"], 0.04))
            rec["compile_calls"] = len([c for c in calls if c["kind"] == "compile"])
            compiled = {"counts": counts, "counts_from": how,
                        "bin": None if scene["bin"] is None else np.round(scene["bin"], 4).tolist(),
                        "bin_top": scene["bin_top"], "bin_from": scene["bin_from"],
                        "button": None if scene["button"] is None else np.round(scene["button"], 4).tolist(),
                        "board": scene["board"], "board_top": scene["board_top"]}
            (d / "compiled.json").write_text(json.dumps(compiled, indent=1, default=str))
            log(f"compile: {time.time() - t:.1f} s: counts {counts} ({how}); bin {compiled['bin']} top "
                f"{scene['bin_top']:.3f} ({scene['bin_from']}); button {compiled['button']}; board {scene['board']}")
            o = json.loads((SKILL / "opts.json").read_text())
            o.update(opts or {})
            tracef = (out / "premise_trace.jsonl").open("a")

            def trace(dct):
                tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

            task = BinFillPlusField(counts, ep.instruction, scene, home=ep.obs.p, step_limit=ep.step_limit, log=log,
                                    trace=trace, **o)
            task.ep = ep
        rec["compiled"] = compiled
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start); step limit {ep.step_limit}")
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
    print(json.dumps({k: led.get(k) for k in ("confirmed", "placed", "premise", "discards")}, default=str))


if __name__ == "__main__":
    main()
