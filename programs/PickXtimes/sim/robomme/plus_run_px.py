#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus PickXtimes episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. layout dump of the reset frame (front RGB-D, region table, numbered overlay; no conditioning video in this task)
  3. compile without a model call: N and the cube colour from the instruction (tasks/pickxtimes_plus.parse_task; one
     model call, skills/sim/robomme/pickxtimes/plus, only if the wording is not understood); the target cube, the other
     cubes, the button and the target disk from the reset frame (front + wrist RGB-D); the Compass1 compile call
     (skills/sim/robomme/pickxtimes) names the target cube or the button only if vision does not find them
  4. the frozen policy under tasks/pickxtimes_plus.PickXtimesPlusField (runtime.run_episode) until the episode ends; the
     disk tracker (tasks/plus_target.py), the cube detector, the placement ledger and the premise checks run every step
     without model calls

Variants (COMPASS_PX_VARIANT or run_plus_episode(variant=...)):
  plus  (default, the delivered method) as above
  c1    the Compass1 skill unchanged (skills/sim/robomme/pickxtimes compile with tools/pickxtimes/crosscheck.py,
        tasks/pickxtimes.PickXtimesField); baseline only

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_px.py --seed <training seed> --revision <code commit> --out <dir>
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
sys.path.insert(0, str(HERE / "tools" / "pickxtimes"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, parse_packet, write_layout_dump  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL_C1 = SKILLS / "pickxtimes"
SKILL = SKILLS / "pickxtimes" / "plus"
TASK = "PickXtimes"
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
    import importlib.util
    # by path: other tools directories on sys.path have a crosscheck module of their own
    spec = importlib.util.spec_from_file_location("px_crosscheck", HERE / "tools" / "pickxtimes" / "crosscheck.py")
    crosscheck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(crosscheck)
    d = dump_root / "ep0"
    args = _args(SKILL_C1, dump_root)
    t = time.time()
    _, goal, out, u1 = compile_codex.compile_one(args, 0)
    usage = [u1]
    if "error" in out:
        raise RuntimeError(f"no model decision: {out}")
    reg = {r["id"]: r for r in json.loads((d / "regions.json").read_text())}
    instr = json.loads((d / "meta.json").read_text())["task_goal"][0]
    dis = crosscheck.check(out, reg, instr)
    final = out
    if dis:
        (d / "disagreement.txt").write_text("A mechanical check disagrees with a first decision for this episode (it can "
                                            "be wrong too; decide again from the images):\n" + "".join(f"- {x}\n" for x in dis)
                                            + f"First decision: {json.dumps(out)}\n")
        (d / "compiled.json").replace(d / "compiled_first.json")
        args.extra_text = ["disagreement.txt"]
        _, _, final, u2 = compile_codex.compile_one(args, 0)
        usage.append(u2)
        if "error" in final:
            raise RuntimeError(f"no model decision on the second call: {final}")
    log(f"compile (c1): {time.time() - t:.1f} s, {len(usage)} call(s): cube {final.get('target_cube')} disk "
        f"{final.get('place_target')} button {final.get('button')} repeat {final.get('repeat')} | notes "
        f"{str(final.get('notes', ''))[:140]}")
    c = dict(final, crosscheck={"issues": dis, "usage": usage, "first": out})
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    return c


def compile_task(d: Path, instruction: str, log, calls):
    """N and the colour from the instruction; one model call (skills/.../pickxtimes/plus) only when not understood."""
    from tasks.pickxtimes_plus import HUES, parse_task
    n, colour = parse_task(instruction)
    if n is not None:
        return n, colour, "instruction"
    sys.path.insert(0, str(HERE / "tools" / "videounmaskswap"))
    import vus_compile
    t0 = time.time()
    ans, usage = vus_compile.model_call(d, (SKILL / "compile_prompt.md").read_text(), f"Instruction: {instruction}\n", [],
                                        SKILL / "compiled.schema.json", "compile")
    calls.append({"kind": "compile", "wall_s": round(time.time() - t0, 1), "answer": ans, "usage": usage})
    log(f"compile model call: {ans}")
    try:
        c = str(ans.get("colour", colour)).lower()
        return max(1, int(ans["repeat"])), (c if c in HUES else colour), "model"
    except Exception:
        return 5, colour, "default"


def scene_from_vision(o, colour, log):
    """Target cube, other cubes, button and disk from one observation (front + wrist RGB-D)."""
    from tasks.pickxtimes_plus import HUES, cube_hue, detect_cubes, find_button
    from tasks.plus_objects import _hue_dist
    button = None
    try:
        button = find_button(o)
    except Exception as exc:
        log(f"button detection failed: {exc!r}")
    hue = cube_hue(colour)
    allc = detect_cubes(o, None, button)
    # per colour as well: touching cubes of different colours merge into one blob without the hue restriction
    tgt = detect_cubes(o, hue, button) if hue is not None else []
    tgt = [d for d in tgt if _hue_dist(np.array(d["hue"]), hue) < 40] or \
        [d for d in allc if _hue_dist(np.array(d["hue"]), hue) < 40]
    if not tgt and allc:
        best = min(allc, key=lambda d: float(_hue_dist(np.array(d["hue"]), hue)))
        if float(_hue_dist(np.array(best["hue"]), hue)) < 60:
            tgt = [best]
    cube = None
    if tgt:
        t = max(tgt, key=lambda d: d.get("area", 0))
        cube, hue = np.asarray(t["xy"], float), float(t["hue"])
    others = []
    for name, h in HUES.items():
        if name in ("orange", "cyan", "violet", "magenta", "pink", "purple") or (cube is not None and _hue_dist(np.array(h), hue) < 40):
            continue
        for d in detect_cubes(o, h, button):
            xy = np.asarray(d["xy"], float)
            if _hue_dist(np.array(d["hue"]), h) < 40 and all(np.linalg.norm(xy - c) > 0.03 for c in others) and \
                    (cube is None or np.linalg.norm(xy - cube) > 0.03):
                others.append(xy)
    if not others:
        others = [np.asarray(d["xy"], float) for d in allc if cube is None or np.linalg.norm(d["xy"] - cube) > 0.03]
    return {"cube": cube, "hue": hue, "others": others, "button": button, "n_cubes": len(allc)}


def button_from_regions(regions, disk_xy=None):
    """The button cap from the layout dump's regions when the grey-structure detector misses it: a white/grey raised
    region about 4 x 4 x 3.5 cm (cubes are 4 cm and coloured; the disk is flat). None if there is not exactly one."""
    c = []
    for r in regions:
        try:
            if r.get("kind") != "raised" or r.get("colour") not in ("white", "grey", "gray", "silver"):
                continue
            z, he = float(r["centre"][2]), np.asarray(r["half_extent"], float)
            if 0.02 <= z <= 0.05 and 0.012 <= he[0] <= 0.03 and 0.012 <= he[1] <= 0.03 and he[2] >= 0.012:
                c.append(np.asarray(r["centre"][:2], float))
        except Exception:
            continue
    return c[0] if len(c) == 1 else None


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None):
    """Run one Plus PickXtimes episode under COMPASS2 and return its record (also out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (front | wrist).
        opts: Task options added to the skill's opts.json.
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
        variant: "plus" (default) or "c1" (Compass1 baseline); default from COMPASS_PX_VARIANT.
    """
    variant = variant or os.environ.get("COMPASS_PX_VARIANT", "plus")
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
            from tasks.pickxtimes import PickXtimesField
            o = json.loads((SKILL_C1 / "opts.json").read_text())
            o.update(opts or {})
            task = PickXtimesField(compiled, regions, ep.instruction, **o)
        else:
            from tasks.pickxtimes_plus import PickXtimesPlusField
            from tasks.plus_target import DiskTracker
            t = time.time()
            n, colour, how = compile_task(d, ep.instruction, log, calls)
            scene = scene_from_vision(ep.obs, colour, log)
            if scene["button"] is None:
                b = button_from_regions(regions, disk_xy=None)
                if b is not None:
                    scene["button"] = b
                    log(f"button from the layout regions (white raised box): {np.round(b, 3).tolist()}")
            disk = DiskTracker(log=log)
            disk.observe(ep.obs)
            reg = {r["id"]: r for r in regions}
            c1 = {}
            if scene["cube"] is None or disk.xy is None:
                # vision did not find the target cube or the disk: the Compass1 compile call names them
                log(f"scene: cube {scene['cube']} disk {disk.xy}: Compass1 compile call for the layout")
                try:
                    c1 = compile_c1(dump_root, log)
                    calls.append({"kind": "layout", "usage": c1["crosscheck"]["usage"]})
                except Exception as exc:
                    log(f"layout compile failed: {exc!r}")
                if scene["cube"] is None and c1.get("target_cube") in reg:
                    scene["cube"] = np.array(reg[c1["target_cube"]]["centre"][:2])
                if scene["button"] is None and c1.get("button") in reg:
                    scene["button"] = np.array(reg[c1["button"]]["centre"][:2])
                if scene["cube"] is None:
                    scene["cube"] = np.array([-0.1, 0.0])       # last resort: the cube region centre; vision re-localises
            rec["compile_calls"] = len([c for c in calls if c["kind"] == "compile"])

            def resolve_button(field):
                """The Compass1 compile call names the button (used once, only if vision never found it)."""
                cc = c1 or compile_c1(dump_root, log)
                calls.append({"kind": "button", "usage": cc.get("crosscheck", {}).get("usage")})
                b = cc.get("button")
                return None if b not in reg else np.array(reg[b]["centre"][:2])

            compiled = {"repeat": n, "colour": colour, "from": how, "hue": scene["hue"],
                        "cube": np.round(scene["cube"], 4).tolist(),
                        "others": [np.round(c, 4).tolist() for c in scene["others"]],
                        "button": None if scene["button"] is None else np.round(scene["button"], 4).tolist(),
                        "disk": None if disk.xy is None else np.round(disk.xy, 4).tolist()}
            (d / "compiled.json").write_text(json.dumps(compiled, indent=1, default=str))
            log(f"compile: {time.time() - t:.1f} s: {n} placements ({how}), {colour} cube (hue {scene['hue']:.0f}) at "
                f"{compiled['cube']}; {len(scene['others'])} other cubes {compiled['others']}; button {compiled['button']}; "
                f"disk {compiled['disk']}")
            o = json.loads((SKILL / "opts.json").read_text())
            o.update(opts or {})
            tracef = (out / "premise_trace.jsonl").open("a")

            def trace(dct):
                tracef.write(json.dumps(dct, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

            task = PickXtimesPlusField(n, colour, ep.instruction, home=ep.obs.p, cube=scene["cube"], others=scene["others"],
                                       button=scene["button"], disk=disk, hue=scene["hue"], step_limit=ep.step_limit,
                                       log=log, trace=trace, resolve_button=resolve_button, **o)
            task.ep = ep
            task.cube_seen = 0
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
    print(json.dumps({k: led.get(k) for k in ("count", "repeat", "premise", "pressed_early")}, default=str))


if __name__ == "__main__":
    main()
