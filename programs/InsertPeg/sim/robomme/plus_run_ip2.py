#!/usr/bin/env python3
"""Run COMPASS2 on one RoboMME-Plus InsertPeg episode through a PlusSim-like interface.

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start; skipped with --no-reset when the caller has reset already)
  2. read the conditioning video (frames(): front and wrist RGB-D and the robot's readings of every frame), write the
     layout dump (dump/ep0/, the files of Compass1's prepare step)
  3. evidence tool tools/insertpeg/ip_video.py on the robot's readings in the video (no model call): the grasp
     pose, the lift, the push line (direction, start, end, height, hand yaw), the side; scene premise: the reset
     layout is the video's start layout (peg-height pixels around the grasp point, front depth)
  4. the frozen policy under tasks/insertpeg_plus.InsertPegPlusField (runtime.run_episode) until the episode ends:
     the policy grasps the demonstrated end inside a small workspace (field grasp at the video pose as the ladder's
     last level), then the field lifts, turns, carries, descends and pushes the peg along the video's line, corrected
     for the execution grasp. Premises are checked every step without model calls.
  Degradation: video evidence not usable -> the Compass1 compile (one model call on the contact sheet and the
  demonstration evidence, cross-check, second call on a dispute) and the Compass1 field; that failing too -> the
  policy with the task prompt until the step limit. Nothing raises out of the episode.

Variants (COMPASS_IP_VARIANT or run_plus_episode(variant=...)):
  plus  (default, the delivered method) as above
  c1    the Compass1 skill unchanged (skills/sim/robomme/insertpeg, tasks/insertpeg.InsertPegField); baseline only

Usage (development harness):
  PLUS_SIM_SOCKET=... PLUS_SIM_TOOLS=<dir of plus_sim.py> COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run_ip.py --seed <training seed> --revision <code commit> --out <dir>
Library use (evaluator): run_plus_episode(sim, out_dir, reset_kwargs={...}).

Writes into <out>: packet_reset.json, packet_frames.json, dump/ep0/, evidence.json, record.json, log.txt,
episode.mp4 (front | wrist) and full_episode.mp4 (conditioning video with a red border, then the execution).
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
sys.path.insert(0, str(HERE / "tools" / "insertpeg"))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, front_wrist, parse_packet, write_layout_dump  # noqa: E402
from plus_run_vus import _args, fetch_video  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))
SKILL_C1 = SKILLS / "insertpeg"
SKILL = SKILLS / "insertpeg" / "plus"
TASK = "InsertPeg"
# the wording pi0.5 was trained on (original RoboMME InsertPeg); the Plus wording means the same
POLICY_PROMPT = ("watch the video carefully, then grasp the same end of the same peg you've picked before and insert "
                 "it into the same side of the box")
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")


def compile_c1(dump_root: Path, log):
    """Compass1 compile: demonstration evidence tool, one model call, crosscheck.py, a second call on a dispute."""
    import compile_codex
    d = dump_root / "ep0"
    t = time.time()
    p = subprocess.run([sys.executable, str(HERE / "tools" / "insertpeg" / "demo_evidence.py"), str(d)],
                       capture_output=True, text=True, cwd=str(HERE))
    log(f"evidence (c1): {time.time() - t:.1f} s; {(p.stdout + p.stderr)[-300:]!r}")
    extra = json.loads((SKILL_C1 / "compile.json").read_text())
    args = _args(SKILL_C1, dump_root, extra)
    _, goal, out, u1 = compile_codex.compile_one(args, 0)
    usage = [u1]
    if "error" in out:
        raise RuntimeError(f"no model decision: {out}")
    subprocess.run([sys.executable, str(HERE / "tools" / "insertpeg" / "crosscheck.py"), str(dump_root), "0-0"],
                   capture_output=True, text=True, cwd=str(HERE))
    final, bad = out, (d / "disagreement.txt").exists() and (d / "disagreement.txt").stat().st_size > 0
    if bad:
        (d / "compiled.json").replace(d / "compiled_first.json")
        args.extra_text = list(args.extra_text) + ["disagreement.txt"]
        _, _, final, u2 = compile_codex.compile_one(args, 0)
        usage.append(u2)
        if "error" in final:
            raise RuntimeError(f"no model decision on the second call: {final}")
    log(f"compile (c1): {time.time() - t:.1f} s: grasp {final.get('grasp_end')} side {final.get('side')}"
        + (" (second call after a dispute)" if bad else "") + f" | notes {str(final.get('notes', ''))[:140]}")
    c = dict(final, crosscheck={"disputed": bool(bad), "usage": usage, "first": out})
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    return c


def scene_shift(vid, p0, ev, log):
    """Premise: the reset layout is the video's start layout. Shift (dx, dy) of the peg-height pixels around the grasp
    point between the first video frame and the reset frame (front depth); (0, 0) when they agree or cannot be read."""
    try:
        from perception import backproject
        g = np.asarray(ev["grasp"]["p"], float)

        def blob(f):
            w = backproject(np.asarray(f["depth"]), np.asarray(f["extrinsic"], float))
            m = np.isfinite(w[..., 2]) & (w[..., 2] > 0.004) & (w[..., 2] < 0.035) & \
                (np.linalg.norm(w[..., :2] - g[:2], axis=-1) < 0.05)
            return w[m][:, :2] if m.sum() >= 15 else None
        a, b = blob(vid[0]), blob(p0)
        if a is None or b is None:
            log("scene premise: peg pixels around the grasp point not seen (no shift applied)")
            return (0.0, 0.0), "unseen"
        d = b.mean(0) - a.mean(0)
        if np.linalg.norm(d) < 0.004:
            return (0.0, 0.0), "same"
        if np.linalg.norm(d) < 0.04:
            log(f"scene premise: the pegs around the grasp point moved by ({d[0]:+.3f},{d[1]:+.3f}) m; grasp and "
                f"push moved with them")
            return (float(d[0]), float(d[1])), "shifted"
        log(f"scene premise: large change around the grasp point ({np.linalg.norm(d):.3f} m); no shift applied")
        return (0.0, 0.0), "changed"
    except Exception as exc:          # noqa: BLE001
        log(f"scene premise not checked: {exc!r}")
        return (0.0, 0.0), "error"


def self_checks(ev, p0):
    """Common-sense checks of the video evidence against itself and the reset frame (no model call).
    Returns the list of failed checks (empty: the evidence is used as it is)."""
    bad = []
    g, P = ev["grasp"], ev["push"]
    if not g["p"][2] < 0.035:
        bad.append(f"grasp TCP high ({g['p'][2]:.3f} m)")
    if not 0.002 < g.get("finger_held", 0.0) < 0.025:
        bad.append(f"held finger opening {g.get('finger_held')}")
    if not 0.015 < P["z"] < 0.15:
        bad.append(f"push height {P['z']:.3f} m")
    if not 0.025 < P["length"] < 0.25:
        bad.append(f"push length {P['length']:.3f} m")
    try:
        from perception import backproject
        w = backproject(np.asarray(p0["depth"]), np.asarray(p0["extrinsic"], float))
        z = w[..., 2]
        ok = np.isfinite(z)
        near = ok & (z > 0.004) & (z < 0.035) & (np.linalg.norm(w[..., :2] - np.asarray(g["p"][:2]), axis=-1) < 0.04)
        if near.sum() < 15:
            bad.append(f"no peg at the video grasp point in the reset frame ({int(near.sum())} px)")
        ahead = np.asarray(P["end"]) + 0.06 * np.asarray(P["u"])
        tall = ok & (z > 0.04) & (z < 0.2) & (np.linalg.norm(w[..., :2] - ahead, axis=-1) < 0.1)
        if tall.sum() < 30:
            bad.append(f"no box ahead of the video push ({int(tall.sum())} px)")
    except Exception as exc:          # noqa: BLE001
        bad.append(f"scene check failed {exc!r}")
    return bad


def build_plus_field(ep, p0, vid, d, dump_root, regions, opts, log, rec):
    """Video evidence -> InsertPegPlusField; ladder: Compass1 compile + field; then None (policy alone)."""
    from ip_video import evidence, summary
    o = {}
    if (SKILL / "opts.json").exists():
        o.update(json.loads((SKILL / "opts.json").read_text()))
    o.update(opts or {})
    ev = evidence(vid)
    (d / "evidence.json").write_text(json.dumps(ev, indent=1, default=float))
    log(summary(ev))
    rec["evidence"] = {k: ev.get(k) for k in ("ok", "why", "side", "turn")}
    if ev.get("ok"):
        bad = self_checks(ev, p0)
        rec["evidence"]["self_checks"] = bad
        if bad:
            # uncertain evidence: the model answers from the contact sheet before the grasp end and side are used
            log(f"video evidence uncertain ({'; '.join(bad)}): model check (Compass1 compile)")
            try:
                c = compile_c1(dump_root, log)
                rec["compile_calls"] = len(c["crosscheck"]["usage"])
                gx = c.get("grasp_xy") or [1e3, 1e3]
                agree = c.get("side") == ev["side"] and np.linalg.norm(np.asarray(gx[:2]) - np.asarray(ev["grasp"]["p"][:2])) < 0.03
                rec["evidence"]["model_agrees"] = bool(agree)
                if not agree:
                    rec["fallbacks"].append("model disagrees with the video evidence: Compass1 field on the model answer")
                    from tasks.insertpeg import InsertPegField
                    c1o = json.loads((SKILL_C1 / "opts.json").read_text())
                    return InsertPegField(c, regions, ep.instruction, **c1o), dict(c, source="c1 compile (disagreement)")
                log("model agrees with the video evidence")
            except Exception as exc:          # noqa: BLE001
                log(f"model check failed ({exc!r}); the video evidence is used")
                rec["fallbacks"].append("model check failed: video evidence used unconfirmed")
        shift, how = scene_shift(vid, p0, ev, log)
        rec["scene_premise"] = how
        from tasks.insertpeg_plus_ip2 import InsertPegPlusField, InsertPegPlusTask
        f = InsertPegPlusField(ev, ep, ep.instruction, o.pop("policy_prompt", POLICY_PROMPT), log=log, shift=shift, **o)
        return InsertPegPlusTask(f), {"source": "video evidence", "side": ev["side"], "shift": shift}
    rec["fallbacks"].append("video evidence not usable: Compass1 compile (model) and field")
    try:
        compiled = compile_c1(dump_root, log)
        rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
        from tasks.insertpeg import InsertPegField
        c1o = json.loads((SKILL_C1 / "opts.json").read_text())
        return InsertPegField(compiled, regions, ep.instruction, **c1o), dict(compiled, source="c1 compile")
    except Exception as exc:          # noqa: BLE001
        rec["fallbacks"].append(f"Compass1 compile failed ({exc!r}): the policy with the task prompt")
        log(f"Compass1 compile failed: {exc!r}")
        return None, {"source": "policy only"}


def run_plus_episode(sim, out_dir, reset_kwargs=None, client=None, video=True, opts=None, max_steps=4000, variant=None,
                     full_video=None):
    """Run one Plus InsertPeg episode under COMPASS2 and return its record (also out_dir/record.json).

    Args:
        sim: PlusSim-like object (status/reset/observe/frames/step/close).
        out_dir: Output directory of this episode.
        reset_kwargs: Arguments of sim.reset (a counted start), or None if the caller has reset already.
        client: Policy client (default: the pi0.5 websocket server at 127.0.0.1:COMPASS_POLICY_PORT, 8001).
        video: Save episode.mp4 (front | wrist).
        opts: Task options added to skills/sim/robomme/insertpeg/plus/opts.json.
        max_steps: Safety cap of the runner; the episode's own step limit ends it first.
        variant: "plus" (default) or "c1" (Compass1 baseline); default from COMPASS_IP_VARIANT.
        full_video: Also save full_episode.mp4 (default: with video).
    """
    variant = variant or os.environ.get("COMPASS_IP_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT") or "plus"
    full_video = video if full_video is None else full_video
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    rec = {"reset_kwargs": reset_kwargs, "t_start": time.time(), "task": TASK, "variant": variant, "fallbacks": [],
           "compile_calls": 0}
    ep = None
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
        log(f"parsed: goal {p0['goal']!r} step_limit {p0['step_limit']} "
            f"tcp {None if p0['eef'] is None else np.round(p0['eef'][:3], 3).tolist()}")
        log(f"front extrinsic from {p0['extrinsic_source']}: max difference to the RoboMME constant "
            f"{np.abs(p0['extrinsic'] - FRONT_EXTRINSIC).max():.4f}")
        if p0["intrinsics"] is not None and p0["intrinsics"].shape == (3, 3):
            import perception
            perception.K_DEFAULT[:] = p0["intrinsics"]
        t = time.time()
        try:
            vid, raw_first = fetch_video(sim, log=log)
            (out / "packet_frames.json").write_text(json.dumps(describe_packet(raw_first), indent=1))
        except Exception as exc:          # noqa: BLE001
            vid = []
            rec["fallbacks"].append("video not read")
            log(f"video not read: {exc!r}")
        log(f"video: {len(vid)} frames in {time.time() - t:.1f} s")
        ep = PlusEpisode(sim, reply, client, video=video)
        rec["instruction"] = ep.instruction
        rec["step_limit"] = ep.step_limit
        dump_root = out / "dump"
        d = dump_root / "ep0"
        regions = None
        try:
            write_layout_dump(d, vid, p0, ep.instruction, task=TASK, extra={"source": "plus_sim", "reset_kwargs": reset_kwargs,
                                                                             "step_limit": ep.step_limit})
            regions = json.loads((d / "regions.json").read_text())
        except Exception as exc:          # noqa: BLE001
            d.mkdir(parents=True, exist_ok=True)
            log(f"layout dump not written: {exc!r}")
        task, compiled = None, {}
        try:
            if variant == "c1":
                compiled = compile_c1(dump_root, log)
                rec["compile_calls"] = len(compiled["crosscheck"]["usage"])
                from tasks.insertpeg import InsertPegField
                o = json.loads((SKILL_C1 / "opts.json").read_text())
                o.update(opts or {})
                task = InsertPegField(compiled, regions, ep.instruction, **o)
            else:
                task, compiled = build_plus_field(ep, p0, vid, d, dump_root, regions, opts, log, rec)
        except Exception as exc:          # noqa: BLE001
            rec["fallbacks"].append(f"no field built ({exc!r}): the policy with the task prompt")
            log(f"no field built: {exc!r}\n{traceback.format_exc()}")
        rec["compiled"] = compiled
        if not full_video:
            vid = []
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start)")
        from runtime import run_episode
        from tasks.plus_fallback import PolicyTask, SafeTask
        limit = min(max_steps, ep.step_limit or max_steps)
        mk = lambda why="": PolicyTask(POLICY_PROMPT, ep.obs.p, why=why)   # noqa: E731
        safe = SafeTask(task, lambda: mk("field exception"), log=log, fallbacks=rec["fallbacks"]) if task is not None \
            else mk("no field")
        res = None
        for attempt in range(3):
            try:
                r = run_episode(ep, safe, mode="field", max_steps=limit, log=log)
                res = r if res is None else dict(r, steps=ep.steps, events=res["events"] + r["events"])
                break
            except Exception as exc:          # noqa: BLE001
                rec["fallbacks"].append(f"runtime exception at step {ep.steps}: policy with the task prompt")
                log(f"runtime exception at step {ep.steps}: {exc!r}\n{traceback.format_exc()}")
                if getattr(ep, "terminal", False) or ep.steps >= limit:
                    break
                safe = mk(repr(exc))
        rec.update(res or {"status": ep.status, "steps": ep.steps})
        rec["final_packet"] = {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                               for k, v in ep.last_packet.items()
                               if k in ("terminated", "truncated", "status", "success", "failure_reason", "error_message")}
        rec["error_messages"] = ep.errors
        log(f"episode ended: status {ep.status} steps {ep.steps} final {rec['final_packet']}")
    except Exception as exc:          # noqa: BLE001
        rec.update(status="error", error=repr(exc), traceback=traceback.format_exc())
        log(rec["traceback"])
    finally:
        rec["t_end"] = time.time()
        (out / "record.json").write_text(json.dumps(rec, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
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
            except Exception as exc:          # noqa: BLE001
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
    print(json.dumps({k: led.get(k) for k in ("grasps", "field_grasps", "pushes", "retries", "lost")}, default=str))


if __name__ == "__main__":
    main()
