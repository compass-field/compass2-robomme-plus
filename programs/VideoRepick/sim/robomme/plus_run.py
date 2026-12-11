#!/usr/bin/env python3
"""Run Compass2 on one RoboMME-Plus episode of a registered task through a PlusSim-like interface (task-agnostic).

One call = one episode, everything inside the same simulator start:

  1. reset (a counted start on the Plus training sim; skipped with --no-reset when the caller has reset already)
  2. read the conditioning video (frames()), write the layout dump (dump/ep0/)
  3. build the task field: the registry entry's build_plus(ctx) (tasks/registry.py). It runs the task's evidence
     tools, makes the compile call(s) it needs through ctx.compile(), and returns a field. Any exception -> the
     policy continues alone with the instruction (tasks/safe_field.py); the episode never ends without acting.
  4. run the frozen policy under the field (runtime.run_episode) until the episode ends; the field checks its
     premises every step (tasks/premises.py) and rebuilds through ctx.rebuild() only where one breaks.

Usage:
  PLUS_SIM_SOCKET=<dev dir>/run/sim.sock PLUS_SIM_TOOLS=<dev dir>/tools COMPASS_LLM_BROKER=http://127.0.0.1:8770 \\
  $PY plus_run.py --task <Task> --seed <training seed> --revision <code commit> --out <dir>      # COUNTS ONE START
  ... --arm policy   the bare policy with the instruction through the same pipeline (no field, no model call)
Library use (evaluator, fake harness): run_plus_episode(sim, out_dir, task=..., reset_kwargs={...}) with any object
that has status/reset/observe/frames/step/close.

Writes into <out>: packet_reset.json, packet_frames.json, dump/ep0/ (layout dump and the task's compile files),
rebuild<k>/ (rebuild dumps), record.json (run record + timing, model calls, ledger), log.txt, premise_trace.jsonl,
episode.mp4 (front | wrist) and conditioning.mp4 unless --no-video.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from plus_episode import FRONT_EXTRINSIC, PlusEpisode, describe_packet, fetch_video, parse_packet, write_layout_dump  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[1] / "skills" / "sim" / "robomme"))


def _jsonable(x):
    return x.tolist() if hasattr(x, "tolist") else str(x)


@dataclass
class PlusContext:
    """Everything build_plus(ctx) gets. The field keeps ctx to log, trace and call the model later."""
    task: str
    spec: object
    out: Path
    dump: Path                          # dump/ep0: front.png, overlay.png, regions.json/.txt, demo.npz, demo_sheet.png
    instruction: str
    reset: dict                         # parsed first execution packet (plus_episode.parse_packet)
    episode: PlusEpisode
    step_limit: int | None              # the episode's control step limit (reset packet)
    regions: list
    video_len: int
    opts: dict
    log: object
    trace: object
    calls: list = field(default_factory=list)   # every model call of the episode
    max_calls: int = 6                          # per-episode model-call budget (compile + rebuild + look-and-answer)
    video: list = field(default_factory=list)   # parsed conditioning-video frames (cleared after build_plus)

    @property
    def skill(self) -> Path | None:
        return None if not self.spec.skill else SKILLS / self.spec.skill

    def compile(self, subdir: str | None = None, retries: int = 2):
        """One model call on dump/ep0 with skills/<task>[/subdir]; the answer dict or None (never raises)."""
        import model_call
        sk = self.skill if subdir is None else self.skill / subdir
        ans = model_call.call_skill(self.dump.parent, sk, self.log, self.calls, kind=f"compile:{subdir or 'main'}",
                                    retries=retries, max_calls=self.max_calls)
        return ans

    def rebuild(self, window_frames: list, text: str, subdir: str = "rebuild"):
        """One rebuild call on (step, StepObs) frames; returns (answer or None, regions of the last frame)."""
        import model_call
        ans, regions, _ = model_call.rebuild_call(self.out, window_frames, self.instruction, self.skill / subdir, text,
                                                  self.log, self.calls, max_calls=self.max_calls, task=self.task)
        return ans, regions


def _save_video(frames, path, log):
    try:
        from runtime import save_video
        save_video(frames, path)
    except Exception as exc:      # noqa: BLE001
        log(f"video not written ({path.name}): {exc!r}")


def run_plus_episode(sim, out_dir, task: str, reset_kwargs=None, client=None, video=True, opts=None, arm="field",
                     max_steps=4000):
    """Run one Plus episode under Compass2 and return its record (also written to out_dir/record.json)."""
    from tasks import registry
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    tracef = (out / "premise_trace.jsonl").open("a")

    def trace(d):
        tracef.write(json.dumps(d, default=_jsonable) + "\n")
        tracef.flush()

    rec = {"task": task, "arm": arm, "reset_kwargs": reset_kwargs, "t_start": time.time()}
    ep, ctx = None, None
    try:
        spec = registry.TASKS.get(task)
        if arm == "field" and spec is None:
            log(f"task {task} is not registered (tasks/registry.py): running the policy arm")
            arm = rec["arm"] = "policy"
        own_client = client is None

        def connect():
            # Connect only right before control: an idle connection held through a long reset or field build
            # misses the server's keepalive pings (pool shards: 1011 keepalive ping timeout at client.reset()).
            if os.environ.get("ROBOMME_POLICY_REPO"):
                sys.path.insert(0, os.path.join(os.environ["ROBOMME_POLICY_REPO"], "examples", "robomme"))
            from openpi_client import websocket_client_policy as wcp
            return wcp.MMEVLAWebsocketClientPolicy("127.0.0.1", int(os.environ.get("COMPASS_POLICY_PORT", 8001)))
        if reset_kwargs is not None:
            log(f"reset {reset_kwargs}")
            reply = sim.reset(**reset_kwargs)
        else:
            reply = sim.observe()
        (out / "packet_reset.json").write_text(json.dumps(describe_packet(reply), indent=1))
        p0 = parse_packet(reply)
        log(f"parsed: rgb {None if p0['rgb'] is None else p0['rgb'].shape} depth {None if p0['depth'] is None else p0['depth'].shape} "
            f"joints {p0['joints']} eef {p0['eef']} finger {p0['finger']} goal {p0['goal']!r} step limit {p0.get('step_limit')}")
        log(f"front extrinsic from {p0['extrinsic_source']}; max difference to the RoboMME constant "
            f"{np.abs(p0['extrinsic'] - FRONT_EXTRINSIC).max():.4f}")
        if p0["intrinsics"] is not None and p0["intrinsics"].shape == (3, 3):
            import perception
            if np.abs(p0["intrinsics"] - perception.K_DEFAULT).max() > 1e-3:
                log(f"front intrinsics differ from the default: using the packet's")
            perception.K_DEFAULT[:] = p0["intrinsics"]     # in place: every default argument refers to this array
        t = time.time()
        vid, raw_first = fetch_video(sim, log=log)
        (out / "packet_frames.json").write_text(json.dumps(describe_packet(raw_first), indent=1))
        log(f"video: {len(vid)} frames in {time.time() - t:.1f} s")
        ep = PlusEpisode(sim, reply, client, video=video)
        rec.update(instruction=ep.instruction, step_limit=ep.step_limit, video_frames=len(vid))
        dump = out / "dump" / "ep0"
        write_layout_dump(dump, vid, p0, ep.instruction, extra={"source": "plus_sim", "reset_kwargs": reset_kwargs},
                          task=task)
        if video and vid:
            _save_video([v["rgb"] for v in vid], out / "conditioning.mp4", log)
        n_vid = len(vid)
        if arm != "field":
            del vid
        from tasks.safe_field import SafeField
        field_obj, why = None, None
        if arm == "field":
            o = dict(spec.opts)
            if spec.skill and (SKILLS / spec.skill / "opts.json").exists():
                o.update(json.loads((SKILLS / spec.skill / "opts.json").read_text()))
            o.update(opts or {})
            ctx = PlusContext(task=task, spec=spec, out=out, dump=dump, instruction=ep.instruction, reset=p0, episode=ep,
                              step_limit=ep.step_limit, regions=json.loads((dump / "regions.json").read_text()),
                              video_len=n_vid, opts=o, log=log, trace=trace,
                              max_calls=int(o.get("max_model_calls", 6)), video=vid)
            del vid
            rec["model_calls"] = ctx.calls
            t = time.time()
            try:
                field_obj = registry.resolve(spec.build_plus)(ctx)
            except Exception as exc:     # noqa: BLE001 - never end an episode without acting
                why = f"build_plus failed: {exc!r}"
                rec["build_error"] = traceback.format_exc()
                log(f"{why}; the policy continues alone with the instruction\n{rec['build_error']}")
            ctx.video = []
            rec["t_build_s"] = round(time.time() - t, 1)
        task_obj = SafeField(field_obj, ep.instruction, log, why=why) if arm == "field" else None
        rec["t_control_start"] = time.time()
        log(f"control starts ({rec['t_control_start'] - rec['t_start']:.1f} s after the start), arm {arm}")
        if own_client:
            ep.client = connect()
            ep.reconnect = connect
        from runtime import run_episode
        res = run_episode(ep, task_obj, mode="field" if arm == "field" else "policy", max_steps=max_steps, log=log)
        rec.update(res)
        rec["final_packet"] = {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                               for k, v in ep.last_packet.items()
                               if k in ("terminated", "truncated", "status", "success", "failure_reason", "error_message")}
        rec["error_messages"] = ep.errors
        log(f"episode ended: status {ep.status} steps {ep.steps} final {rec['final_packet']} "
            f"model calls {len(ctx.calls) if ctx else 0}")
    except Exception as exc:     # noqa: BLE001
        rec.update(status="error", error=repr(exc), traceback=traceback.format_exc())
        log(rec["traceback"])
    finally:
        rec["t_end"] = time.time()
        (out / "record.json").write_text(json.dumps(rec, indent=1, default=_jsonable))
        if ep is not None and video and ep.frames:
            _save_video(ep.frames, out / "episode.mp4", log)
        if ep is not None:
            ep.close()
        logf.close()
        tracef.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="official task name (registry key)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--episode", type=int)
    ap.add_argument("--revision", help="code revision passed to reset (required unless --no-reset)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=("field", "policy"), default="field")
    ap.add_argument("--no-reset", action="store_true", help="the caller has reset the episode already")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--opts", default="{}", help="JSON task options added to the registry/skill options")
    args = ap.parse_args()
    tools = os.environ.get("PLUS_SIM_TOOLS")
    if tools:
        sys.path.insert(0, tools)
    from plus_sim import PlusSim
    sim = PlusSim()
    kw = None
    if not args.no_reset:
        if not args.revision:
            raise SystemExit("--revision is required for a reset")
        kw = {"policy_revision": args.revision}
        if args.seed is not None:
            kw["seed"] = args.seed
        if args.episode is not None:
            kw["episode"] = args.episode
    rec = run_plus_episode(sim, args.out, task=args.task, reset_kwargs=kw, video=not args.no_video,
                           opts=json.loads(args.opts), arm=args.arm)
    print(json.dumps({k: rec.get(k) for k in ("status", "steps", "counts", "ledger", "error")}, default=str))


if __name__ == "__main__":
    main()
