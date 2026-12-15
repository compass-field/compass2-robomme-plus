#!/usr/bin/env python3
"""Run RoboMME episodes in one arm: the bare policy, or the policy with the compiled task field.

Usage:
  run.py --task <Task> --episodes 0-11 --mode policy --out <dir>
  run.py --task <Task> --episodes 0-11 --mode field --compiled <dir with <Task>/ep<id>/compiled.json> --out <dir>

The task field class comes from the task registry (tasks/registry.py); see tasks/template.py.

Results are appended to <out>/runs.jsonl, so an interrupted run resumes where it stopped; per-episode
records and videos go to <out>/ep<id>_<mode>.*. The policy is queried through the websocket policy
server on localhost.
"""
import argparse
import importlib
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from runtime import Episode, episode_difficulty, make_builder, run_episode, save_video
from perception import detect_regions

# The RoboMME policy repository provides the benchmark wrappers and the websocket policy client.
if os.environ.get("ROBOMME_POLICY_REPO"):
    sys.path.insert(0, os.path.join(os.environ["ROBOMME_POLICY_REPO"], "examples", "robomme"))
from openpi_client import websocket_client_policy as wcp  # noqa: E402

from tasks import registry  # noqa: E402


def parse_eps(text):
    """Parse an episode list such as "0-4,7" into a list of episode ids."""
    eps = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        eps.extend(range(int(a), int(b or a) + 1))
    return eps


def main():
    """Parse the arguments and run every listed episode that has no regular record yet."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--mode", choices=("policy", "language", "waypoint", "field"), required=True)
    ap.add_argument("--compiled", type=Path, help="directory holding <task>/ep<id>/{regions,compiled}.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--task-opts", default="{}", help="JSON keyword options for the task field")
    ap.add_argument("--no-orientation", action="store_true", help="corrections keep the current orientation")
    ap.add_argument("--robot", choices=("auto", "gripper", "tool"), default="auto",
                    help="auto: the registry entry's robot (default gripper)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = args.out / "runs.jsonl"
    done = set()
    if runs.exists():
        done = {(r["episode"], r["mode"]) for r in map(json.loads, runs.read_text().splitlines()) if r.get("status") and r["status"] != "error"}
    builder = make_builder(args.task)
    spec = registry.TASKS.get(args.task)          # None: bare-policy runs of a task that is not registered yet
    robot = args.robot
    if robot == "auto":
        robot = spec.robot if spec is not None else "gripper"
    if robot == "tool":
        from tool_runtime import ToolEpisode as EpisodeCls
    else:
        EpisodeCls = Episode
    client = wcp.MMEVLAWebsocketClientPolicy("127.0.0.1", args.port)
    for ep_id in parse_eps(args.episodes):
        if runs.exists():   # another worker may have finished it since this one started
            done = {(r["episode"], r["mode"]) for r in map(json.loads, runs.read_text().splitlines()) if r.get("status") and r["status"] != "error"}
        if (ep_id, args.mode) in done:
            continue
        rec = {"task": args.task, "episode": ep_id, "mode": args.mode, "task_opts": json.loads(args.task_opts)}
        if args.mode != "policy" and not (args.compiled / args.task / f"ep{ep_id}" / "compiled.json").exists():
            print(f"[{args.task} ep{ep_id} {args.mode}] not compiled: skipped (no record written)", flush=True)
            continue
        ep = None
        try:
            ep = EpisodeCls(builder, ep_id, client, video=not args.no_video)
            ep.restore_orientation = not args.no_orientation
            rec.update(instruction=ep.instruction, difficulty=episode_difficulty(builder, args.task, ep_id),
                       fk_offset=np.round(ep.fk_offset, 4).tolist())
            task = None
            if args.mode != "policy":
                d = args.compiled / args.task / f"ep{ep_id}"
                compiled = json.loads((d / "compiled.json").read_text())
                regions = json.loads((d / "regions.json").read_text())
                # Layout verification: the compile step saw this reset, so the region table must match it.
                now = detect_regions(ep.obs.rgb, ep.obs.depth, ep.obs.extrinsic)
                drift = max(np.linalg.norm(np.array(a.centre) - np.array(b["centre"])) for a, b in zip(now, regions)) \
                    if len(now) == len(regions) else float("inf")
                if drift > 0.005:
                    raise RuntimeError(f"reset scene differs from the compiled one (drift {drift})")
                spec = registry.get(args.task)
                if not spec.orig_field:
                    raise RuntimeError(f"{args.task}: the registry entry names no original-RoboMME field class")
                module, cls = spec.orig_field.split(":")
                task = getattr(importlib.import_module(module), cls)(compiled, regions, ep.instruction,
                                                                     **json.loads(args.task_opts))
                rec["compiled"] = compiled
            print(f"[{args.task} ep{ep_id} {args.mode}] {ep.instruction}", flush=True)
            res = run_episode(ep, task, mode=args.mode, log=lambda s: print(s, flush=True))
            rec.update(res)
            (args.out / f"ep{ep_id}_{args.mode}.json").write_text(json.dumps(rec, indent=1))
            if not args.no_video:
                save_video(ep.frames, args.out / f"ep{ep_id}_{args.mode}.mp4")
        except Exception as exc:
            rec.update(status="error", error=repr(exc), traceback=traceback.format_exc())
            print(rec["traceback"], flush=True)
        finally:
            if ep is not None:
                ep.close()
        slim = {k: v for k, v in rec.items() if k not in ("decisions", "traceback", "trace", "geoms", "extrinsic")}
        with runs.open("a") as f:
            f.write(json.dumps(slim) + "\n")
        print(f"[{args.task} ep{ep_id} {args.mode}] -> {rec.get('status')} steps={rec.get('steps')} "
              f"counts={rec.get('counts')} ledger={rec.get('ledger')}", flush=True)
    print("RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
