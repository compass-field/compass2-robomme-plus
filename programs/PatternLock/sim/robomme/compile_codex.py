#!/usr/bin/env python3
"""Compile step: one model decision per episode layout, made once before control.

Each call goes through the `codex` CLI with the fine skill's compile prompt and output schema; the full
input, the event stream and the token usage are kept next to the decision.

Usage:
  compile_codex.py --skill ../../skills/sim/robomme/pickxtimes --resets <resets>/<Task> --episodes 0-11 [--effort medium]

Reads  <resets>/ep<id>/{meta.json, regions.txt, front.png, overlay.png}
Writes <resets>/ep<id>/{compile_input.txt, compiled.json, compile_events.jsonl, compile_usage.json}

Environment: COMPASS_LLM_BROKER=http://127.0.0.1:<port> sends every call to the harness LLM broker
(robomme_plus_harness/llm/broker.py), which has it answered by the codex CLI on another machine; nothing has
to be logged in here. Without it, the local `codex` CLI is called as before. COMPASS_LLM_BROKER_INLINE=1 sends
the images inline instead of as paths (required inside the bwrap sandbox).
"""
import argparse, base64, json, os, subprocess, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def parse_eps(text):
    """Parse an episode list such as "0-4,7" into a list of episode ids."""
    eps = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        eps.extend(range(int(a), int(b or a) + 1))
    return eps


def broker_call(url, text, images, schema_path, model, effort, timeout, req_id):
    """Make one model call through the LLM broker; same flags as the local codex call.

    Returns:
        (codex --json event stream, stderr, return code, text of the -o output or None).
    """
    body = {"id": req_id, "prompt": text, "model": model, "effort": effort, "timeout": timeout,
            "schema": json.loads(Path(schema_path).read_text())}
    if os.environ.get("COMPASS_LLM_BROKER_INLINE") == "1":
        body["images_inline"] = [{"name": i.name, "b64": base64.b64encode(i.read_bytes()).decode()} for i in images]
    else:
        body["images"] = [str(i) for i in images]
    req = urllib.request.Request(url.rstrip("/") + "/call", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout + 90) as r:
            res = json.load(r)
    except urllib.error.HTTPError as exc:
        return "", f"broker HTTP {exc.code}: {exc.read().decode(errors='replace')[:400]}", -1, None
    except Exception as exc:
        return "", f"broker error: {exc!r}", -1, None
    return res.get("events") or "", res.get("stderr") or "", res.get("returncode", -1), res.get("output")


def compile_one(args, ep):
    """Run the compile call for one episode and write its decision, input, events and usage.

    Returns:
        (episode id, instruction, decision or error dict, usage dict). On failure no compiled.json is left.
    """
    d = args.resets / f"ep{ep}"
    meta = json.loads((d / "meta.json").read_text())
    prompt = (args.skill / "compile_prompt.md").read_text()
    images = [d / "front.png", d / "overlay.png"] + [d / n for n in args.extra_images if (d / n).exists()]
    text = (f"{prompt}\nInstruction: {meta['task_goal'][0]}\n\nRegion table:\n{(d / 'regions.txt').read_text()}")
    for name in args.extra_text:
        if (d / name).exists():
            text += f"\n{name}:\n{(d / name).read_text()}"
    (d / "compile_input.txt").write_text(text + "\n\nImages: " + ", ".join(i.name for i in images) + "\n")
    tmp_out = d / "compiled.tmp.json"
    cmd = ["codex", "exec", "-m", args.model, "-c", f'model_reasoning_effort="{args.effort}"',
           "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "--json",
           "--output-schema", str(args.skill / "compiled.schema.json"), "-o", str(tmp_out)]
    for i in images:
        cmd += ["-i", str(i)]
    t0 = time.time()
    usage, out, attempts = {}, None, 0
    for attempts in range(1, args.retries + 2):   # retries: a call can hang, be rate-limited or return nothing
        if attempts > 1:
            time.sleep(min(getattr(args, "backoff", 30) * (attempts - 1), 120))   # linear back-off, capped at 120 s
        tmp_out.unlink(missing_ok=True)
        broker = os.environ.get("COMPASS_LLM_BROKER")
        try:
            if broker:
                stdout, stderr, rc, output = broker_call(broker, text, images, args.skill / "compiled.schema.json", args.model,
                                                         args.effort, args.timeout, f"{args.resets.name}.ep{ep}.try{attempts}")
                if output is not None:
                    tmp_out.write_text(output)
            else:
                # The prompt goes on stdin: an argument placed after -i would be read as another image.
                p = subprocess.run(cmd + ["-"], input=text, capture_output=True, text=True, cwd=str(d), timeout=args.timeout)
                stdout, stderr, rc = p.stdout, p.stderr, p.returncode
        except subprocess.TimeoutExpired as exc:
            stdout, stderr, rc = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""), "timeout", -1
        (d / "compile_events.jsonl").write_text(stdout)
        for line in stdout.splitlines():
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get("type") == "turn.completed":
                usage = e.get("usage", {})
        try:
            out = json.loads(tmp_out.read_text())
            break
        except Exception as exc:
            out = {"error": repr(exc), "stderr": stderr[-400:]}
    usage.update(wall_s=round(time.time() - t0, 1), model=args.model, effort=args.effort, returncode=rc, attempts=attempts)
    (d / "compile_usage.json").write_text(json.dumps(usage))
    if "error" in out:
        (d / "compiled.json").unlink(missing_ok=True)       # never leave an empty or stale decision behind
    else:
        tmp_out.replace(d / "compiled.json")
    return ep, meta["task_goal"][0], out, usage


def main():
    """Parse the arguments and compile the listed episodes in parallel."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", type=Path, required=True)
    ap.add_argument("--resets", type=Path, required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--model", default="gpt-6.1-sol", help="one model for every fine skill in a reported result set")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--extra-images", nargs="*", default=[])
    ap.add_argument("--extra-text", nargs="*", default=[])
    ap.add_argument("--jobs", type=int, default=2, help="parallel model calls; keep low, the account is shared")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=150, help="seconds per model call")
    args = ap.parse_args()
    args.skill, args.resets = args.skill.resolve(), args.resets.resolve()
    # A call either answers in about 15 s or hangs until the timeout, so a short timeout with several quick
    # retries is preferable to a long timeout. Environment variables override the arguments so that shell
    # drivers such as compile_task.sh can set them.
    args.timeout = int(os.environ.get("COMPILE_TIMEOUT", args.timeout))
    args.retries = int(os.environ.get("COMPILE_RETRIES", args.retries))
    args.backoff = float(os.environ.get("COMPILE_BACKOFF", 30))
    args.model = os.environ.get("COMPILE_MODEL", args.model)     # the model is recorded per episode in compile_usage.json
    args.jobs = int(os.environ.get("COMPILE_JOBS", args.jobs))
    with ThreadPoolExecutor(args.jobs) as pool:
        for ep, goal, out, usage in pool.map(lambda e: compile_one(args, e), parse_eps(args.episodes)):
            print(f"ep{ep}: {goal}\n   -> {json.dumps(out)}\n   usage {json.dumps(usage)}", flush=True)


if __name__ == "__main__":
    main()
