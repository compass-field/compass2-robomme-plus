"""Evaluate COMPASS2 on RoboMME-Plus (or smoke-test it on the original RoboMME): one command for all tasks.

    # Official: the 800 Plus test episodes, under a frozen benchmark_io EvaluationStudy
    python -m compass2_plus.eval_plus --backend plus --study <EvaluationStudy root> --tasks all --episodes 0-49 \
        --out <run dir> --sim-python <robomme_plus env python> --policy-python <RoboMME eval env python>
    # Smoke test on the ORIGINAL RoboMME simulator (no Plus code, episode or ledger involved)
    python -m compass2_plus.eval_plus --backend robomme --tasks RouteStick,BinFill --episodes 0 --out <dir> --max-steps 600

Per episode: a fresh one-episode simulator server (compass2_plus/sim_server.py, in --sim-python) and a fresh
method process (compass2_plus.dispatch run <Task>, in --policy-python): the frozen program of the task, checked
against its tag's tree hash before it starts. Nothing is shared between episodes except the pi0.5 server and the
LLM endpoint; the programs keep no memory across episodes. An episode gets --wall seconds (default 2100, the
benchmark_io worker limit); a method that overruns is killed and its episode counts as a timeout. Episodes are
never retried; an existing episode directory is never overwritten.

Services (configured by environment):
  pi0.5 server   COMPASS_POLICY_SERVER=host:port[,host2:port2,...] (default 127.0.0.1:8001). The programs connect to
                 127.0.0.1; for a remote host a local TCP forwarder is started and its port passed as
                 COMPASS_POLICY_PORT. Because pi0.5 resets state per episode, --workers N requires N comma-separated
                 policy server endpoints (unless --share-policy-server is explicitly set).
                 Checkpoint: pi05_baseline, step 79999 (see README).
  LLM            --llm broker  (default unless COMPASS_LLM_BASE_URL is set): COMPASS_LLM_BROKER, default
                               http://127.0.0.1:8770, the development broker.
                 --llm openai  (default when COMPASS_LLM_BASE_URL is set): an in-process shim
                               (compass2_plus/llm_shim.py) serves the broker protocol and calls the
                               OpenAI-compatible API at COMPASS_LLM_BASE_URL with COMPASS_LLM_MODEL and
                               COMPASS_LLM_API_KEY; images go inline as base64.
                 --llm shim-broker: the same shim, forwarding to COMPASS_LLM_UPSTREAM (default the
                               development broker); tests the shim path without an API key.
                 Compile timeout/retries: COMPILE_TIMEOUT (150 s), COMPILE_RETRIES (3).

Outputs: <out>/<Task>/ep<i>/ (method.log, server.log, rpc.jsonl, benchmark_outcome.json, the program's own
files), <out>/results.jsonl (one row per episode), <out>/summary.json, <out>/llm_calls.jsonl (shim modes).
"""
import argparse
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import tasks
from .dispatch import check_program

REPO = tasks.REPO
_rows_lock = threading.Lock()


def parse_eps(text):
    eps = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        eps.extend(range(int(a), int(b or a) + 1))
    return eps


# ------------------------------------------------------------------------------------------------ services
def start_forwarder(host, port):
    """Listen on a free 127.0.0.1 port and relay every connection to host:port. Returns the local port."""
    lsock = socket.socket()
    lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(64)

    def pipe(a, b):
        try:
            while True:
                data = a.recv(1 << 16)
                if not data:
                    break
                b.sendall(data)
        except OSError:
            pass
        finally:
            for s in (a, b):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def serve():
        while True:
            c, _ = lsock.accept()
            try:
                u = socket.create_connection((host, port), timeout=30)
                u.settimeout(None)
            except OSError:
                c.close()
                continue
            threading.Thread(target=pipe, args=(c, u), daemon=True).start()
            threading.Thread(target=pipe, args=(u, c), daemon=True).start()

    threading.Thread(target=serve, daemon=True).start()
    return lsock.getsockname()[1]


def parse_policy_servers(spec=None):
    """Parse COMPASS_POLICY_SERVER (comma-separated host:port entries) into [(local_port, description)]."""
    raw = spec if spec is not None else os.environ.get("COMPASS_POLICY_SERVER", "127.0.0.1:8001")
    entries = [e.strip() for e in raw.split(",") if e.strip()]
    if not entries:
        raise ValueError("COMPASS_POLICY_SERVER must contain at least one host:port endpoint")
    out = []
    for entry in entries:
        host, sep, port_s = entry.rpartition(":")
        if not sep:
            raise ValueError(f"Invalid COMPASS_POLICY_SERVER entry {entry!r} (expected host:port)")
        host = host or "127.0.0.1"
        port = int(port_s)
        if host in ("127.0.0.1", "localhost"):
            out.append((port, f"127.0.0.1:{port}"))
        else:
            out.append((start_forwarder(host, port), f"{host}:{port} (forwarded)"))
    return out


def make_port_pool(servers, workers, share=False):
    if workers > len(servers) and not share:
        raise ValueError(
            f"--workers {workers} exceeds the {len(servers)} COMPASS_POLICY_SERVER endpoint(s) configured. "
            "pi0.5 resets policy state per episode; start one pi0.5 server per worker and pass comma-separated "
            "COMPASS_POLICY_SERVER=host:port1,host:port2,... (or pass --share-policy-server to override)."
        )
    q = queue.Queue()
    slots = [servers[i % len(servers)][0] for i in range(max(workers, len(servers)))]
    for p in slots:
        q.put(p)
    return q


def llm_endpoint(mode, out):
    if mode == "broker":
        url = os.environ.get("COMPASS_LLM_BROKER", "http://127.0.0.1:8770")
        return url, dict(mode="broker", url=url)
    from http.server import ThreadingHTTPServer
    from .llm_shim import Shim, make_handler
    shim = Shim("openai" if mode == "openai" else "broker", Path(out) / "llm_calls.jsonl")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(shim))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    return url, dict(mode=mode, url=url, **shim.describe())


def _stop_process_group(proc, grace_term=10.0):
    """Terminate a start_new_session subprocess cleanly (SIGTERM, then SIGKILL)."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_term)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    proc.wait()


# ------------------------------------------------------------------------------------------------ episodes
def run_episode(a, task, i, llm_url, port_pool):
    port = port_pool.get()
    try:
        return _run_episode_on_port(a, task, i, llm_url, port)
    finally:
        port_pool.put(port)


def _run_episode_on_port(a, task, i, llm_url, port):
    ep_dir = Path(a.out) / task.name / f"ep{i}"
    ep_dir.mkdir(parents=True, exist_ok=False)          # never overwrite an episode
    sock = Path(a.sock_dir) / f"c2p.{os.getpid()}.{task.abbr}.{i}.sock"
    if len(str(sock)) > 100:
        raise ValueError(f"Unix socket path too long ({len(str(sock))} bytes): {sock}; pass a shorter --sock-dir")
    t0 = time.time()
    srv_cmd = [a.sim_python, str(REPO / "compass2_plus" / "sim_server.py"), "--backend", a.backend, "--task",
               task.name, "--episode", str(i), "--socket", str(sock), "--out", str(ep_dir)]
    if a.backend == "plus":
        srv_cmd += ["--study", a.study]
    else:
        srv_cmd += ["--max-steps", str(a.max_steps), "--dataset", a.dataset]
    slog_path = ep_dir / "server.log"
    with open(slog_path, "w") as slog:
        server = subprocess.Popen(srv_cmd, cwd=str(ep_dir), stdout=slog, stderr=subprocess.STDOUT,
                                  start_new_session=True)
    for _ in range(600):
        # sim_server flushes its {"listening": ...} banner to server.log right after srv.listen(1)
        if (sock.exists() and slog_path.exists() and slog_path.stat().st_size > 0) or server.poll() is not None:
            break
        time.sleep(0.2)
    env = dict(os.environ, PLUS_SIM_SOCKET=str(sock), COMPASS_LLM_BROKER=llm_url, COMPASS_POLICY_PORT=str(port))
    cmd = [a.policy_python, "-m", "compass2_plus.dispatch", "run", task.name, "--episode", str(i),
           "--out", str(ep_dir), "--python", a.policy_python]
    if a.revision:
        cmd += ["--revision", a.revision]
    if i >= a.keep_media:
        cmd.append("--no-video")
    timed_out, method_rc = False, None
    try:
        if server.poll() is None:
            with open(ep_dir / "method.log", "w") as mlog:
                proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=mlog, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                try:
                    proc.wait(timeout=a.wall)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _stop_process_group(proc, grace_term=3.0)
            method_rc = proc.returncode
        # Normal episodes close the socket before proc exits, so server finishes almost immediately.
        # If proc failed before connecting (or crashed mid-episode), wait briefly then SIGTERM so
        # sim_server writes benchmark_outcome.json and unlinks the Unix socket instead of hanging.
        try:
            server.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            _stop_process_group(server, grace_term=15.0)
    finally:
        if server.poll() is None:
            _stop_process_group(server, grace_term=5.0)
        sock.unlink(missing_ok=True)
    oc_path = ep_dir / "benchmark_outcome.json"
    try:
        oc = json.loads(oc_path.read_text()) if oc_path.exists() else {}
    except ValueError:
        oc = {}
    status = oc.get("official_status", "error")
    if status in ("not_started", "not_terminated"):
        status = "error"
    if timed_out and status not in ("success", "fail"):
        status = "timeout"
    row = dict(task=task.name, episode=i, status=status, success=status == "success",
               control_steps=oc.get("control_steps"), limit=oc.get("limit"), failure_reason=oc.get("failure_reason"),
               method_rc=method_rc, method_timed_out=timed_out, wall_s=round(time.time() - t0, 1),
               tag=task.tag, commit=task.commit, backend=a.backend)
    with _rows_lock, open(Path(a.out) / "results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
    return row


def summarize(out):
    rows = [json.loads(l) for l in (Path(out) / "results.jsonl").read_text().splitlines() if l.strip()]
    per = {}
    for r in rows:
        p = per.setdefault(r["task"], dict(episodes=0, success=0, statuses={}))
        p["episodes"] += 1
        p["success"] += r["success"]
        p["statuses"][r["status"]] = p["statuses"].get(r["status"], 0) + 1
    n, s = sum(p["episodes"] for p in per.values()), sum(p["success"] for p in per.values())
    summ = dict(episodes=n, success=s, rate=round(100 * s / n, 2) if n else None, per_task=per)
    (Path(out) / "summary.json").write_text(json.dumps(summ, indent=1))
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m compass2_plus.eval_plus", description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=("plus", "robomme"), required=True)
    ap.add_argument("--study", help="plus: frozen benchmark_io EvaluationStudy root")
    ap.add_argument("--tasks", default="all", help="comma-separated task names/abbreviations, or all")
    ap.add_argument("--episodes", default="0-49")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--share-policy-server", action="store_true",
                    help="allow --workers > 1 to share fewer COMPASS_POLICY_SERVER endpoints (not recommended)")
    ap.add_argument("--wall", type=float, default=2100, help="seconds per episode for the method process")
    ap.add_argument("--keep-media", type=int, default=3, help="episodes below this index keep video (as the frozen runs)")
    ap.add_argument("--max-steps", type=int, default=1300, help="robomme backend: step limit")
    ap.add_argument("--dataset", default="test", help="robomme backend: original RoboMME split")
    ap.add_argument("--revision", help="policy revision passed to reset (default: each task's frozen commit)")
    ap.add_argument("--llm", choices=("broker", "openai", "shim-broker"),
                    default="openai" if os.environ.get("COMPASS_LLM_BASE_URL") else "broker")
    ap.add_argument("--sim-python", default=os.environ.get("COMPASS2_SIM_PYTHON", sys.executable))
    ap.add_argument("--policy-python", default=os.environ.get("COMPASS2_POLICY_PYTHON", sys.executable))
    ap.add_argument("--sock-dir", default="/tmp")
    a = ap.parse_args(argv)
    if a.backend == "plus" and not a.study:
        ap.error("--backend plus needs --study")
    if a.workers < 1:
        ap.error("--workers must be >= 1")
    sel = list(tasks.TASKS.values()) if a.tasks == "all" else [tasks.get(t) for t in a.tasks.split(",")]
    eps = parse_eps(a.episodes)
    try:
        servers = parse_policy_servers()
        port_pool = make_port_pool(servers, a.workers, share=a.share_policy_server)
    except ValueError as exc:
        ap.error(str(exc))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for t in sel:
        check_program(t)
    llm_url, llm_desc = llm_endpoint(a.llm, a.out)
    policy_desc = [desc for _, desc in servers]
    run = dict(t=time.time(), backend=a.backend, study=a.study, tasks=[t.name for t in sel], episodes=eps,
               policy_server=policy_desc[0] if len(policy_desc) == 1 else policy_desc,
               llm=llm_desc, wall=a.wall, workers=a.workers,
               programs={t.name: dict(tag=t.tag, commit=t.commit) for t in sel},
               max_steps=a.max_steps if a.backend == "robomme" else None)
    with open(Path(a.out) / "run.jsonl", "a") as f:
        f.write(json.dumps(run) + "\n")
    print(json.dumps(run), flush=True)
    jobs = [(t, i) for t in sel for i in eps]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(lambda ti: run_episode(a, ti[0], ti[1], llm_url, port_pool), jobs))
    print(json.dumps(summarize(a.out)), flush=True)


if __name__ == "__main__":
    main()
