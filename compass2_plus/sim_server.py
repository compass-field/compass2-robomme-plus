"""One-episode PlusSim server: the simulator side of a COMPASS2 episode (runs outside the method process).

    python -m compass2_plus.sim_server --backend plus --study <EvaluationStudy root> --task BinFill --episode 7 \
        --socket /tmp/ep7.sock --out <episode dir>
    python -m compass2_plus.sim_server --backend robomme --task BinFill --episode 0 --socket ... --out ...

The frozen programs reach the simulator only through the PlusSim client (harness/plus_sim_client): a Unix
socket, wire.py framing, methods status / reset / observe / frames / step / close. This server speaks that
protocol for exactly one connection and one start, then writes <out>/benchmark_outcome.json and exits.

Backends
  plus     RoboMME-Plus, the official evaluation path. benchmark_io's Episode (robomme_plus
           BenchmarkEnvBuilder(task, dataset=<study dataset>, action_space="joint_angle")) under a frozen
           benchmark_io EvaluationStudy, which reserves each test episode once. This is the backend of the frozen
           COMPASS2 test runs; the reply format, the frame slicing and the official status rule (first status in
           {success, fail, timeout, error}, as scripts/plus_eval/evaluation.py scores it) are the same.
  robomme  The ORIGINAL RoboMME simulator (package robomme), for smoke tests that must not touch Plus.
           Observations are converted with the same benchmark_io.episode.public_frames; no Plus code, study or
           ledger is used. The step limit is --max-steps.

Reply format (both backends): frames (served by `frames(start, count)`, at most 64 per call), current, goal,
control_step, max_control_steps, terminated, truncated, success, failure_reason, error_message, n_frames.
Only public observations are sent: cameras (RGB, depth, intrinsics, camera-to-world), joints, TCP, gripper.

Environment: ROBOMME_PLUS_REPO = checkout of RoboMME/robomme_benchmark that provides src/robomme_plus and
scripts/plus_eval/benchmark_io.
"""
import argparse
import json
import os
import signal
import socket
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def _resolve_bench_repo() -> Path:
    env = os.environ.get("ROBOMME_PLUS_REPO")
    candidates = [Path(env)] if env else [REPO.parent / "robomme_benchmark", Path.cwd() / "robomme_benchmark"]
    for c in candidates:
        if (c / "scripts" / "plus_eval" / "benchmark_io").is_dir():
            return c.resolve()
    raise SystemExit("ROBOMME_PLUS_REPO is not set or does not point to a RoboMME/robomme_benchmark checkout "
                     "(expected scripts/plus_eval/benchmark_io).")


_BENCH_LOADED = False
wire = None
latest = public_frames = scalar = None


def _ensure_bench_imports():
    global _BENCH_LOADED, wire, latest, public_frames, scalar
    if _BENCH_LOADED:
        return
    bench = _resolve_bench_repo()
    sys.path[:0] = [str(bench / "src"), str(bench / "scripts" / "plus_eval"),
                    str(REPO / "harness" / "plus_sim_client")]
    import wire as _wire
    from benchmark_io.episode import latest as _latest, public_frames as _public_frames, scalar as _scalar
    wire = _wire
    latest, public_frames, scalar = _latest, _public_frames, _scalar
    _BENCH_LOADED = True

TERMINAL = {"success", "fail", "timeout", "error"}


class _ServerTerminate(BaseException):
    """Raised on SIGTERM/SIGINT so benchmark_outcome.json and the Unix socket are cleaned up."""


def _brief(obj):
    if hasattr(obj, "shape"):
        return f"ndarray{tuple(obj.shape)}"
    if isinstance(obj, dict):
        return {k: _brief(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_brief(v) for v in obj[:8]] + (["..."] if len(obj) > 8 else [])
    return obj


def _track_status(ep, info):
    st = info.get("status")
    st = None if st is None else str(latest(st))
    ep.native_status = st
    if getattr(ep, "first_terminal", None) is None and (st in TERMINAL or ep.terminated or ep.truncated):
        ep.first_terminal = dict(status=st, step=ep.steps, terminated=ep.terminated, truncated=ep.truncated)


def plus_episode_class():
    from benchmark_io.episode import Episode

    class TestEpisode(Episode):
        """benchmark_io Episode that also remembers the native status (server-side record only)."""

        def _consume_info(self, info):
            super()._consume_info(info)
            _track_status(self, info)

    return TestEpisode


class OriginalEpisode:
    """An original-RoboMME episode with the attributes of benchmark_io's Episode that the server reads."""

    def __init__(self, task, episode, *, output, max_steps, dataset="test"):
        policy_repo = os.environ.get("ROBOMME_POLICY_REPO", "").strip()
        if policy_repo:
            sys.path.insert(0, os.path.join(policy_repo, "examples", "robomme"))
        import importlib
        importlib.import_module("robomme.robomme_env")       # registers the environments
        from robomme.env_record_wrapper import BenchmarkEnvBuilder
        self.task, self.episode, self.output = task, episode, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.limit, self.steps = max_steps, 0
        self.closed = self.terminated = self.truncated = self.success = False
        self.failure_reason = self.error_message = ""
        self.attempt = dict(backend="robomme", task=task, episode=episode, dataset=dataset)
        builder = BenchmarkEnvBuilder(env_id=task, dataset=dataset, action_space="joint_angle", gui_render=False)
        self.env = builder.make_env_for_episode(episode, max_steps=max_steps, **{
            f"include_{c}_{f}": True for c in ("front", "wrist") for f in ("depth", "camera_intrinsic", "camera_extrinsic")})
        obs, info = self.env.reset()
        self.instruction = str(latest(info["task_goal"]))
        self.frames = public_frames(obs, info, first_step=0, reset=True)
        self.current = self.frames[-1]
        self._consume_info(info)

    def _consume_info(self, info):
        self.success = bool(scalar(info.get("success")))
        self.failure_reason = str(latest(info.get("failure_reason", "")))
        self.error_message = str(latest(info.get("error_message", "")))
        self.current["control_step"] = self.steps
        _track_status(self, info)

    def step(self, action):
        import numpy as np
        if self.closed or self.terminated or self.truncated:
            raise RuntimeError("Episode is closed or terminal; no implicit reset")
        action = np.asarray(action, dtype=float)
        if action.shape != (8,) or not np.isfinite(action).all():
            raise ValueError("Expected 8 finite action values")
        if not -1 <= action[-1] <= 1:
            raise ValueError("Gripper must be in [-1,1], -1 closed, +1 open")
        obs, _, terminated, truncated, info = self.env.step(action)
        self.frames = public_frames(obs, info, first_step=self.steps)
        self.steps += 1
        self.current = self.frames[-1]
        self.terminated, self.truncated = bool(scalar(terminated)), bool(scalar(truncated))
        self._consume_info(info)
        return self.current

    def close(self, *, error=None):
        if not self.closed:
            self.closed = True
            self.env.close()


class Service:
    def __init__(self, a):
        self.a, self.task, self.episode, self.out = a, a.task, a.episode, Path(a.out)
        self.ep, self.last, self.started = None, None, False
        self.outcome = dict(task=a.task, episode=a.episode, backend=a.backend)
        if a.backend == "plus":
            from benchmark_io.evaluation import EvaluationStudy
            self.study = EvaluationStudy(a.study)
            meta = self.study.config["records"][a.task][a.episode]
            self.outcome.update(seed=meta["seed"], difficulty=meta.get("difficulty"), max_steps=meta["max_steps"],
                                oracle_policy_step=meta.get("oracle_policy_step"), study=str(self.study.root),
                                split=getattr(self.study, "dataset", None))
        else:
            self.outcome.update(max_steps=a.max_steps, split=f"original RoboMME {a.dataset}")

    def _observe(self):
        ep = self.ep
        if ep is None or ep.closed:
            raise RuntimeError("No open episode")
        return dict(frames=ep.frames, current=ep.current, goal=ep.instruction, control_step=ep.steps,
                    max_control_steps=ep.limit, terminated=ep.terminated, truncated=ep.truncated, success=ep.success,
                    failure_reason=ep.failure_reason, error_message=ep.error_message)

    def _public(self, obs):
        self.last = obs
        out = {k: v for k, v in obs.items() if k != "frames"}
        out["n_frames"] = len(obs["frames"])
        return out

    def _open(self):
        if self.a.backend == "plus":
            return plus_episode_class()(self.task, self.episode, study=self.study,
                                        output=self.out / "benchmark_episode", action_space="joint_angle",
                                        purpose="evaluation")
        return OriginalEpisode(self.task, self.episode, output=self.out / "robomme_episode",
                               max_steps=self.a.max_steps, dataset=self.a.dataset)

    def call(self, method, kw):
        if method == "status":
            return dict(task=self.task, split=self.outcome.get("split"))
        if method == "reset":
            if self.started:
                raise RuntimeError("This server serves one start only")
            if kw.get("seed") is not None or kw.get("episode") != self.episode:
                raise ValueError("Only the authorized episode can be reset")
            pr = kw.get("policy_revision")
            if not isinstance(pr, str) or not pr.strip():
                raise ValueError("Pass the policy revision id to reset")
            self.started = True
            self.outcome.update(policy_revision=pr, t_reset=time.time())
            try:
                self.ep = self._open()
            except BaseException as exc:
                self.outcome["reset_error"] = f"{type(exc).__name__}: {exc}"
                raise
            self.outcome.update(attempt=self.ep.attempt, instruction=self.ep.instruction, t_reset_done=time.time())
            return self._public(self._observe())
        if method == "observe":
            return self._public(self._observe())
        if method == "frames":
            if self.last is None:
                raise RuntimeError("no observation yet")
            start, count = int(kw.get("start", 0)), min(int(kw.get("count", 32)), 64)
            return {"frames": self.last["frames"][start:start + count], "n_frames": len(self.last["frames"])}
        if method == "step":
            if self.ep is None:
                raise RuntimeError("No episode; reset first")
            self.ep.step(kw["action"])
            return self._public(self._observe())
        if method == "close":
            self.finish()
            return {"closed": True}
        raise ValueError(f"unknown method {method}")

    def finish(self, error=None):
        ep = self.ep
        if ep is not None and not ep.closed:
            ep.close(error=error)
            self.outcome["close_error"] = error
        elif error and "server_error" not in self.outcome:
            self.outcome["server_error"] = error
        if "t_close" in self.outcome:
            return
        self.outcome["t_close"] = time.time()
        if ep is not None:
            ft = getattr(ep, "first_terminal", None)
            official = (ft["status"] if ft["status"] in TERMINAL else "error") if ft is not None else "not_terminated"
            self.outcome.update(first_terminal=ft, native_status_last=getattr(ep, "native_status", None),
                                benchmark_success_flag=bool(ep.success), terminated=ep.terminated,
                                truncated=ep.truncated, control_steps=ep.steps, limit=ep.limit,
                                failure_reason=ep.failure_reason, error_message=ep.error_message,
                                official_status=official, success=official == "success")
        else:
            self.outcome.update(official_status="error" if self.started else "not_started", success=False,
                                control_steps=0)
        tmp = self.out / "benchmark_outcome.json.tmp"
        tmp.write_text(json.dumps(self.outcome, indent=1, default=str))
        tmp.replace(self.out / "benchmark_outcome.json")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=("plus", "robomme"), required=True)
    p.add_argument("--study", help="plus: frozen benchmark_io EvaluationStudy root")
    p.add_argument("--task", required=True)
    p.add_argument("--episode", type=int, required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-steps", type=int, default=1300, help="robomme: control step limit")
    p.add_argument("--dataset", default="test", help="robomme: original RoboMME split")
    p.add_argument("--accept-timeout", type=float, default=900)
    a = p.parse_args(argv)
    if a.backend == "plus" and not a.study:
        p.error("--backend plus needs --study")
    _ensure_bench_imports()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    svc = Service(a)

    def _on_sig(signum, _frame):
        raise _ServerTerminate(f"received signal {signum}")

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    if os.path.exists(a.socket):
        os.unlink(a.socket)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(a.socket)
    os.chmod(a.socket, 0o600)
    srv.listen(1)
    srv.settimeout(a.accept_timeout)
    print(json.dumps(dict(listening=a.socket, task=a.task, episode=a.episode, backend=a.backend)), flush=True)
    finish_err = None
    try:
        with open(Path(a.out) / "rpc.jsonl", "a", buffering=1) as log:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                svc.outcome["server_error"] = "no client connected"
                return
            conn.settimeout(None)
            with conn:
                while True:
                    try:
                        req = wire.recv(conn)
                    except (ConnectionError, OSError):
                        break
                    t0 = time.time()
                    try:
                        resp = {"ok": True, "result": svc.call(req.get("method"), req.get("kwargs") or {})}
                    except Exception as exc:
                        resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                        if not isinstance(exc, (ValueError, RuntimeError)):
                            traceback.print_exc()
                    log.write(json.dumps(dict(t=t0, dt=round(time.time() - t0, 3), method=req.get("method"),
                                              kwargs=_brief(req.get("kwargs")), ok=resp["ok"],
                                              error=resp.get("error"))) + "\n")
                    try:
                        wire.send(conn, resp)
                    except (ConnectionError, OSError):
                        break
                    if req.get("method") == "close":
                        break
            if svc.ep is not None and not svc.ep.closed:
                finish_err = "client disconnected before close"
    except _ServerTerminate as exc:
        finish_err = str(exc)
    finally:
        svc.finish(error=finish_err)
        srv.close()
        try:
            os.unlink(a.socket)
        except OSError:
            pass


if __name__ == "__main__":
    main()
