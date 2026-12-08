"""Offline unit tests for compass2_plus (no external network, no API key, no simulator required).

    python3 -m unittest discover -s tests -v
    python3 tests/test_llm_shim.py
"""
import base64
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16


class MockUpstream(BaseHTTPRequestHandler):
    seen = []
    mode = "chat_ok"

    def log_message(self, *a):
        pass

    def _reply(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(dict(path=self.path, auth=self.headers.get("Authorization"), body=body))
        if self.path.endswith("/chat/completions"):
            if self.mode == "responses_only":
                return self._reply(404, {"error": {"message": "This model is only supported in v1/responses."}})
            sch = ((body.get("response_format") or {}).get("json_schema") or {}).get("schema") or {}
            if self.mode == "reject_bounds" and "minimum" in json.dumps(sch):
                return self._reply(400, {"error": {"message": "Invalid schema: 'minimum' is not permitted."}})
            return self._reply(200, {
                "model": body["model"],
                "choices": [{"message": {"content": json.dumps({"choice": 2})}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 50,
                          "prompt_tokens_details": {"cached_tokens": 200},
                          "completion_tokens_details": {"reasoning_tokens": 30}},
            })
        if self.path.endswith("/responses"):
            return self._reply(200, {
                "model": body["model"],
                "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps({"choice": 5})}]}],
                "usage": {"input_tokens": 800, "output_tokens": 40,
                          "input_tokens_details": {"cached_tokens": 100},
                          "output_tokens_details": {"reasoning_tokens": 20}},
            })
        # mock broker /call
        return self._reply(200, {
            "id": body["id"], "returncode": 0, "output": json.dumps({"choice": 3}), "stderr": "",
            "events": json.dumps({"type": "turn.completed", "usage": {"input_tokens": 7, "output_tokens": 1}}) + "\n",
        })


def _stop_server(srv):
    srv.shutdown()
    srv.server_close()
def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _post(url, body):
    req = urllib.request.Request(url + "/call", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


class Compass2PlusTests(unittest.TestCase):
    def setUp(self):
        self._env_backup = dict(os.environ)
        MockUpstream.seen = []
        MockUpstream.mode = "chat_ok"

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env_backup)

    def test_openai_chat_and_broker_modes(self):
        from compass2_plus.llm_shim import Shim, make_handler

        srv_mock, mock = _serve(MockUpstream)
        self.addCleanup(_stop_server, srv_mock)
        tmp = Path(tempfile.mkdtemp())
        img = tmp / "front.png"
        img.write_bytes(PNG)
        schema = {"type": "object", "properties": {"choice": {"type": "integer"}},
                  "required": ["choice"], "additionalProperties": False}
        body = {"id": "t1", "prompt": "pick one", "model": "gpt-6.1-sol", "effort": "medium", "timeout": 30,
                "schema": schema, "images": [str(img)],
                "images_inline": [{"name": "overlay.png", "b64": base64.b64encode(PNG).decode()}]}

        os.environ.update(COMPASS_LLM_BASE_URL=mock + "/v1", COMPASS_LLM_MODEL="test-model",
                          COMPASS_LLM_API_KEY="k-test", COMPASS_LLM_API="auto")
        srv_shim, shim = _serve(make_handler(Shim("openai", tmp / "calls.jsonl")))
        self.addCleanup(_stop_server, srv_shim)
        res = _post(shim, body)
        req = MockUpstream.seen[-1]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["auth"], "Bearer k-test")
        b = req["body"]
        self.assertEqual(b["model"], "test-model")
        self.assertEqual(b["reasoning_effort"], "medium")
        self.assertEqual(b["response_format"]["json_schema"]["schema"], schema)
        self.assertTrue(b["response_format"]["json_schema"]["strict"])
        parts = b["messages"][0]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "pick one"})
        self.assertEqual([p["image_url"]["url"][:22] for p in parts[1:]], ["data:image/png;base64,"] * 2)
        self.assertEqual(res["returncode"], 0)
        self.assertEqual(json.loads(res["output"]), {"choice": 2})
        ev = [json.loads(l) for l in res["events"].splitlines()]
        self.assertEqual(ev, [{"type": "turn.completed", "usage": {
            "input_tokens": 1000, "cached_input_tokens": 200, "output_tokens": 50,
            "reasoning_output_tokens": 30, "model": "test-model"}}])
        log = [json.loads(l) for l in (tmp / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(len(log), 1)
        self.assertNotIn("k-test", json.dumps(log))
        self.assertNotIn("b64", json.dumps(log))

        os.environ["COMPASS_LLM_UPSTREAM"] = mock
        srv_shim2, shim2 = _serve(make_handler(Shim("broker", tmp / "calls2.jsonl")))
        self.addCleanup(_stop_server, srv_shim2)
        res2 = _post(shim2, body)
        fwd = MockUpstream.seen[-1]["body"]
        self.assertEqual(MockUpstream.seen[-1]["path"], "/call")
        self.assertNotIn("images", fwd)
        self.assertEqual(len(fwd["images_inline"]), 2)
        self.assertEqual(json.loads(res2["output"]), {"choice": 3})
        self.assertIn('"input_tokens": 7', res2["events"])

    def test_responses_api_auto_fallback_and_strict_schema_bounds_retry(self):
        from compass2_plus.llm_shim import Shim, make_handler

        srv_mock, mock = _serve(MockUpstream)
        self.addCleanup(_stop_server, srv_mock)
        tmp = Path(tempfile.mkdtemp())
        bounded_schema = {
            "type": "object",
            "properties": {"choice": {"type": "integer", "minimum": 0, "maximum": 4}},
            "required": ["choice"],
            "additionalProperties": False,
        }
        body = {"id": "t2", "prompt": "route", "model": "gpt-6.1-sol", "effort": "medium", "timeout": 30,
                "schema": bounded_schema, "images_inline": []}

        # 1. Strict schema HTTP 400 fallback strips minimum/maximum and succeeds on retry
        MockUpstream.mode = "reject_bounds"
        os.environ.update(COMPASS_LLM_BASE_URL=mock + "/v1", COMPASS_LLM_MODEL="test-model",
                          COMPASS_LLM_API_KEY="k-test", COMPASS_LLM_API="chat")
        srv_shim, shim = _serve(make_handler(Shim("openai", tmp / "bounds.jsonl")))
        self.addCleanup(_stop_server, srv_shim)
        res = _post(shim, body)
        self.assertEqual(res["returncode"], 0)
        self.assertEqual(json.loads(res["output"]), {"choice": 2})
        self.assertEqual(len(MockUpstream.seen), 2)
        retried_schema = MockUpstream.seen[-1]["body"]["response_format"]["json_schema"]["schema"]
        self.assertNotIn("minimum", json.dumps(retried_schema))

        # 2. Responses-only model automatically falls back from /v1/chat/completions to /v1/responses
        MockUpstream.seen = []
        MockUpstream.mode = "responses_only"
        os.environ["COMPASS_LLM_API"] = "auto"
        srv_shim2, shim2 = _serve(make_handler(Shim("openai", tmp / "resp.jsonl")))
        self.addCleanup(_stop_server, srv_shim2)
        res2 = _post(shim2, body)
        self.assertEqual(res2["returncode"], 0)
        self.assertEqual(json.loads(res2["output"]), {"choice": 5})
        self.assertEqual([r["path"] for r in MockUpstream.seen], ["/v1/chat/completions", "/v1/responses"])

    def test_dispatch_inline_images_and_worker_port_pool(self):
        from compass2_plus.dispatch import program_env
        from compass2_plus.eval_plus import make_port_pool, parse_policy_servers

        local_env = program_env({"COMPASS_LLM_BROKER": "http://127.0.0.1:8770", "COMPASS_LLM_BROKER_INLINE": "1"})
        self.assertNotIn("COMPASS_LLM_BROKER_INLINE", local_env)

        remote_env = program_env({"COMPASS_LLM_BROKER": "http://broker.example.internal:8770"})
        self.assertEqual(remote_env.get("COMPASS_LLM_BROKER_INLINE"), "1")

        forced_env = program_env({"COMPASS_LLM_BROKER": "http://127.0.0.1:8770"}, inline_images=True)
        self.assertEqual(forced_env.get("COMPASS_LLM_BROKER_INLINE"), "1")

        servers = parse_policy_servers("127.0.0.1:8001,127.0.0.1:8002")
        self.assertEqual([p for p, _ in servers], [8001, 8002])
        pool = make_port_pool(servers, workers=2)
        self.assertEqual({pool.get(), pool.get()}, {8001, 8002})
        with self.assertRaises(ValueError):
            make_port_pool(parse_policy_servers("127.0.0.1:8001"), workers=2)

    def test_sim_server_sigterm_writes_outcome_and_unlinks_socket(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy is not installed in this interpreter")
        bench = Path(os.environ.get("ROBOMME_PLUS_REPO", "/tmp/robomme_benchmark"))
        if not (bench / "scripts" / "plus_eval" / "benchmark_io").is_dir():
            self.skipTest("ROBOMME_PLUS_REPO checkout not available")
        tmp = Path(tempfile.mkdtemp(dir="/tmp"))
        sock = tmp / "sig.sock"
        env = dict(os.environ, ROBOMME_PLUS_REPO=str(bench))
        proc = subprocess.Popen(
            [sys.executable, str(REPO / "compass2_plus" / "sim_server.py"),
             "--backend", "robomme", "--task", "BinFill", "--episode", "0",
             "--socket", str(sock), "--out", str(tmp)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
        )
        for _ in range(100):
            if sock.exists() or proc.poll() is not None:
                break
            time.sleep(0.05)
        self.assertTrue(sock.exists(), "sim_server failed to bind socket")
        t0 = time.time()
        os.killpg(proc.pid, signal.SIGTERM)
        proc.communicate(timeout=5.0)
        self.assertLess(time.time() - t0, 5.0)
        self.assertFalse(sock.exists(), "socket should be unlinked on SIGTERM")
        outcome = json.loads((tmp / "benchmark_outcome.json").read_text())
        self.assertEqual(outcome["official_status"], "not_started")
        self.assertIn("signal", outcome.get("server_error", ""))

    def test_cli_help_without_env_and_property_named_minimum(self):
        from compass2_plus.llm_shim import strip_strict_bounds

        sch = {
            "type": "object",
            "properties": {"minimum": {"type": "integer", "minimum": 0, "maximum": 4}},
            "required": ["minimum"],
            "additionalProperties": False,
        }
        cleaned, changed = strip_strict_bounds(sch)
        self.assertTrue(changed)
        self.assertIn("minimum", cleaned["properties"])
        self.assertEqual(cleaned["properties"]["minimum"], {"type": "integer"})

        env = {k: v for k, v in os.environ.items()
               if k not in ("ROBOMME_PLUS_REPO", "ROBOMME_POLICY_REPO", "COMPASS_LLM_BASE_URL")}
        for mod in ("dispatch", "eval_plus", "freeze_study", "sim_server", "llm_shim"):
            r = subprocess.run([sys.executable, "-B", "-m", f"compass2_plus.{mod}", "--help"],
                               cwd=str(REPO), env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(r.returncode, 0, f"{mod} --help failed: {r.stderr}")

    def test_eval_plus_fast_cleanup_on_early_method_crash(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy is not installed in this interpreter")
        bench = Path(os.environ.get("ROBOMME_PLUS_REPO", "/tmp/robomme_benchmark"))
        if not (bench / "scripts" / "plus_eval" / "benchmark_io").is_dir():
            self.skipTest("ROBOMME_PLUS_REPO checkout not available")

        import argparse
        from compass2_plus import eval_plus, tasks

        tmp = Path(tempfile.mkdtemp(dir="/tmp"))
        os.environ["ROBOMME_PLUS_REPO"] = str(bench)
        # Use a nonexistent --policy-python flag/command path? No, pass a fake python wrapper that exits 1 immediately
        fail_py = tmp / "fail_py.sh"
        fail_py.write_text("#!/bin/sh\nexit 1\n")
        fail_py.chmod(0o755)

        args = argparse.Namespace(
            backend="robomme", study=None, out=str(tmp / "out"), sock_dir=str(tmp),
            sim_python=sys.executable, policy_python=str(fail_py), max_steps=10, dataset="test",
            revision=None, keep_media=0, wall=30.0,
        )
        Path(args.out).mkdir(parents=True)
        t0 = time.time()
        row = eval_plus._run_episode_on_port(args, tasks.get("BinFill"), 0, "http://127.0.0.1:9", 8001)
        elapsed = time.time() - t0
        self.assertLess(elapsed, 12.0, f"expected fast cleanup, took {elapsed:.1f}s")
        self.assertEqual(row["status"], "error")
        self.assertFalse(row["success"])
        self.assertEqual(row["method_rc"], 1)
        self.assertEqual(list(tmp.glob("*.sock")), [])
        oc = json.loads((Path(args.out) / "BinFill" / "ep0" / "benchmark_outcome.json").read_text())
        self.assertEqual(oc["official_status"], "not_started")


if __name__ == "__main__":
    unittest.main()
