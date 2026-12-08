"""Local LLM broker shim: serves the broker protocol of the frozen programs and calls a configurable API.

The frozen programs make every model call with ``POST $COMPASS_LLM_BROKER/call`` (compile_codex.broker_call,
tasks/answer_sheet.Asker). This shim listens on 127.0.0.1, answers that protocol, and forwards each call to

  openai  an OpenAI-compatible endpoint (default):
            COMPASS_LLM_BASE_URL          e.g. https://api.openai.com/v1  (required)
            COMPASS_LLM_MODEL             model name; default: the model the program asks for (gpt-6.1-sol)
            COMPASS_LLM_API_KEY           bearer key (falls back to OPENAI_API_KEY); never logged
            COMPASS_LLM_API               "auto" (default: Chat Completions, falling back to /responses if the
                                          model requires the Responses API), "chat", or "responses"
            COMPASS_LLM_EFFORT            "request" (default: send the program's reasoning effort),
                                          "none" (send none), or a fixed value such as "medium"
            COMPASS_LLM_STRICT            1 (default) strict JSON-schema output, 0 non-strict
            COMPASS_LLM_SANITIZE_SCHEMA   "auto" (default: send exact schema first; on HTTP 400 under strict
                                          mode, strip numeric/array bound keywords minItems/maxItems/minimum/maximum
                                          and retry once), "always", or "never"
  broker  another broker speaking the same protocol (COMPASS_LLM_UPSTREAM, e.g. http://127.0.0.1:8770); images
          are always forwarded inline. Used to test this shim against the development broker.

Request (from the programs): {"id", "prompt", "model", "effort", "timeout", "schema",
  "images_inline": [{"name", "b64"}] | "images": ["<local path>", ...]}
Reply: {"id", "returncode", "output" (JSON text that follows the schema, or null), "events" (JSON lines; one
  {"type": "turn.completed", "usage": {...}} event, the form the programs parse), "stderr", "usage", "timings"}.
Images are always sent to the API inline as base64 data URLs; image paths are read from the local disk.

Every call is appended to $COMPASS_LLM_LOG (default <log dir>/llm_calls.jsonl): prompt, image names and
sha256, schema, model, output, usage and timings, but no image bytes and no key.

    python -m compass2_plus.llm_shim --port 8771 [--backend openai|broker] [--log-dir DIR]
"""
import argparse
import base64
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_lock = threading.Lock()
_STRICT_BOUND_KEYS = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems"}


def _images(body):
    """[(name, bytes)] of the request's images, inline or read from local paths."""
    out = [(i.get("name") or f"image{k}.png", base64.b64decode(i["b64"]))
           for k, i in enumerate(body.get("images_inline") or [])]
    for p in body.get("images") or []:
        out.append((Path(p).name, Path(p).read_bytes()))
    return out


def _mime(name, data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(name.rsplit(".", 1)[-1].lower(),
                                                                                 "image/png")


def strip_strict_bounds(schema):
    """Return (cleaned_schema, changed) with numeric/array bound keywords removed for strict OpenAI backends."""
    if isinstance(schema, dict):
        out, changed = {}, False
        for k, v in schema.items():
            if k in _STRICT_BOUND_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool):
                changed = True
                continue
            cv, c = strip_strict_bounds(v)
            out[k] = cv
            changed = changed or c
        return out, changed
    if isinstance(schema, list):
        items = [strip_strict_bounds(x) for x in schema]
        return [x for x, _ in items], any(c for _, c in items)
    return schema, False


class _APIHTTPError(Exception):
    def __init__(self, code: int, detail: str):
        super().__init__(f"HTTP {code}: {detail}")
        self.code = code
        self.detail = detail


def _post(url, payload, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode(errors="replace")[:500]
        finally:
            exc.close()
        raise _APIHTTPError(exc.code, detail) from exc


def _resolve_effort(body, cfg):
    return body.get("effort") if cfg["effort"] == "request" else (None if cfg["effort"] == "none" else cfg["effort"])


def _call_chat_completions(body, images, cfg, schema):
    content = [{"type": "text", "text": body.get("prompt", "")}]
    for name, data in images:
        url = f"data:{_mime(name, data)};base64,{base64.b64encode(data).decode()}"
        content.append({"type": "image_url", "image_url": {"url": url}})
    payload = {"model": cfg["model"] or body.get("model"), "messages": [{"role": "user", "content": content}]}
    if schema:
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "output", "schema": schema, "strict": cfg["strict"]}}
    effort = _resolve_effort(body, cfg)
    if effort:
        payload["reasoning_effort"] = effort
    headers = {"Authorization": f"Bearer {cfg['key']}"} if cfg["key"] else {}
    timeout = float(body.get("timeout") or 150)
    res = _post(cfg["base_url"].rstrip("/") + "/chat/completions", payload, headers, timeout)
    msg = (res.get("choices") or [{}])[0].get("message") or {}
    out = msg.get("content")
    if isinstance(out, list):                               # some servers return content parts
        out = "".join(p.get("text", "") for p in out if isinstance(p, dict))
    u = res.get("usage") or {}
    usage = dict(input_tokens=u.get("prompt_tokens", u.get("input_tokens", 0)),
                 cached_input_tokens=((u.get("prompt_tokens_details") or u.get("input_tokens_details") or {})
                                      .get("cached_tokens", 0)),
                 output_tokens=u.get("completion_tokens", u.get("output_tokens", 0)),
                 reasoning_output_tokens=((u.get("completion_tokens_details") or u.get("output_tokens_details") or {})
                                          .get("reasoning_tokens", 0)),
                 model=res.get("model") or payload["model"])
    refusal = msg.get("refusal")
    return (out if out else None), usage, (f"refusal: {refusal}" if refusal else ""), None


def _call_responses_api(body, images, cfg, schema):
    content = [{"type": "input_text", "text": body.get("prompt", "")}]
    for name, data in images:
        url = f"data:{_mime(name, data)};base64,{base64.b64encode(data).decode()}"
        content.append({"type": "input_image", "image_url": url})
    payload = {"model": cfg["model"] or body.get("model"), "input": [{"role": "user", "content": content}]}
    if schema:
        payload["text"] = {"format": {"type": "json_schema", "name": "output", "schema": schema,
                                      "strict": cfg["strict"]}}
    effort = _resolve_effort(body, cfg)
    if effort:
        payload["reasoning"] = {"effort": effort}
    headers = {"Authorization": f"Bearer {cfg['key']}"} if cfg["key"] else {}
    timeout = float(body.get("timeout") or 150)
    res = _post(cfg["base_url"].rstrip("/") + "/responses", payload, headers, timeout)
    out = res.get("output_text")
    refusal = None
    if not out:
        texts = []
        for item in res.get("output") or []:
            if not isinstance(item, dict):
                continue
            for part in item.get("content") or []:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in ("output_text", "text") and part.get("text"):
                    texts.append(part["text"])
                elif part.get("type") == "refusal" and part.get("refusal"):
                    refusal = part["refusal"]
        out = "".join(texts) if texts else None
    u = res.get("usage") or {}
    usage = dict(input_tokens=u.get("input_tokens", u.get("prompt_tokens", 0)),
                 cached_input_tokens=((u.get("input_tokens_details") or u.get("prompt_tokens_details") or {})
                                      .get("cached_tokens", 0)),
                 output_tokens=u.get("output_tokens", u.get("completion_tokens", 0)),
                 reasoning_output_tokens=((u.get("output_tokens_details") or u.get("completion_tokens_details") or {})
                                          .get("reasoning_tokens", 0)),
                 model=res.get("model") or payload["model"])
    return (out if out else None), usage, (f"refusal: {refusal}" if refusal else ""), None


def _needs_responses_api(exc: _APIHTTPError) -> bool:
    low = exc.detail.lower()
    return exc.code in (400, 404) and ("v1/responses" in low or ("responses" in low and "chat/completions" in low))


def call_openai(body, images, cfg):
    """One OpenAI-compatible API call (Chat Completions or Responses API, with optional strict-schema fallback)."""
    raw_schema = body.get("schema")
    clean_schema, had_bounds = strip_strict_bounds(raw_schema) if (raw_schema and cfg["strict"]) else (raw_schema, False)
    schema = clean_schema if cfg["sanitize_schema"] == "always" else raw_schema
    can_retry_schema = bool(raw_schema and cfg["strict"] and cfg["sanitize_schema"] == "auto" and had_bounds)

    api = cfg["api"]
    fn = _call_responses_api if api == "responses" else _call_chat_completions
    try:
        return fn(body, images, cfg, schema)
    except _APIHTTPError as exc:
        if api == "auto" and _needs_responses_api(exc):
            fn = _call_responses_api
            try:
                return fn(body, images, cfg, schema)
            except _APIHTTPError as exc2:
                exc = exc2
        if exc.code == 400 and can_retry_schema:
            return fn(body, images, cfg, clean_schema)
        raise


def call_broker(body, images, cfg):
    fwd = {k: v for k, v in body.items() if k not in ("images", "images_inline")}
    fwd["images_inline"] = [{"name": n, "b64": base64.b64encode(d).decode()} for n, d in images]
    res = _post(cfg["upstream"].rstrip("/") + "/call", fwd, {}, float(body.get("timeout") or 150) + 90)
    usage = res.get("usage") or {}
    for line in (res.get("events") or "").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "turn.completed":
            usage = e.get("usage") or usage
    return res.get("output"), usage, res.get("stderr") or "", res.get("events")


class Shim:
    def __init__(self, backend, log_path):
        self.backend, self.log_path = backend, Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        api = os.environ.get("COMPASS_LLM_API", "auto").lower()
        if api not in ("auto", "chat", "responses"):
            raise SystemExit(f"COMPASS_LLM_API must be auto, chat, or responses (got {api!r})")
        sanitize = os.environ.get("COMPASS_LLM_SANITIZE_SCHEMA", "auto").lower()
        if sanitize in ("1", "true"):
            sanitize = "always"
        elif sanitize in ("0", "false"):
            sanitize = "never"
        if sanitize not in ("auto", "always", "never"):
            raise SystemExit(f"COMPASS_LLM_SANITIZE_SCHEMA must be auto, always, or never (got {sanitize!r})")
        self.cfg = dict(base_url=os.environ.get("COMPASS_LLM_BASE_URL", ""),
                        model=os.environ.get("COMPASS_LLM_MODEL", ""),
                        key=os.environ.get("COMPASS_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", ""),
                        api=api,
                        effort=os.environ.get("COMPASS_LLM_EFFORT", "request"),
                        strict=os.environ.get("COMPASS_LLM_STRICT", "1") != "0",
                        sanitize_schema=sanitize,
                        upstream=os.environ.get("COMPASS_LLM_UPSTREAM", "http://127.0.0.1:8770"))
        if backend == "openai" and not self.cfg["base_url"]:
            raise SystemExit("COMPASS_LLM_BASE_URL is required for the openai backend")
        self.calls = 0

    def describe(self):
        return dict(backend=self.backend, model=self.cfg["model"] or "(as requested)",
                    endpoint=self.cfg["base_url"] if self.backend == "openai" else self.cfg["upstream"],
                    api=self.cfg["api"] if self.backend == "openai" else "broker",
                    key_set=bool(self.cfg["key"]))

    def handle(self, body):
        rid = body.get("id") or f"call{self.calls}"
        t0 = time.time()
        images, out, usage, err, rc, events = [], None, {}, "", -1, None
        try:
            images = _images(body)
            fn = call_openai if self.backend == "openai" else call_broker
            out, usage, err, events = fn(body, images, self.cfg)
            rc = 0 if out is not None else 1
        except _APIHTTPError as exc:
            err = f"HTTP {exc.code}: {exc.detail[:400]}"
        except Exception as exc:          # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"[:400]
        wall = round(time.time() - t0, 2)
        if events is None:                  # the one event the programs parse for token usage
            events = json.dumps({"type": "turn.completed", "usage": usage}) + "\n" if usage else ""
        res = {"id": rid, "returncode": rc, "output": out, "events": events, "stderr": err, "usage": usage,
               "timings": {"wall_s": wall}}
        rec = dict(t=t0, id=rid, backend=self.backend, requested_model=body.get("model"), effort=body.get("effort"),
                   prompt=body.get("prompt"), schema=body.get("schema"),
                   images=[dict(name=n, bytes=len(d), sha256=hashlib.sha256(d).hexdigest()) for n, d in images],
                   output=out, usage=usage, returncode=rc, stderr=err, wall_s=wall)
        with _lock:
            self.calls += 1
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        return res


def make_handler(shim):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.split("?")[0] == "/health":
                return self.send_json(200, dict(ok=True, relay_alive=True, calls=shim.calls, **shim.describe()))
            self.send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path.split("?")[0] != "/call":
                return self.send_json(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except ValueError:
                return self.send_json(400, {"error": "bad JSON"})
            self.send_json(200, shim.handle(body))
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8771, help="0 picks a free port (printed on stdout)")
    ap.add_argument("--backend", choices=("openai", "broker"), default=os.environ.get("COMPASS_LLM_BACKEND", "openai"))
    ap.add_argument("--log-dir", default=".")
    a = ap.parse_args(argv)
    shim = Shim(a.backend, os.environ.get("COMPASS_LLM_LOG") or Path(a.log_dir) / "llm_calls.jsonl")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(shim))
    print(json.dumps(dict(listening=f"http://127.0.0.1:{srv.server_address[1]}", **shim.describe())), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
