"""Local inference server, LM Studio style: its own port (1234 by default), start/stop at will.

It serves only the inference API (OpenAI /v1/*, Anthropic /v1/messages, /health), never the Talos
management API, so it can be shared on the local network without handing out control of the app.

  * this PC only, or the whole local network
  * optional API key (its own key: it does not unlock the management API)
  * optional CORS, for browser and Electron apps (Obsidian, web UIs)
  * just-in-time loading: a request that names an installed model loads it, and an idle
    JIT-loaded model is unloaded after a while
  * a request log for the UI
"""

from __future__ import annotations

import collections
import json
import os
import secrets
import socket
import threading
import time
import urllib.parse
from typing import Any

from . import config, models, runtime, server
from .runtime import ENGINE

SETTINGS = ("server_autostart", "server_port", "server_lan", "server_auth", "server_key",
            "server_cors", "server_jit", "server_idle_ttl")
LOG: collections.deque[dict[str, Any]] = collections.deque(maxlen=300)
TOTALS = {"requests": 0, "tokens": 0}
JIT_WAIT_S = 3600            # a 700B model streamed from an SSD can take a while to start

_lock = threading.RLock()
_jit_lock = threading.Lock()
_srv: server.Server | None = None
_state: dict[str, Any] = {"running": False, "host": None, "port": None, "error": None, "started": None}
_jit: dict[str, Any] = {"path": None, "load_started": None}
_watcher: threading.Thread | None = None


# =========================================================================== models
def _api_id(m: dict[str, Any]) -> str:
    return runtime.model_alias(m)


def _loaded_path() -> str | None:
    if ENGINE.state in ("ready", "loading") and isinstance(ENGINE.model, dict):
        return ENGINE.model.get("path")
    return None


def available() -> list[dict[str, Any]]:
    """Installed models a client can name, loaded one first."""
    lp = _loaded_path()
    out = []
    for m in models.scan():
        if not m.get("complete") or m.get("drafter"):
            continue
        out.append({"id": _api_id(m), "name": m["name"], "quant": m.get("quant"), "size": m.get("size"),
                    "path": m["path"], "model_id": m["id"], "loaded": m["path"] == lp,
                    "state": ("loaded" if ENGINE.state == "ready" else ENGINE.state) if m["path"] == lp else "not-loaded"})
    out.sort(key=lambda x: not x["loaded"])
    return out


def openai_models() -> dict[str, Any]:
    data = []
    if ENGINE.kind == "vllm" and ENGINE.state == "ready" and ENGINE.served_name:
        data.append({"id": ENGINE.served_name, "object": "model", "created": int(ENGINE.loaded_at or 0),
                     "owned_by": "vllm", "state": "loaded"})
    jit = config.get("server_jit")
    for m in available():
        if not jit and not m["loaded"]:
            continue
        try:
            created = int(os.path.getmtime(m["path"]))
        except OSError:
            created = 0
        data.append({"id": m["id"], "object": "model", "created": created, "owned_by": "talos",
                     "state": m["state"], "quantization": m["quant"], "size_bytes": m["size"]})
    return {"object": "list", "data": data}


def resolve(name: str | None) -> dict[str, Any] | None:
    if not name:
        return None
    low = name.strip().lower()
    cands = [m for m in models.scan() if m.get("complete") and not m.get("drafter")]
    for m in cands:
        if low in (_api_id(m).lower(), m["name"].lower(), m["id"].lower(), m["path"].lower()):
            return m
    # "owner/repo" or a partial name: best unique-ish match
    for m in cands:
        if low in m["id"].lower() or low in _api_id(m).lower():
            return m
    return None


def _wait_ready(timeout: float) -> None:
    t0 = time.time()
    while ENGINE.state in ("loading", "stopping") and time.time() - t0 < timeout:
        time.sleep(0.25)


def ensure_model(name: str | None) -> tuple[int, str] | None:
    """Make sure a model that can answer this request is loaded. Returns (status, message) on failure."""
    if ENGINE.kind == "vllm" and ENGINE.state in ("ready", "loading"):
        _wait_ready(JIT_WAIT_S)
        return None if ENGINE.state == "ready" else (503, f"vLLM failed to start: {ENGINE.error}")
    want = resolve(name)
    if want is None:
        if ENGINE.state == "loading":
            _wait_ready(JIT_WAIT_S)
        if ENGINE.state == "ready":
            return None                      # unknown or no name: answer with the loaded model
        names = ", ".join(m["id"] for m in available()[:12]) or "none: download one in Talos first"
        if name:
            return 404, f"model {name!r} is not installed. Installed models: {names}"
        return 503, f"no model is loaded. Name one of these in the 'model' field: {names}"
    if _loaded_path() == want["path"]:
        _wait_ready(JIT_WAIT_S)
        return None if ENGINE.state == "ready" else (503, f"{_api_id(want)} failed to load: {ENGINE.error}")
    if not config.get("server_jit"):
        if ENGINE.state == "ready":
            return None                      # JIT off: always answer with whatever is loaded
        return 503, "no model is loaded and just-in-time loading is off (Talos > Server)"
    with _jit_lock:                          # one load at a time; later requests wait here
        if _loaded_path() != want["path"]:
            try:
                ENGINE.load(want["id"])
            except (ValueError, RuntimeError) as e:
                return 503, str(e)
            ENGINE.event("info", f"API request loaded {_api_id(want)} just in time")
            _jit.update(path=want["path"], load_started=ENGINE.load_started)
        _wait_ready(JIT_WAIT_S)
    if ENGINE.state != "ready":
        return 503, f"{_api_id(want)} failed to load: {ENGINE.error or ENGINE.state}"
    return None


# =========================================================================== handler
class ApiHandler(server.Handler):
    server_version = "Talos-API"

    # every response goes through end_headers: add CORS there, and note the status for the log
    def send_response(self, code, message=None):
        if getattr(self, "_log", None) is not None:
            self._log["status"] = code
        super().send_response(code, message)

    def end_headers(self):
        if config.get("server_cors") and self.headers.get("Origin"):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Expose-Headers", "*")
        super().end_headers()

    def do_OPTIONS(self):
        self._log = None
        self.send_response(204)
        if config.get("server_cors"):
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers",
                             self.headers.get("Access-Control-Request-Headers") or "Authorization, Content-Type")
            self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _deny(self) -> tuple[int, str] | None:
        if config.get("server_auth") and config.get("server_key"):
            key = config.get("server_key")
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {key}" and self.headers.get("x-api-key") != key:
                return 401, "invalid or missing API key (send Authorization: Bearer <key>)"
        if not config.get("server_lan"):
            host = (self.headers.get("Host") or "").lower()
            hostname = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
            if hostname not in server.LOOPBACK_NAMES:
                return 403, "forbidden host"           # DNS rebinding guard
        if self.headers.get("Origin") and not config.get("server_cors"):
            return 403, "requests from web pages are blocked: turn on CORS in Talos > Server to allow them"
        return None

    def _dispatch(self, method: str) -> None:
        url = urllib.parse.urlsplit(self.path)
        path = url.path.rstrip("/") or "/"
        t0 = time.time()
        self._log = {"t": t0, "client": self.client_address[0], "method": method, "path": path,
                     "model": None, "status": None, "ms": None, "tokens": None, "tok_s": None, "stream": False}
        try:
            bad = self._deny()
            if bad:
                return self._send(bad[0], {"error": {"message": bad[1], "type": "forbidden" if bad[0] == 403 else "auth"}})
            if method == "GET" and path in ("/v1/models", "/api/v0/models"):
                return self._send(200, openai_models())
            if method == "GET" and path.startswith("/v1/models/"):
                mid = urllib.parse.unquote(path[len("/v1/models/"):])
                hit = next((m for m in openai_models()["data"] if m["id"] == mid), None)
                return self._send(200, hit) if hit else self._send(404, {"error": {"message": f"model {mid!r} not found"}})
            if path in ("/health", "/v1/health"):
                return self._send(200, {"status": "ok", "model": ENGINE.state})
            if path.startswith("/v1/") and method in ("GET", "POST"):
                body = self._body() if method == "POST" else None
                name = None
                if body:
                    try:
                        req = json.loads(body)
                        name = req.get("model") if isinstance(req, dict) else None
                        self._log["stream"] = bool(isinstance(req, dict) and req.get("stream"))
                    except ValueError:
                        return self._send(400, {"error": {"message": "request body is not valid JSON"}})
                self._log["model"] = name
                fail = ensure_model(name)
                if fail:
                    return self._send(fail[0], {"error": {"message": fail[1], "type": "model_unavailable"}})
                if not self._log["model"] and isinstance(ENGINE.model, dict):
                    self._log["model"] = _api_id(ENGINE.model)
                return self._proxy(method, path + (("?" + url.query) if url.query else ""), body)
            self._send(404, {"error": {"message": f"unknown endpoint {method} {path}. Talos serves the OpenAI API under /v1"}})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self._log["status"] = self._log["status"] or 499
        except Exception as e:  # never take the listener down
            try:
                self._send(500, {"error": {"message": f"{type(e).__name__}: {e}"}})
            except Exception:
                pass
        finally:
            self._log["ms"] = round((time.time() - t0) * 1000)
            LOG.append(self._log)
            TOTALS["requests"] += 1
            TOTALS["tokens"] += self._log.get("tokens") or 0

    def _record(self, data: bytes) -> None:
        super()._record(data)
        try:
            d = json.loads(data)
        except ValueError:
            return
        u, t = d.get("usage") or {}, d.get("timings") or {}
        if u.get("completion_tokens") is not None:
            self._log["tokens"] = u["completion_tokens"]
        elif t.get("predicted_n"):
            self._log["tokens"] = t["predicted_n"]
        if t.get("predicted_per_second"):
            self._log["tok_s"] = round(t["predicted_per_second"], 1)
        elif self._log.get("tokens") and ENGINE.kind == "vllm" and ENGINE.stats.get("tok_s"):
            self._log["tok_s"] = ENGINE.stats["tok_s"]


# =========================================================================== lifecycle
def lan_addresses() -> list[str]:
    ips: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:  # the address of the default route; UDP connect sends nothing
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    ips = {ip for ip in ips if not ip.startswith(("127.", "169.254.", "0."))}
    return sorted(ips, key=lambda ip: (not ip.startswith("192.168."), not ip.startswith("10."), ip))


def _port_busy(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def start(fallback: bool = False) -> dict[str, Any]:
    """(Re)start on the configured port. fallback=True tries the next few ports if it is taken."""
    global _srv, _watcher
    with _lock:
        stop()
        if config.get("server_auth") and not config.get("server_key"):
            config.update({"server_key": new_key()})
        host = "0.0.0.0" if config.get("server_lan") else "127.0.0.1"
        base = int(config.get("server_port") or 1234)
        err = None
        for p in (range(base, base + 10) if fallback else [base]):
            if _port_busy(p):
                err = f"port {p} is already in use" + (" (LM Studio also uses 1234)" if p == 1234 else "")
                continue
            try:
                _srv = server.Server((host, p), ApiHandler)
            except OSError as e:
                err = f"cannot listen on {host}:{p}: {e.strerror or e}"
                continue
            threading.Thread(target=_srv.serve_forever, daemon=True, name="talos-api").start()
            busy = f"port {base} is taken" + (" (LM Studio uses it)" if base == 1234 else "")
            _state.update(running=True, host=host, port=p, started=time.time(),
                          error=None if p == base else f"{busy}, so Talos is on {p}. Stop the other app or pick another port to change it.")
            break
        else:
            _state.update(running=False, host=host, port=base, error=err, started=None)
        if _watcher is None or not _watcher.is_alive():
            _watcher = threading.Thread(target=_idle_watch, daemon=True, name="talos-api-idle")
            _watcher.start()
    return status()


def stop() -> None:
    global _srv
    with _lock:
        srv, _srv = _srv, None
        if srv:
            srv.shutdown()
            srv.server_close()
        _state.update(running=False, started=None)


def is_running() -> bool:
    return bool(_state["running"])


def new_key() -> str:
    return "talos-" + secrets.token_urlsafe(24)


def _idle_watch() -> None:
    """Unload a model the API loaded just in time once nobody has used it for server_idle_ttl minutes."""
    while True:
        time.sleep(20)
        ttl = float(config.get("server_idle_ttl") or 0)
        if ttl <= 0 or not _jit["path"] or ENGINE.state != "ready":
            continue
        if _loaded_path() != _jit["path"] or ENGINE.load_started != _jit["load_started"]:
            _jit.update(path=None, load_started=None)   # someone loaded a model by hand: leave it alone
            continue
        last = max(getattr(ENGINE, "last_used", 0) or 0, ENGINE.loaded_at or 0)
        if time.time() - last > ttl * 60:
            name = _api_id(ENGINE.model) if isinstance(ENGINE.model, dict) else "model"
            ENGINE.unload()
            ENGINE.event("info", f"unloaded {name}: idle for {int(ttl)} min after a just-in-time load")
            _jit.update(path=None, load_started=None)


def status(n: int = 100) -> dict[str, Any]:
    st = dict(_state)
    port, lan = st["port"] or int(config.get("server_port") or 1234), config.get("server_lan")
    st.update({
        "url": f"http://127.0.0.1:{port}/v1",
        "lan": bool(lan), "lan_urls": [f"http://{ip}:{port}/v1" for ip in lan_addresses()] if lan else [],
        "settings": {k: config.get(k) for k in SETTINGS},
        "requests": list(LOG)[-n:][::-1], "totals": dict(TOTALS),
        "models": [{k: v for k, v in m.items() if k != "path"} for m in available()],
        "jit_loaded": bool(_jit["path"] and _jit["path"] == _loaded_path()),
    })
    return st


def summary() -> dict[str, Any]:
    """Small block for /api/status."""
    return {"running": _state["running"], "port": _state["port"], "lan": bool(config.get("server_lan")),
            "error": _state["error"]}
