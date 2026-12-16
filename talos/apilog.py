"""Who uses Talos's API, and how: connected apps and a request log. Never the prompts or the answers.

Every request another app sends (to the local server on its own port, or to /v1 on Talos's port) gets one
log entry: time, app, address, endpoint, model, status, token counts, time to the first token, speed and
how long it took. Request and response bodies are read only for the model name, the stream flag and the
token counts; their text is never stored, shown or written to disk. Error messages from the engine are cut
before anything quoted, so a parse error can't carry a piece of a prompt into the log.

Talos's own window and terminal mark their requests (X-Talos-Client) and are left out.
"""

from __future__ import annotations

import collections
import itertools
import json
import re
import threading
import time
from typing import Any, Callable

from . import paths

LOG: collections.deque[dict[str, Any]] = collections.deque(maxlen=500)
TOTALS = {"requests": 0, "tokens": 0, "prompt_tokens": 0, "errors": 0}
CLIENTS: dict[str, dict[str, Any]] = {}
NEW_AFTER_S = 600          # an app that comes back after 10 quiet minutes is announced again
RECENT_S = 600             # "connected" in the status bar: seen in the last 10 minutes
FILE_MAX = 5 * 2 ** 20     # api-requests.jsonl rolls over at 5 MB
LIGHT = {("GET", "/v1/models"), ("GET", "/health"), ("GET", "/v1/health"), ("GET", "/api/v0/models"),
         ("GET", "/props")}
INTERNAL = {"window", "cli"}
LOOPBACK = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}

on_connect: Callable[[str, dict[str, Any]], None] | None = None   # set by the server: feed line + toast
on_request: Callable[[dict[str, Any]], None] | None = None         # talos-cli serve prints each request

_lock = threading.Lock()
_file_lock = threading.Lock()
_seq = itertools.count(1)

# User-Agent (lower case) -> app name. First match wins, so specific names come before generic libraries.
_AGENTS = [
    ("open-webui", "Open WebUI"), ("openwebui", "Open WebUI"), ("anythingllm", "AnythingLLM"), ("librechat", "LibreChat"),
    ("sillytavern", "SillyTavern"), ("msty", "Msty"), ("obsidian", "Obsidian"), ("cline", "Cline"),
    ("roo-code", "Roo Code"), ("kilo", "Kilo Code"), ("aider", "aider"), ("zed/", "Zed"), ("jetbrains", "JetBrains AI"),
    ("vscode", "VS Code"), ("cursor", "Cursor"), ("n8n", "n8n"), ("flowise", "Flowise"), ("dify", "Dify"),
    ("langchain", "LangChain"), ("llamaindex", "LlamaIndex"), ("litellm", "LiteLLM"),
    ("openai/python", "OpenAI Python SDK"), ("openai/js", "OpenAI JS SDK"), ("openai-node", "OpenAI JS SDK"),
    ("anthropic/python", "Anthropic Python SDK"), ("anthropic/js", "Anthropic JS SDK"),
    ("postmanruntime", "Postman"), ("insomnia", "Insomnia"), ("curl/", "curl"), ("wget", "Wget"),
    ("powershell", "PowerShell"), ("python-requests", "Python (requests)"), ("python-httpx", "Python (httpx)"),
    ("aiohttp", "Python (aiohttp)"), ("python-urllib", "Python (urllib)"), ("python", "Python"),
    ("axios", "Node.js (axios)"), ("node-fetch", "Node.js"), ("undici", "Node.js"), ("node", "Node.js"),
    ("go-http-client", "Go program"), ("okhttp", "Android app"), ("cfnetwork", "Apple app"),
    ("dart", "Flutter app"), ("java", "Java program"), ("electron", "Electron app"),
]
_CTRL = re.compile(r"[\x00-\x1f\x7f]+")


def clip(s: Any, n: int) -> str:
    s = _CTRL.sub(" ", str(s or "")).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


_clip = clip


def app_name(headers: Any) -> str:
    """A readable name for the calling app, from what it says about itself."""
    named = headers.get("X-Client-Name") or headers.get("X-Title")   # X-Title: OpenRouter-style app name
    if named:
        return _clip(named, 40)
    ua = headers.get("User-Agent") or ""
    low = ua.lower()
    origin = headers.get("Origin") or ""
    host = re.sub(r"^[a-z-]+://", "", origin.lower()).split("/")[0].split(":")[0] if origin else ""
    for needle, name in _AGENTS:
        if needle in low:
            return name
    if low.startswith("mozilla/"):
        return f"web page on {host}" if host else "web browser"
    if host:
        return _clip(host, 40)
    first = ua.split(" ")[0].split("/")[0] if ua else ""
    return _clip(first, 40) or "unknown app"


def safe_error(msg: Any) -> str:
    """An engine error without anything it quoted from the request."""
    text = msg.get("message") if isinstance(msg, dict) else msg
    text = re.split(r"""['"`«]|last read|near:|got:""", str(text or ""), maxsplit=1)[0]
    return _clip(text.strip(" :-,;"), 160)


def begin(handler: Any, via: str) -> dict[str, Any] | None:
    """Open a log entry for this request, or None for Talos's own window and terminal."""
    h = handler.headers
    if (h.get("X-Talos-Client") or "").strip().lower() in INTERNAL:
        return None
    ip = handler.client_address[0]
    app = app_name(h)
    path = (handler.path.split("?", 1)[0].rstrip("/") or "/")[:120]   # never the query string
    now = time.time()
    entry = {"id": next(_seq), "t": now, "client": ip, "local": ip in LOOPBACK, "app": app, "via": via,
             "method": handler.command, "path": path, "model": None, "status": None, "ms": None,
             "ttft_ms": None, "prompt_tokens": None, "tokens": None, "tok_s": None, "stream": False,
             "finish": None, "error": None, "count": 1}
    key = f"{ip}|{app}"
    with _lock:
        c = CLIENTS.get(key)
        fresh = c is None or now - c["last"] > NEW_AFTER_S
        if c is None:
            c = CLIENTS[key] = {"key": key, "app": app, "client": ip, "local": ip in LOOPBACK, "first": now,
                                "last": now, "requests": 0, "tokens": 0, "active": 0, "via": [],
                                "agent": _clip(h.get("User-Agent"), 120), "last_status": None, "last_model": None}
        c["last"] = now
        c["active"] += 1
        c["requests"] += 1
        if via not in c["via"]:
            c["via"].append(via)
        if fresh:
            c["since"] = now
        snapshot = dict(c)
    entry["_key"] = key
    if fresh and on_connect:
        where = "this PC" if entry["local"] else ip
        try:
            on_connect(f"{app} connected from {where} · {via}", snapshot)
        except Exception:
            pass
    return entry


def note_body(entry: dict[str, Any] | None, req: Any) -> None:
    """Take the model name and the stream flag from a request body (and nothing else)."""
    if entry is None or not isinstance(req, dict):
        return
    if isinstance(req.get("model"), str):
        entry["model"] = _clip(req["model"], 120)
    entry["stream"] = bool(req.get("stream"))


def note_response(entry: dict[str, Any] | None, d: Any, t0: float | None = None, t_first: float | None = None) -> None:
    """Token counts, speed and finish reason from a response (or its last stream chunk)."""
    if entry is None or not isinstance(d, dict):
        return
    u, t = d.get("usage") or {}, d.get("timings") or {}
    if u.get("prompt_tokens") is not None:
        entry["prompt_tokens"] = u["prompt_tokens"]
    elif u.get("input_tokens") is not None:
        entry["prompt_tokens"] = u["input_tokens"]
    elif t.get("prompt_n") is not None:
        entry["prompt_tokens"] = t["prompt_n"] + (t.get("cache_n") or 0)
    if u.get("completion_tokens") is not None:
        entry["tokens"] = u["completion_tokens"]
    elif u.get("output_tokens") is not None:
        entry["tokens"] = u["output_tokens"]
    elif t.get("predicted_n") is not None:
        entry["tokens"] = t["predicted_n"]
    if t.get("predicted_per_second"):
        entry["tok_s"] = round(t["predicted_per_second"], 1)
    elif entry.get("tokens") and t_first and entry["tokens"] > 1:
        dt = time.time() - t_first
        if dt > 0:
            entry["tok_s"] = round((entry["tokens"] - 1) / dt, 1)
    for ch in d.get("choices") or []:
        if isinstance(ch, dict) and ch.get("finish_reason"):
            entry["finish"] = _clip(ch["finish_reason"], 20)
    if d.get("stop_reason"):
        entry["finish"] = _clip(d["stop_reason"], 20)
    if d.get("error") is not None:
        entry["error"] = safe_error(d["error"])


def end(entry: dict[str, Any] | None, t0: float, t_first: float | None = None) -> None:
    if entry is None:
        return
    now = time.time()
    entry["ms"] = round((now - t0) * 1000)
    if t_first and entry["stream"]:
        entry["ttft_ms"] = round((t_first - t0) * 1000)
    key = entry.pop("_key", None)
    st = entry.get("status") or 0
    with _lock:
        c = CLIENTS.get(key)
        if c:
            c["active"] = max(0, c["active"] - 1)
            c["tokens"] += entry.get("tokens") or 0
            c["last"] = now
            c["last_status"] = st
            if entry.get("model"):
                c["last_model"] = entry["model"]
        TOTALS["requests"] += 1
        TOTALS["tokens"] += entry.get("tokens") or 0
        TOTALS["prompt_tokens"] += entry.get("prompt_tokens") or 0
        if st >= 400:
            TOTALS["errors"] += 1
        last = LOG[-1] if LOG else None
        if ((entry["method"], entry["path"]) in LIGHT and last and last.get("client") == entry["client"]
                and last.get("app") == entry["app"] and last.get("path") == entry["path"]
                and last.get("status") == entry["status"]):
            # an app polling /v1/models or /health: one line with a count, so it can't push real requests out
            last["count"] = last.get("count", 1) + 1
            last["t"], last["ms"] = entry["t"], entry["ms"]
            return
        LOG.append(entry)
    _write(entry)
    if on_request:
        try:
            on_request(dict(entry))
        except Exception:
            pass


def _write(entry: dict[str, Any]) -> None:
    try:
        with _file_lock:
            f = paths.logs_dir() / "api-requests.jsonl"
            if f.exists() and f.stat().st_size > FILE_MAX:
                old = f.with_name("api-requests.1.jsonl")
                old.unlink(missing_ok=True)
                f.rename(old)
            with f.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def clients(recent_only: bool = False) -> list[dict[str, Any]]:
    now = time.time()
    with _lock:
        out = [dict(c, via=list(c["via"])) for c in CLIENTS.values()
               if not recent_only or c["active"] or now - c["last"] < RECENT_S]
    out.sort(key=lambda c: (-c["active"], -c["last"]))
    return out


def requests(n: int = 100) -> list[dict[str, Any]]:
    with _lock:
        return [dict(e) for e in list(LOG)[-n:][::-1]]


def summary() -> dict[str, Any]:
    recent = clients(recent_only=True)
    return {"apps": len(recent), "active": sum(1 for c in recent if c["active"]),
            "names": [c["app"] for c in recent[:4]], "requests": TOTALS["requests"]}


def clear() -> None:
    with _lock:
        LOG.clear()
        for k in TOTALS:
            TOTALS[k] = 0
        for key in [k for k, c in CLIENTS.items() if not c["active"]]:
            del CLIENTS[key]


def log_file() -> str:
    return str(paths.logs_dir() / "api-requests.jsonl")
