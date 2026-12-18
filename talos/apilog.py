"""Who uses Talos's API, and how: connected apps and a request log. Never the prompts or the answers.

Every request another app sends (to the local server on its own port, or to /v1 on Talos's port) gets one
log entry: time, app, address, endpoint, model, status, token counts, time to the first token, speed and
how long it took. Request and response bodies are read only for the model name, the stream flag and the
token counts; their text is never stored, shown or written to disk. Error messages from the engine are cut
before anything quoted, so a parse error can't carry a piece of a prompt into the log.

Talos's own window and terminal mark their requests (X-Talos-Client) and are left out.

People can get their own API key for the local server ("named users"): requests that carry it are shown under
that person's name. Only a hash of each key is kept; the key itself is shown once, when it is made.
"""

from __future__ import annotations

import collections
import hashlib
import hmac
import itertools
import json
import re
import secrets
import threading
import time
from typing import Any, Callable

from . import paths

LOG: collections.deque[dict[str, Any]] = collections.deque(maxlen=500)
TOTALS = {"requests": 0, "tokens": 0, "prompt_tokens": 0, "errors": 0}
CLIENTS: dict[str, dict[str, Any]] = {}
ACTIVE: dict[int, dict[str, Any]] = {}     # requests running right now, by id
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


# --------------------------------------------------------------------------- named users (API keys)

def key_hash(key: str) -> str:
    return hashlib.sha256(("talos-user-key:" + key).encode("utf-8")).hexdigest()


def _bearer(headers: Any) -> str:
    auth = (headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return (headers.get("x-api-key") or "").strip()


def list_users() -> list[dict[str, Any]]:
    from . import config
    return [{k: v for k, v in u.items() if k != "hash"} for u in (config.get("server_users") or [])]


def user_for(headers: Any) -> dict[str, Any] | None:
    """The named user whose key this request carries (enabled keys only), or None."""
    from . import config
    key = _bearer(headers)
    if not key.startswith("tk-"):
        return None
    h = key_hash(key)
    for u in config.get("server_users") or []:
        if u.get("enabled", True) and hmac.compare_digest(str(u.get("hash", "")), h):
            return u
    return None


def create_user(name: str) -> tuple[dict[str, Any], str]:
    """A new named user. Returns (record without the hash, key): the key is never stored or shown again."""
    from . import config
    name = _clip(name, 40)
    if not name:
        raise ValueError("give the user a name")
    users = list(config.get("server_users") or [])
    if any(u.get("name", "").lower() == name.lower() for u in users):
        raise ValueError(f"there is already a user called {name}")
    key = "tk-" + secrets.token_urlsafe(24)
    rec = {"id": secrets.token_hex(4), "name": name, "hash": key_hash(key), "hint": f"{key[:6]}…{key[-4:]}",
           "created": time.time(), "enabled": True}
    config.update({"server_users": users + [rec]})
    return {k: v for k, v in rec.items() if k != "hash"}, key


def set_user(uid: str, enabled: bool | None = None, delete: bool = False, name: str | None = None) -> None:
    from . import config
    users = list(config.get("server_users") or [])
    hit = next((u for u in users if u.get("id") == uid), None)
    if not hit:
        raise ValueError("no such user")
    if delete:
        users.remove(hit)
    else:
        hit = dict(hit)
        if enabled is not None:
            hit["enabled"] = bool(enabled)
        if name:
            hit["name"] = _clip(name, 40)
        users = [hit if u.get("id") == uid else u for u in users]
    config.update({"server_users": users})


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
    try:
        user = user_for(h)
    except Exception:
        user = None
    path = (handler.path.split("?", 1)[0].rstrip("/") or "/")[:120]   # never the query string
    now = time.time()
    entry = {"id": next(_seq), "t": now, "client": ip, "local": ip in LOOPBACK, "app": app, "via": via,
             "method": handler.command, "path": path, "model": None, "status": None, "ms": None,
             "ttft_ms": None, "prompt_tokens": None, "tokens": None, "tok_s": None, "stream": False,
             "finish": None, "error": None, "count": 1, "user": user["name"] if user else None,
             "user_id": user["id"] if user else None, "live_tokens": 0, "est_prompt_tokens": None}
    key = f"user:{user['id']}" if user else f"{ip}|{app}"
    with _lock:
        c = CLIENTS.get(key)
        fresh = c is None or now - c["last"] > NEW_AFTER_S
        if c is None:
            c = CLIENTS[key] = {"key": key, "app": app, "client": ip, "local": ip in LOOPBACK, "first": now,
                                "last": now, "requests": 0, "tokens": 0, "prompt_tokens": 0, "errors": 0,
                                "active": 0, "via": [], "agent": _clip(h.get("User-Agent"), 120),
                                "last_status": None, "last_model": None, "user": entry["user"],
                                "user_id": entry["user_id"], "apps": [], "addresses": []}
        c["last"] = now
        c["active"] += 1
        c["requests"] += 1
        c["app"], c["client"], c["local"] = app, ip, ip in LOOPBACK
        for field, val in (("via", via), ("apps", app), ("addresses", ip)):
            if val not in c.setdefault(field, []):
                c[field] = (c[field] + [val])[-6:]
        if fresh:
            c["since"] = now
        snapshot = dict(c)
        entry["_key"] = key
        if handler.command == "POST":
            ACTIVE[entry["id"]] = entry
    if fresh and on_connect:
        where = "this PC" if entry["local"] else ip
        who = f"{entry['user']} ({app})" if entry["user"] else app
        try:
            on_connect(f"{who} connected from {where} · {via}", snapshot)
        except Exception:
            pass
    return entry


def note_size(entry: dict[str, Any] | None, nbytes: int) -> None:
    """Roughly how many prompt tokens a request carries, from its size alone (about 4 bytes a token):
    enough to show who is using how much of the KV cache before the engine reports exact counts."""
    if entry is not None and nbytes:
        entry["est_prompt_tokens"] = max(1, nbytes // 4)


def progress(entry: dict[str, Any] | None, tokens: int) -> None:
    """A streamed response sent `tokens` more tokens (one per chunk, as llama.cpp and vLLM stream)."""
    if entry is None or tokens <= 0:
        return
    if not entry.get("_t_first"):
        entry["_t_first"] = time.time()
    entry["live_tokens"] = entry.get("live_tokens", 0) + tokens


def _public(e: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in e.items() if not k.startswith("_")}


def active() -> list[dict[str, Any]]:
    """Requests running right now, with their live token count and speed."""
    now = time.time()
    out = []
    with _lock:
        items = list(ACTIVE.values())
    for e in items:
        d = _public(e)
        d["running_s"] = round(now - e["t"], 1)
        tf = e.get("_t_first")
        n = e.get("live_tokens") or 0
        d["live_tok_s"] = round((n - 1) / (now - tf), 1) if tf and n > 1 and now > tf else None
        d["phase"] = "generating" if n else "reading the prompt"
        out.append(d)
    out.sort(key=lambda d: d["t"])
    return out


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
    entry.pop("_t_first", None)
    if not entry.get("tokens") and entry.get("live_tokens"):
        entry["tokens"] = entry["live_tokens"]
    st = entry.get("status") or 0
    with _lock:
        ACTIVE.pop(entry["id"], None)
        c = CLIENTS.get(key)
        if c:
            c["active"] = max(0, c["active"] - 1)
            c["tokens"] += entry.get("tokens") or 0
            c["prompt_tokens"] = c.get("prompt_tokens", 0) + (entry.get("prompt_tokens") or 0)
            c["errors"] = c.get("errors", 0) + (1 if st >= 400 else 0)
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
        out = [dict(c, via=list(c["via"]), apps=list(c.get("apps") or []), addresses=list(c.get("addresses") or []))
               for c in CLIENTS.values()
               if not recent_only or c["active"] or now - c["last"] < RECENT_S]
    out.sort(key=lambda c: (-c["active"], -c["last"]))
    return out


def requests(n: int = 100) -> list[dict[str, Any]]:
    with _lock:
        return [dict(e) for e in list(LOG)[-n:][::-1]]


def summary() -> dict[str, Any]:
    recent = clients(recent_only=True)
    return {"apps": len(recent), "active": sum(1 for c in recent if c["active"]),
            "names": [c.get("user") or c["app"] for c in recent[:4]], "requests": TOTALS["requests"]}


def clear() -> None:
    with _lock:
        LOG.clear()
        for k in TOTALS:
            TOTALS[k] = 0
        for key in [k for k, c in CLIENTS.items() if not c["active"]]:
            del CLIENTS[key]


def log_file() -> str:
    return str(paths.logs_dir() / "api-requests.jsonl")
