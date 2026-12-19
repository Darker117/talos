"""HTTP server: desktop UI, the Talos management API and an OpenAI-compatible proxy.

  /                      the Talos UI
  /api/...               management (models, downloads, plans, engine, settings)
  /v1/...                OpenAI-compatible API, forwarded to the loaded model

The LM Studio-style local server (its own port, network sharing, JIT loading) is apiserver.py.
"""

from __future__ import annotations

import http.client
import json
import mimetypes
import os
import re
import shutil
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from . import (RELEASE_DATE, __version__, apilog, backend, catalog, config, finder, gguf, hardware, hub, models, monitor, net,
               loadopts, paths, planner, update, vllm_engine)
from .downloads import DownloadManager
from .runtime import ENGINE, plan_options

DOWNLOADS: DownloadManager | None = None
ROUTES: list[tuple[str, re.Pattern, Callable]] = []
STARTED = time.time()


def route(method: str, pattern: str):
    def deco(fn):
        ROUTES.append((method, re.compile("^" + pattern + "$"), fn))
        return fn
    return deco


class HTTPError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


# =========================================================================== api

UI_SEEN = {"last": 0.0, "bye": 0.0}


@route("POST", "/api/bye")
def api_bye(h, q, body):
    UI_SEEN["bye"] = time.time()
    return {"ok": True}


@route("GET", "/api/ui")
def api_ui(h, q, body):
    """Seconds since the window last polled (lets a second Talos.exe reuse the open window)."""
    last = UI_SEEN["last"]
    return {"age": time.time() - last if last else None}


@route("GET", "/api/status")
def api_status(h, q, body):
    UI_SEEN["last"] = time.time()
    hw, looking = backend.hardware_now()  # never waits for a GPU probe: the window asks every second
    b = backend.last_active()
    dl = DOWNLOADS.list() if DOWNLOADS else []
    return {
        "version": __version__, "release_date": RELEASE_DATE, "uptime": time.time() - STARTED,
        "engine": ENGINE.status(), "hardware": {**hw.to_dict(), "probing": looking}, "backend": b,
        "backend_install": backend.install_status(),
        "downloads_active": sum(1 for d in dl if d["state"] in ("downloading", "verifying", "queued")),
        "downloads": dl[:6], "models_dir": str(config.models_dir()),
        "api_server": _apiserver().summary(),
        "api_clients": apilog.summary(),
        "hidden_models": len(finder.hidden()),
        "update": update.summary(), "build": update.build_info(),
    }


@route("GET", "/api/update")
def api_update(h, q, body):
    """Update status; ?check=1 asks GitHub first."""
    if q.get("check"):
        try:
            update.check()
        except update.UpdateError:
            pass  # the reason is in status()["error"]
    return update.status()


@route("POST", "/api/update")
def api_update_do(h, q, body):
    """{"action": "check" | "install" | "channel", "channel": "main"|"dev"|""}"""
    act = body.get("action") or "check"
    if act == "channel":
        c = body.get("channel") or ""
        if c not in ("", "main", "dev"):
            raise ValueError("channel must be main or dev")
        config.update({"update_channel": c})
        act = "check"
    if act == "token":
        config.update({"github_token": str(body.get("token") or "").strip()})
        update.token(force=True)
        act = "check"
    if act == "check":
        try:
            update.check()
        except update.UpdateError:
            pass
        return update.status()
    if act == "install":
        try:
            return update.start_install(relaunch=True)
        except update.UpdateError as e:
            raise ValueError(str(e)) from None
    raise ValueError(f"unknown action {act!r}")


def _apiserver():
    from . import apiserver  # imported late: apiserver builds on this module's Handler
    return apiserver


@route("GET", "/api/server")
def api_server_status(h, q, body):
    return _apiserver().status(int(q.get("n", 100)))


@route("POST", "/api/server")
def api_server_control(h, q, body):
    """{"action": "start"|"stop"|"restart"|"clear"|"new_key", "settings": {...}}"""
    srv = _apiserver()
    changes = {k: v for k, v in (body.get("settings") or {}).items() if k in srv.SETTINGS}
    if "server_port" in changes:
        try:
            port = int(changes["server_port"])
        except (TypeError, ValueError):
            raise HTTPError(400, "port must be a number")
        if not 1024 <= port <= 65535 or port == int(config.get("port")):
            raise HTTPError(400, f"pick a port between 1024 and 65535 other than {config.get('port')}")
        changes["server_port"] = port
    if "server_idle_ttl" in changes:
        changes["server_idle_ttl"] = max(0, int(changes["server_idle_ttl"] or 0))
    if changes.get("server_auth") and not (changes.get("server_key") or config.get("server_key")):
        changes["server_key"] = srv.new_key()
    action = body.get("action")
    if action == "new_key":
        changes["server_key"] = srv.new_key()
    if changes:
        config.update(changes)
    if action in ("start", "restart") or (srv.is_running() and {"server_port", "server_lan"} & changes.keys()):
        srv.start()
    elif action == "stop":
        srv.stop()
    elif action == "clear":
        apilog.clear()
    return srv.status(int(q.get("n", 100)))


@route("GET", "/api/hardware")
def api_hardware(h, q, body):
    hw = backend.probe_hardware(force=q.get("refresh") == "1")
    return {**hw.to_dict(), "report": hardware.vendor_report(hw),
            "recommended_backend": backend.recommended_variant(hw)}


_vllm_cache: dict[str, Any] = {"at": 0.0, "data": None}


@route("GET", "/api/vllm")
def api_vllm(h, q, body):
    if q.get("refresh") == "1" or not _vllm_cache["data"] or time.time() - _vllm_cache["at"] > 120:
        _vllm_cache.update({"at": time.time(), "data": vllm_engine.detect()})
    return _vllm_cache["data"]


@route("GET", "/api/vllm/setup")
def api_vllm_setup_status(h, q, body):
    return vllm_engine.setup_status()


@route("POST", "/api/vllm/setup")
def api_vllm_setup(h, q, body):
    if body.get("action") == "remove":
        try:
            vllm_engine.remove_managed()
        except RuntimeError as e:
            raise HTTPError(409, str(e))
        _vllm_cache["data"] = None
        return vllm_engine.setup_status()
    target = body.get("target") or None
    if target and target not in vllm_engine.TARGETS:
        raise HTTPError(400, "unknown vLLM build")
    channel = body.get("channel") or None
    if channel and channel not in ("release", "nightly"):
        raise HTTPError(400, "unknown vLLM channel")
    _vllm_cache["data"] = None
    return vllm_engine.start_setup(target, channel)


# ----------------------------------------------------------------- monitor: users and resources
@route("GET", "/api/monitor")
def api_monitor(h, q, body):
    what = q.get("what", "all")
    out: dict[str, Any] = {"t": time.time()}
    if what in ("all", "users"):
        out["users"] = monitor.users(ENGINE)
    if what in ("all", "resources"):
        out["resources"] = monitor.resources(ENGINE)
    return out


@route("GET", "/api/waybar")
def api_waybar(h, q, body):
    return monitor.waybar(ENGINE)


@route("GET", "/api/users")
def api_users(h, q, body):
    return {"users": apilog.list_users(), "auth": bool(config.get("server_auth"))}


@route("POST", "/api/users")
def api_users_change(h, q, body):
    action = body.get("action")
    try:
        if action == "create":
            rec, key = apilog.create_user(str(body.get("name") or ""))
            if body.get("require", True) and not config.get("server_auth"):
                # a personal key only means something when the server asks for one
                config.update({"server_auth": True, "server_key": config.get("server_key") or _apiserver().new_key()})
            return {"user": rec, "key": key, "users": apilog.list_users(), "auth": bool(config.get("server_auth"))}
        if action in ("enable", "disable", "delete", "rename"):
            apilog.set_user(str(body.get("id") or ""), enabled={"enable": True, "disable": False}.get(action),
                            delete=action == "delete", name=body.get("name") if action == "rename" else None)
            return {"users": apilog.list_users(), "auth": bool(config.get("server_auth"))}
    except ValueError as e:
        raise HTTPError(400, str(e))
    raise HTTPError(400, "action must be create, enable, disable, rename or delete")


@route("POST", "/api/vllm/plan")
def api_vllm_plan(h, q, body):
    repo = body.get("repo", "")
    if not vllm_engine.is_repo_id(repo):
        raise HTTPError(400, "repo id must look like owner/name")
    try:
        return vllm_engine.plan(repo, int(body.get("ctx") or config.get("ctx")),
                                int(body.get("users") or config.get("users") or 1))
    except Exception as e:
        raise HTTPError(502, net.http_error_text(e))


@route("GET", "/api/models")
def api_models(h, q, body):
    return {"models": models.scan()}


@route("POST", "/api/models/import")
def api_import(h, q, body):
    try:
        return models.add_external(body.get("path", ""))
    except ValueError as e:
        raise HTTPError(400, str(e))


@route("GET", "/api/models/info")
def api_model_info(h, q, body):
    """What is inside a GGUF: architecture, parameters, quant mix, experts, context."""
    m = models.find(q.get("id", ""))
    if not m:
        raise HTTPError(404, "model not found")
    if m.get("engine") == "vllm":
        raise HTTPError(400, f"{m['name']} is a safetensors model that vLLM serves: there is no GGUF header to read")
    try:
        info = gguf.read_local(m["path"]).summary()
    except (gguf.GGUFError, OSError) as e:
        raise HTTPError(400, f"can't read {Path(m['path']).name}: {e}")
    return {"model": m, "info": info}


@route("POST", "/api/models/pick")
def api_model_pick(h, q, body):
    """Windows' Open dialog for a .gguf file (the browser window can't see real file paths)."""
    return {"path": finder.pick_file()}


@route("POST", "/api/models/locate")
def api_model_locate(h, q, body):
    """A .gguf was dropped on the window: the browser only gives its name and size, so find it."""
    name = Path(str(body.get("name", ""))).name
    if not name:
        raise HTTPError(400, "no file name")
    size = body.get("size")
    return {"path": finder.locate(name, int(size) if isinstance(size, (int, float)) and size > 0 else None)}


@route("POST", "/api/models/reveal")
def api_model_reveal(h, q, body):
    """Show a listed model's file in File Explorer."""
    m = models.find(body.get("id", ""))
    if not m:
        raise HTTPError(404, "model not found")
    import subprocess
    path = os.path.normpath(m["path"])
    if sys.platform == "win32":
        subprocess.Popen(["explorer.exe", "/select,", path])
    elif sys.platform.startswith("linux"):
        # the file manager's "show this file" over D-Bus (Nautilus, Dolphin, Nemo...), else open its folder
        uri = Path(path).as_uri()
        gdbus = shutil.which("gdbus")
        try:
            if not gdbus or subprocess.run(
                    [gdbus, "call", "--session", "--dest", "org.freedesktop.FileManager1", "--object-path",
                     "/org/freedesktop/FileManager1", "--method", "org.freedesktop.FileManager1.ShowItems",
                     f"['{uri}']", ""], capture_output=True, timeout=5).returncode != 0:
                opener = shutil.which("xdg-open")
                if not opener:
                    raise HTTPError(400, f"no file manager found; the file is at {path}")
                subprocess.Popen([opener, str(Path(path).parent)], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
        except (OSError, subprocess.SubprocessError):
            raise HTTPError(400, f"couldn't open the file manager; the file is at {path}") from None
    return {"ok": True}


@route("POST", "/api/models/rescan")
def api_model_rescan(h, q, body):
    finder.forget()
    if body.get("unhide"):
        finder.unhide_all()
    return {"models": models.scan()}


@route("POST", "/api/models/delete")
def api_delete(h, q, body):
    mid = body.get("id", "")
    m = models.find(mid)
    if ENGINE.model and m and ENGINE.model.get("path") == m["path"]:
        ENGINE.unload()
    try:
        models.delete(mid)
    except ValueError as e:
        raise HTTPError(404, str(e))
    return {"ok": True, "hidden": bool(m and m.get("external"))}


@route("GET", "/api/catalog")
def api_catalog(h, q, body):
    hw = backend.probe_hardware()
    items = catalog.curated()
    for it in items:
        if it.get("params") and it.get("active"):
            it["active_ratio"] = it["active"] / it["params"]
    return {"models": items, "hardware": hardware.summary(hw)}


@route("GET", "/api/discover")
def api_discover(h, q, body):
    return catalog.discover(force=q.get("refresh") == "1")


@route("GET", "/api/abliterated")
def api_abliterated(h, q, body):
    d = catalog.abliterated(force=q.get("refresh") == "1")
    hw = backend.probe_hardware()
    d["hardware"] = hardware.summary(hw)
    return d


@route("GET", "/api/search")
def api_search(h, q, body):
    try:
        return {"results": hub.search(q.get("q", ""), limit=int(q.get("limit", 40)))}
    except Exception as e:
        raise HTTPError(502, net.http_error_text(e))


@route("GET", "/api/repo")
def api_repo(h, q, body):
    repo = q.get("id", "")
    if not re.match(r"^[\w.-]+/[\w.-]+$", repo):
        raise HTTPError(400, "repo id must look like owner/name")
    try:
        tree = hub.repo_tree(repo)
    except Exception as e:
        raise HTTPError(502, net.http_error_text(e))
    g = hub.group_variants(tree)
    hw = backend.probe_hardware()
    ratio = None
    cur = next((c for c in catalog.CURATED if c["repo"] == repo), None)
    if cur and cur.get("params") and cur.get("active"):
        ratio = cur["active"] / cur["params"]
    installed = {m["id"] for m in models.scan() if m["complete"]}
    for v in g["variants"]:
        v["fit"] = planner.quick_fit(v["size"], hw, ratio)
        v["installed"] = any(i.startswith(repo.replace("/", "__") + "/" + v["first"]) for i in installed)
    try:
        info = hub.model_info(repo)
    except Exception:
        info = {}
    abl = {"is": catalog.is_abliterated(repo), "of": None,
           "versions": catalog.ABLITERATED.get(cur["id"], []) if cur else []}
    if abl["is"]:
        orig = catalog.original_for(repo)
        abl["of"] = {"name": orig["name"], "repo": orig["repo"]} if orig else None
        if orig and not ratio and orig.get("params") and orig.get("active"):
            ratio = orig["active"] / orig["params"]
            for v in g["variants"]:
                v["fit"] = planner.quick_fit(v["size"], hw, ratio)
    return {"repo": repo, "info": info, "catalog": cur, "abliterated": abl, **g}


@route("POST", "/api/plan")
def api_plan(h, q, body):
    """Plan a local model, or a remote variant by reading only its GGUF headers."""
    hw = backend.probe_hardware()
    overrides = body.get("options") or {}
    if body.get("model"):
        m = models.find(body["model"])
        if not m:
            raise HTTPError(404, "model not installed")
        if m.get("engine") == "vllm":
            raise HTTPError(400, f"{m['name']} is a safetensors model that vLLM serves: its fit is checked when it loads, and its settings are under Settings > vLLM")
        mi = gguf.read_local(m["path"])
        if not body.get("ignore_saved"):
            overrides = loadopts.merged(m["id"], overrides)
        try:
            loadopts.clean({k: v for k, v in overrides.items() if k in loadopts.KEYS})
        except ValueError as e:
            raise HTTPError(400, str(e))
        p = planner.plan(mi, hw, plan_options(overrides, m["path"]), model_id=m["id"])
    else:
        repo, key = body.get("repo", ""), body.get("variant", "")
        g = hub.group_variants(hub.repo_tree(repo))
        v = next((x for x in g["variants"] if x["key"] == key or x["label"] == key), None)
        if not v:
            raise HTTPError(404, "variant not found")
        mi = gguf.read_remote(repo, [(f["path"], f["size"]) for f in v["files"]])
        p = planner.plan(mi, hw, plan_options(overrides), model_id=f"{repo}:{v['label']}")
    b = backend.active()
    args: list[str] = []
    if b:
        caps, text = backend.capabilities(b["exe"])
        args = planner.build_args(p, "<model.gguf>", caps, 0, text)
    return {"plan": p.to_dict(), "model": mi.summary(), "args": args}


@route("POST", "/api/download")
def api_download(h, q, body):
    try:
        job = DOWNLOADS.add_variant(body["repo"], body["variant"], with_drafter=body.get("drafter", True))
    except ValueError as e:
        raise HTTPError(400, str(e))
    except Exception as e:
        raise HTTPError(502, net.http_error_text(e))
    return job.to_dict()


@route("POST", "/api/get")
def api_get(h, q, body):
    """Get a model in one step: a Hugging Face link, owner/repo[:quant], a name to search for, or a file path."""
    from . import getter
    text = str(body.get("q") or "").strip()
    if not text:
        raise HTTPError(400, "paste a Hugging Face link, a model name, or the path of a .gguf file")
    try:
        r = getter.resolve(text)
    except ValueError as e:
        raise HTTPError(400, str(e))
    if body.get("dry"):
        return r
    try:
        if r["action"] == "load":
            ENGINE.load(r["model"]["id"])
        else:
            job = DOWNLOADS.add_variant(r["repo"], r["key"], then_load=bool(body.get("load", True)))
            r["job"] = job.to_dict()
    except (ValueError, RuntimeError) as e:
        raise HTTPError(400, str(e))
    return r


@route("GET", "/api/doctor")
def api_doctor_check(h, q, body):
    from . import doctor
    return {"checks": doctor.run(fix=False, engine=ENGINE, downloads=DOWNLOADS)}


@route("POST", "/api/doctor")
def api_doctor_fix(h, q, body):
    from . import doctor
    return {"checks": doctor.run(fix=True, engine=ENGINE, downloads=DOWNLOADS)}


def _load_when_done(job) -> None:
    """A download started with "get it" loads its model as soon as it finishes."""
    if not job.then_load:
        return
    from . import getter
    m = getter.installed_variant(job.repo, job.label)
    if not m:
        first = (Path(config.models_dir()) / job.repo.replace("/", "__") / job.files[0]["path"]) if job.files else None
        m = next((x for x in models.scan() if first and x["complete"] and Path(x["path"]) == first), None)
    if m:
        try:
            ENGINE.load(m["id"])
        except Exception as e:
            ENGINE.event("error", f"downloaded {job.repo}, but could not load it: {e}")


@route("GET", "/api/downloads")
def api_downloads(h, q, body):
    return {"downloads": DOWNLOADS.list()}


@route("POST", "/api/downloads/(?P<jid>\\w+)/(?P<action>pause|resume|cancel)")
def api_download_action(h, q, body, jid, action):
    getattr(DOWNLOADS, action)(jid)
    return {"ok": True}


@route("GET", "/api/load-settings")
def api_load_settings(h, q, body):
    """Every load setting for one model: what each means, what is saved, and the defaults behind them."""
    m = models.find(q.get("model", ""))
    if not m:
        raise HTTPError(404, "model not installed")
    if m.get("engine") == "vllm":
        raise HTTPError(400, f"{m['name']} is a safetensors model that vLLM serves: its settings are under Settings > vLLM")
    hw, _ = backend.hardware_now()
    return loadopts.describe(m, gpus=len(hw.gpus))


@route("POST", "/api/load-settings")
def api_load_settings_save(h, q, body):
    """Save a model's load settings (empty = back to Talos's defaults)."""
    m = models.find(body.get("model", ""))
    if not m:
        raise HTTPError(404, "model not installed")
    if m.get("engine") == "vllm":
        raise HTTPError(400, f"{m['name']} is a safetensors model that vLLM serves: its settings are under Settings > vLLM")
    try:
        return {"saved": loadopts.save(m["id"], body.get("settings") or {})}
    except ValueError as e:
        raise HTTPError(400, str(e))


@route("POST", "/api/load")
def api_load(h, q, body):
    engine = body.get("engine") or config.get("engine")
    try:
        if engine != "vllm":   # a bad value is an error, not a setting that quietly disappears
            loadopts.clean({k: v for k, v in (body.get("options") or {}).items() if k in loadopts.KEYS})
        if engine == "vllm":
            ENGINE.load_vllm(body.get("model", ""), body.get("options"))
        else:
            ENGINE.load(body.get("model", ""), body.get("options"), use_saved=not body.get("ignore_saved"))
    except (ValueError, RuntimeError) as e:
        raise HTTPError(400, str(e))
    return {"ok": True}


@route("POST", "/api/unload")
def api_unload(h, q, body):
    ENGINE.unload()
    return {"ok": True}


@route("GET", "/api/logs")
def api_logs(h, q, body):
    n = int(q.get("n", 400))
    return {"lines": list(ENGINE.logs)[-n:]}


@route("GET", "/api/backend")
def api_backend(h, q, body):
    hw = backend.probe_hardware()
    return {"active": backend.active(), "installed": backend.candidates(), "notes": backend.NOTES[-6:],
            "recommended": backend.recommended_variant(hw),
            "variants": {k: v[2] for k, v in backend.VARIANTS.items()},
            "install": backend.install_status(),
            "update": backend.update_available() if q.get("check") == "1" else None}


@route("POST", "/api/backend/install")
def api_backend_install(h, q, body):
    try:
        backend.install(body.get("variant") or backend.recommended_variant(backend.probe_hardware()))
    except (ValueError, RuntimeError) as e:
        raise HTTPError(400, str(e))
    return backend.install_status()


@route("GET", "/api/settings")
def api_settings(h, q, body):
    return config.public_view()


@route("POST", "/api/settings")
def api_settings_set(h, q, body):
    changes = dict(body)
    changes.pop("server_users", None)  # changed through /api/users only
    if "hf_token" in changes and str(changes["hf_token"]).startswith("hf_…"):
        changes.pop("hf_token")  # masked value echoed back unchanged
    if "github_token" in changes:
        gt = str(changes["github_token"] or "").strip()
        if gt.startswith("…"):
            changes.pop("github_token")
        else:
            changes["github_token"] = gt
    if "update_channel" in changes and changes["update_channel"] not in ("", "main", "dev"):
        changes.pop("update_channel")
    if "download_connections" in changes:
        try:
            changes["download_connections"] = max(1, min(16, int(changes["download_connections"])))
        except (TypeError, ValueError):
            changes.pop("download_connections")
    if changes.get("models_dir"):
        Path(changes["models_dir"]).mkdir(parents=True, exist_ok=True)
    config.update(changes)
    return config.public_view()


# =========================================================================== handler

LOOPBACK_IPS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")


class Handler(BaseHTTPRequestHandler):
    server_version = f"Talos/{__version__}"
    protocol_version = "HTTP/1.1"

    _log: dict[str, Any] | None = None     # this request's entry in the API log (other apps' /v1 calls)
    _t_first: float | None = None

    def log_message(self, fmt, *args):  # quiet
        pass

    def send_response(self, code, message=None):
        if self._log is not None:
            self._log["status"] = code
        super().send_response(code, message)

    # ---------------------------------------------------------------- helpers
    def _send(self, code: int, payload: Any, ctype: str = "application/json") -> None:
        if self._log is not None and code >= 400 and isinstance(payload, dict) and payload.get("error"):
            err = payload["error"]   # Talos's own message: says what went wrong, quotes nothing from the request
            self._log["error"] = apilog.clip(err.get("message") if isinstance(err, dict) else err, 160)
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _authorized(self) -> bool:
        key = config.get("api_key")
        if key:
            auth = self.headers.get("Authorization", "")
            if auth == f"Bearer {key}" or self.headers.get("x-api-key") == key:
                return True
        # no key (or none sent): only this PC, and only from our own pages / local tools
        return self.client_address[0] in LOOPBACK_IPS and self._local_request()

    def _local_request(self) -> bool:
        """Block other websites open in the user's browser from driving the local API.

        * Host must be a loopback name: defeats DNS rebinding (evil.com resolving to 127.0.0.1).
        * Origin, when a browser sends one, must be this very server.
        * State-changing calls must be JSON: a cross-site page cannot send that without a CORS
          preflight, and we never grant one."""
        host = (self.headers.get("Host") or "").lower()
        hostname = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
        if hostname not in LOOPBACK_NAMES:
            return False
        origin = (self.headers.get("Origin") or "").lower()
        if origin and origin != "null":
            o = urllib.parse.urlsplit(origin)
            if o.hostname not in ("127.0.0.1", "localhost", "::1") or (o.port or 80) != self.server.server_address[1]:
                return False
        elif origin == "null":
            return False
        if self.command in ("POST", "PUT", "DELETE") and urllib.parse.urlsplit(self.path).path != "/api/bye":
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return False
        return True

    # ---------------------------------------------------------------- verbs
    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Allow", "GET, POST, DELETE, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _dispatch(self, method: str) -> None:
        path = urllib.parse.urlsplit(self.path).path
        v1 = path.startswith("/v1/") or path in ("/health", "/props", "/tokenize", "/detokenize")
        t0 = time.time()
        self._t_first = None
        self._log = apilog.begin(self, f"Talos :{self.server.server_address[1]}") if v1 else None
        try:
            self._dispatch_inner(method)
        finally:
            if self._log is not None:
                apilog.end(self._log, t0, self._t_first)
                self._log = None

    def _dispatch_inner(self, method: str) -> None:
        url = urllib.parse.urlsplit(self.path)
        path = url.path
        try:
            if path.startswith("/v1/") or path in ("/health", "/props", "/tokenize", "/detokenize"):
                if not self._authorized():
                    return self._send(401, {"error": {"message": "invalid API key"}})
                return self._proxy(method, path + (("?" + url.query) if url.query else ""))
            if path.startswith("/api/"):
                if not self._authorized():
                    return self._send(401, {"error": "invalid API key"})
                q = dict(urllib.parse.parse_qsl(url.query))
                raw = self._body() if method in ("POST", "DELETE") else b""
                body = json.loads(raw) if raw else {}
                for m, rx, fn in ROUTES:
                    if m == method:
                        mt = rx.match(path)
                        if mt:
                            return self._send(200, fn(self, q, body, **mt.groupdict()))
                return self._send(404, {"error": "no such endpoint"})
            if method == "GET":
                if self.client_address[0] in LOOPBACK_IPS and not config.get("api_key") and not self._local_request():
                    return self._send(403, {"error": "forbidden host"})
                return self._static(path)
            self._send(405, {"error": "method not allowed"})
        except HTTPError as e:
            self._send(e.code, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            if self._log is not None:
                self._log["status"] = self._log["status"] or 499
                self._log["error"] = self._log["error"] or "the app closed the connection"
        except Exception as e:
            traceback.print_exc()
            try:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
            except Exception:
                pass

    def _static(self, path: str) -> None:
        root = paths.web_dir().resolve()
        rel = "index.html" if path in ("/", "") else urllib.parse.unquote(path).lstrip("/")
        f = (root / rel).resolve()
        if (root in f.parents or f == root) and f.is_dir():
            if not path.endswith("/"):  # relative asset links need the trailing slash
                self.send_response(301)
                self.send_header("Location", path + "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            f = f / "index.html"
        if root not in f.parents and f != root or not f.is_file():
            f = root / "index.html"
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if f.suffix == ".js":
            ctype = "text/javascript"
        self._send(200, f.read_bytes(), ctype + ("; charset=utf-8" if ctype.startswith("text") else ""))

    # ---------------------------------------------------------------- proxy
    def _proxy(self, method: str, path: str, body: bytes | None = None) -> None:
        ENGINE.last_used = time.time()
        if ENGINE.state != "ready" or not ENGINE.upstream:
            if path == "/v1/models" and method == "GET":
                return self._send(200, {"object": "list", "data": []})
            msg = "no model is loaded" if ENGINE.state in ("idle", "error") else f"model is {ENGINE.state}"
            return self._send(503, {"error": {"message": msg, "type": "unavailable"}})
        if body is None and method in ("POST", "PUT"):
            body = self._body()
        if body and self._log is not None and not self._log.get("model"):
            try:
                apilog.note_body(self._log, json.loads(body))
            except ValueError:
                pass
        if body and self._log is not None:
            apilog.note_size(self._log, len(body))
        if body and (path.startswith("/v1/chat/completions") or path.startswith("/v1/completions")):
            try:
                req = json.loads(body)
                if req.get("stream"):
                    req.setdefault("stream_options", {"include_usage": True})
                if ENGINE.kind == "vllm" and ENGINE.served_name:
                    req["model"] = ENGINE.served_name   # vLLM rejects unknown model names
                    for k in ("timings_per_token", "cache_prompt", "n_probs"):
                        req.pop(k, None)
                body = json.dumps(req).encode("utf-8")
            except ValueError:
                pass
        host, port = ENGINE.upstream
        conn = http.client.HTTPConnection(host, port, timeout=3600)
        self._t0 = time.time()
        self._t_first = None
        headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
        if ENGINE.backend_key and (ENGINE.kind == "llamacpp" or ENGINE.launcher != "external"):
            headers["Authorization"] = f"Bearer {ENGINE.backend_key}"  # the key Talos gave the engine it started
        if body is not None:
            headers["Content-Length"] = str(len(body))
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            self.send_response(resp.status)
            ctype = resp.getheader("Content-Type", "application/json")
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            if "text/event-stream" in ctype:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self._relay_sse(resp)
            else:
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                self._record(data)
        finally:
            conn.close()

    def _relay_sse(self, resp: http.client.HTTPResponse) -> None:
        buf = b""
        while True:
            chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
            if not chunk:
                break
            if self._t_first is None and (b'"content"' in chunk or b'"text"' in chunk or b'"reasoning_content"' in chunk):
                self._t_first = time.time()
            if self._log is not None and b'"finish_reason"' in chunk:
                m = re.search(rb'"finish_reason"\s*:\s*"(\w+)"', chunk)
                if m:
                    self._log["finish"] = m.group(1).decode()
            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
            if self._log is not None:  # one streamed chunk per token: the live count in Monitor > Users
                apilog.progress(self._log, chunk.count(b'"delta"') or chunk.count(b'"text"'))
            buf = (buf + chunk)[-16384:]
            if b'"timings"' in chunk or b'"usage"' in chunk or b'"error"' in chunk:
                for line in buf.split(b"\n"):
                    if line.startswith(b"data: {") and (b'"timings"' in line or b'"usage"' in line or b'"error"' in line):
                        self._record(line[6:])
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _record(self, data: bytes) -> None:
        try:
            d = json.loads(data)
        except ValueError:
            return
        if not isinstance(d, dict):
            return
        apilog.note_response(self._log, d, getattr(self, "_t0", None), self._t_first)
        t = d.get("timings") or {}
        if t.get("predicted_per_second"):
            ENGINE.stats["tok_s"] = round(t["predicted_per_second"], 2)
        if t.get("prompt_per_second"):
            ENGINE.stats["prompt_tok_s"] = round(t["prompt_per_second"], 1)
        u = d.get("usage") or {}
        if u.get("total_tokens"):
            ENGINE.stats["ctx_used"] = u["total_tokens"]
            # engines without llama.cpp timings (vLLM): measure decode speed ourselves
            first = getattr(self, "_t_first", None)
            if not t and first and u.get("completion_tokens", 0) > 1:
                dt = time.time() - first
                if dt > 0:
                    ENGINE.stats["tok_s"] = round((u["completion_tokens"] - 1) / dt, 2)
        if t.get("draft_n"):
            ENGINE.stats["draft_accept"] = round(t.get("draft_n_accepted", 0) / max(1, t["draft_n"]), 2)


# =========================================================================== boot

class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return  # client went away mid-request: normal for streaming chats and port probes
        super().handle_error(request, client_address)


def start(host: str | None = None, port: int | None = None) -> Server:
    global DOWNLOADS
    if DOWNLOADS is None:
        DOWNLOADS = DownloadManager()
        DOWNLOADS.on_done.append(_load_when_done)
    host = host or config.get("host")
    port = int(port or config.get("port"))
    hardware.quiet_error_dialogs()
    try:
        from .runtime import reap_orphans
        reap_orphans()  # Linux: engines a crashed Talos left running
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        from . import linuxdesk, runtime as _rt
        if linuxdesk.on_engine_event not in _rt.EVENT_HOOKS:
            _rt.EVENT_HOOKS.append(linuxdesk.on_engine_event)  # notify-send: mako, dunst, swaync...
    # another app reaching the API for the first time (or after a quiet spell): a line in the window's feed
    apilog.on_connect = lambda text, c: ENGINE.event("connect", text)
    srv = Server((host, port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True, name="talos-http").start()
    if config.get("server_autostart"):
        try:
            _apiserver().start(fallback=True)
        except Exception:
            traceback.print_exc()
    # warm caches in the background so the first UI paint is quick
    threading.Thread(target=_warm_caches, daemon=True).start()
    update.start_background()
    if config.get("autoload_last") and config.get("last_model"):
        try:
            ENGINE.load(config.get("last_model"))
        except Exception:
            pass
    return srv


def _auto_backend() -> None:
    """First run (or a GPU that wants a different build): fetch the right llama.cpp in the background.

    NVIDIA gets CUDA, Intel Arc gets SYCL; AMD and mixed systems use the bundled Vulkan build."""
    if not config.get("auto_backend") or os.environ.get("TALOS_DEV") or config.get("backend_path"):
        return
    rec = backend.recommended_variant(hardware.probe())
    cands = backend.candidates()
    if cands and (rec in ("vulkan", "cpu") or any(c["variant"] == rec for c in cands)):
        return
    try:
        backend.install(rec)
    except Exception:
        pass


def _warm_caches() -> None:
    try:
        _auto_backend()
    except Exception:
        pass
    try:
        backend.probe_hardware()
    except Exception:
        pass
    if config.get("check_updates"):
        try:
            catalog.discover()
        except Exception:
            pass


def running(host: str = "127.0.0.1", port: int | None = None) -> bool:
    port = int(port or config.get("port"))
    try:
        c = http.client.HTTPConnection(host, port, timeout=1.5)
        c.request("GET", "/api/settings")
        ok = c.getresponse().status in (200, 401)
        c.close()
        return ok
    except OSError:
        return False
