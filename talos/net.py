"""Small HTTP helpers on top of urllib (no third-party dependencies)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from . import USER_AGENT, config

HF = "https://huggingface.co"


class _NoAuthLeak(urllib.request.HTTPRedirectHandler):
    """Drop the Authorization header when a redirect leaves the original host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_host = urllib.parse.urlsplit(req.full_url).hostname
            new_host = urllib.parse.urlsplit(newurl).hostname
            if old_host != new_host:
                for k in list(new.headers):
                    if k.lower() == "authorization":
                        del new.headers[k]
                new.unredirected_hdrs.pop("Authorization", None)
        return new


_opener = urllib.request.build_opener(_NoAuthLeak())


def hf_headers(url: str) -> dict[str, str]:
    h = {"User-Agent": USER_AGENT}
    tok = config.get("hf_token")
    host = urllib.parse.urlsplit(url).hostname or ""
    if tok and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        h["Authorization"] = f"Bearer {tok}"
    elif host == "api.github.com" and os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("GITHUB_TOKEN"):
        h["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"  # release builds in CI: avoid the shared-IP rate limit
    return h


def open_url(url: str, headers: dict[str, str] | None = None, timeout: float = 30,
             data: bytes | None = None, method: str | None = None):
    h = hf_headers(url)
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h, data=data, method=method)
    return _opener.open(req, timeout=timeout)


_json_cache: dict[str, tuple[float, Any]] = {}


def get_json(url: str, ttl: float = 0, timeout: float = 30) -> Any:
    now = time.time()
    if ttl and url in _json_cache and now - _json_cache[url][0] < ttl:
        return _json_cache[url][1]
    with open_url(url, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    if ttl:
        _json_cache[url] = (now, data)
    return data


def get_json_paged(url: str, timeout: float = 30) -> list:
    """Follow `Link: <...>; rel="next"` pagination (used by the HF tree API)."""
    out: list = []
    nxt: str | None = url
    while nxt:
        with open_url(nxt, timeout=timeout) as r:
            out.extend(json.loads(r.read().decode("utf-8")))
            link = r.headers.get("Link") or ""
        nxt = None
        for part in link.split(","):
            if 'rel="next"' in part and "<" in part:
                nxt = part[part.index("<") + 1: part.index(">")]
    return out


def http_error_text(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        if e.code == 401:
            return "Hugging Face says this repo needs a login (401). Add an HF token in Settings."
        if e.code == 403:
            return "Access denied (403). The repo may be gated: accept its terms on huggingface.co and add your HF token in Settings."
        if e.code == 404:
            return "Not found (404)."
        return f"HTTP {e.code}: {e.reason}"
    if isinstance(e, urllib.error.URLError):
        return f"Network error: {e.reason}"
    return str(e)
