"""Curated catalogue of large MoE models, plus a live discovery feed from the Hub.

The curated list is the starting point; `discover()` keeps it current by asking
Hugging Face for trending and freshly published GGUF mixture-of-experts models,
so new releases show up without a Talos update.
"""

from __future__ import annotations

import datetime as dt
import re
import threading
import time
from typing import Any

from . import config, hub, net

# params / active are in billions; "active" is per-token (routed + shared), when published.
CURATED: list[dict[str, Any]] = [
    {"id": "deepseek-v4.1-flash-1214", "name": "DeepSeek-V4.1-Flash-1214", "family": "DeepSeek",
     "repo": "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "base": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
     "params": 763, "released": "2026-12-14", "featured": True, "license": "MIT",
     "blurb": "Newest DeepSeek. Agentic coding and long-horizon tool use; parallel tool calls. "
              "Its Engram n-gram table (110-393 GB) is a sparse lookup that Talos leaves on the SSD.",
     "recommend": "UD-IQ1_S", "notes": ["Engram table stays on SSD", "DSpark drafter supported"]},
    {"id": "deepseek-v4.1-flash-1017", "name": "DeepSeek-V4.1-Flash-1017", "family": "DeepSeek",
     "repo": "unsloth/DeepSeek-V4.1-Flash-1017-GGUF", "base": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
     "params": 748, "released": "2026-10-17", "license": "MIT",
     "blurb": "Previous DeepSeek V4.1 Flash release.", "recommend": "UD-IQ1_S"},
    {"id": "glm-5.3", "name": "GLM-5.3", "family": "GLM", "repo": "unsloth/GLM-5.3-GGUF",
     "params": 744, "license": "GLM", "blurb": "Z.ai flagship MoE.", "recommend": "UD-IQ1_S"},
    {"id": "glm-5.3-flash", "name": "GLM-5.3-Flash", "family": "GLM", "repo": "unsloth/GLM-5.3-Flash-GGUF",
     "params": 321, "license": "GLM", "blurb": "Fast GLM MoE; a strong pick for 64-128 GB machines.",
     "recommend": "UD-Q2_K_XL"},
    {"id": "kimi-k3", "name": "Kimi-K3", "family": "Kimi", "repo": "unsloth/Kimi-K3-GGUF",
     "params": 2780, "license": "Modified MIT", "blurb": "Moonshot's 2.8T-parameter MoE; needs a big SSD.", "recommend": "UD-IQ1_S"},
    {"id": "minimax-m3.1-flash", "name": "MiniMax-M3.1-Flash", "family": "MiniMax",
     "repo": "unsloth/MiniMax-M3.1-Flash-GGUF", "params": 428, "license": "MiniMax Community",
     "blurb": "MiniMax's fast MoE.", "recommend": "UD-Q2_K_XL"},
    {"id": "hy4-flash", "name": "Hy4-Flash", "family": "Hunyuan", "repo": "AngelSlim/Hy4-flash-GGUF",
     "params": 220, "license": "Tencent Hy", "blurb": "Tencent Hunyuan 4 Flash MoE.", "recommend": "Q4_K_M"},
    {"id": "ling-3.2-air", "name": "Ling-3.2-air", "family": "Ling", "repo": "bartowski/Ling-3.2-air-GGUF",
     "params": 128, "license": "MIT", "blurb": "inclusionAI's efficient MoE.", "recommend": "Q4_K_M"},
    {"id": "gpt-oss-120b", "name": "gpt-oss-120b", "family": "OpenAI", "repo": "ggml-org/gpt-oss-120b-GGUF",
     "params": 117, "active": 5.1, "license": "Apache-2.0",
     "blurb": "OpenAI open-weight MoE, MXFP4 native. Runs well with experts in RAM.", "recommend": "MXFP4"},
    {"id": "qwen3.8-flash-next", "name": "Qwen3.8-Flash-Next", "family": "Qwen",
     "repo": "unsloth/Qwen3.8-Flash-Next-GGUF", "license": "Qwen", "blurb": "Qwen's sparse hybrid-attention MoE.",
     "recommend": "UD-Q4_K_XL"},
    {"id": "qwen4-35b-a3b", "name": "Qwen4-35B-A3B", "family": "Qwen", "repo": "unsloth/Qwen4-35B-A3B-GGUF",
     "params": 35, "active": 3, "license": "Qwen", "blurb": "Small, fast MoE; runs on almost anything.",
     "recommend": "UD-Q4_K_XL"},
    {"id": "inkling-2-mini", "name": "Inkling-2-Mini", "family": "Inkling", "repo": "unsloth/Inkling-2-Mini-GGUF",
     "params": 26, "license": "see repo", "blurb": "Compact MoE with very fast decode.", "recommend": "UD-Q4_K_XL"},
    {"id": "gemma-4-26b-a4b", "name": "Gemma-4-26B-A4B", "family": "Gemma",
     "repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "params": 26, "active": 4, "license": "Gemma",
     "blurb": "Google's MoE Gemma.", "recommend": "UD-Q4_K_XL"},
    {"id": "granite-3.1-1b-a400m", "name": "Granite-3.1-1B-A400M (starter)", "family": "Granite",
     "repo": "bartowski/granite-3.1-1b-a400m-instruct-GGUF", "params": 1.3, "active": 0.4,
     "license": "Apache-2.0", "blurb": "Tiny 32-expert MoE (under 1 GB). Good first download to check everything works.",
     "recommend": "Q4_K_M"},
]

# Abliterated builds: community fine-tunes with the refusal direction removed. Only builds from
# established uploaders with real download counts are listed here; the live feed in
# `abliterated()` picks up newer ones (e.g. for models released this week).
ABLITERATED: dict[str, list[str]] = {
    "deepseek-v4.1-flash-1017": ["huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF"],
    "glm-5.3": ["huihui-ai/Huihui-GLM-5.3-abliterated-GGUF"],
    "glm-5.3-flash": ["huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF"],
    "minimax-m3.1-flash": ["orcarouter/MiniMax-M3.1-Flash-abliterated-GGUF"],
    "hy4-flash": ["orcarouter/Hy4-flash-abliterated-GGUF"],
    "ling-3.2-air": ["mradermacher/Ling-3.2-air-Uncensored-GGUF"],
    "gpt-oss-120b": ["mradermacher/gpt-oss-120b-abliterated-i1-GGUF"],
    "qwen3.8-flash-next": ["huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF"],
    "qwen4-35b-a3b": ["huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF"],
    "inkling-2-mini": ["huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF"],
    "gemma-4-26b-a4b": ["huihui-ai/Huihui-gemma-4-26B-A4B-it-qat-q4_0-unquantized-abliterated-GGUF"],
}
ABLITERATED_WORDS = ("abliterated", "uncensored", "heretic", "derestricted")
ABLITERATED_RE = re.compile(r"(?i)abliterat|uncensor|heretic|derestrict")

WATCH_AUTHORS = ["unsloth", "ggml-org", "bartowski", "deepseek-ai", "AngelSlim", "lmstudio-community"]

_lock = threading.Lock()
_feed: dict[str, Any] = {"at": 0.0, "items": [], "error": None}


def curated() -> list[dict[str, Any]]:
    items = [dict(x) for x in CURATED]
    url = config.get("catalog_url")
    if url:
        try:
            remote = net.get_json(url, ttl=3600)
            known = {x["repo"] for x in items}
            for x in remote if isinstance(remote, list) else remote.get("models", []):
                if isinstance(x, dict) and x.get("repo") and x["repo"] not in known:
                    items.append(x)
        except Exception:
            pass
    for x in items:
        if ABLITERATED.get(x.get("id", "")):
            x["abliterated"] = ABLITERATED[x["id"]]
    today = dt.date.today()
    for x in items:
        if x.get("released"):
            try:
                age = (today - dt.date.fromisoformat(x["released"])).days
                x["new"] = 0 <= age <= 14
            except ValueError:
                pass
    return items


def _age_days(iso: str | None) -> float:
    if not iso:
        return 1e9
    try:
        t = dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return (dt.datetime.now(dt.timezone.utc) - t).total_seconds() / 86400
    except ValueError:
        return 1e9


def discover(force: bool = False) -> dict[str, Any]:
    """Trending + newest GGUF MoE models on the Hub (cached for 30 minutes)."""
    with _lock:
        if not force and _feed["items"] and time.time() - _feed["at"] < 1800:
            return dict(_feed)
    items: dict[str, dict[str, Any]] = {}
    err = None
    try:
        for it in hub.search("", limit=100, sort="trendingScore"):
            if it["moe"]:
                it["source"] = "trending"
                items[it["id"]] = it
        for author in WATCH_AUTHORS:
            for it in hub.search("", limit=30, sort="createdAt", author=author):
                if it["moe"] and it["id"] not in items:
                    it["source"] = "new"
                    items[it["id"]] = it
    except Exception as e:  # offline is fine; the curated list still works
        err = net.http_error_text(e)
    out = list(items.values())
    for it in out:
        it["age_days"] = round(_age_days(it.get("created")), 1)
        it["new"] = it["age_days"] <= 14
    out.sort(key=lambda x: (not x["new"], -x.get("downloads", 0)))
    # one popular base model (e.g. a fresh Qwen MoE) spawns dozens of re-uploads; keep the
    # top two per base so other new MoE releases stay visible
    per_base: dict[str, int] = {}
    kept = []
    for it in out:
        key = (it.get("base") or it["id"].split("/")[-1]).lower().removesuffix("-gguf")
        per_base[key] = per_base.get(key, 0) + 1
        if per_base[key] <= 2:
            kept.append(it)
    out = kept
    with _lock:
        _feed.update({"at": time.time(), "items": out, "error": err})
        return dict(_feed)


_abl: dict[str, Any] = {"at": 0.0, "items": [], "error": None}


def is_abliterated(repo: str) -> bool:
    return bool(ABLITERATED_RE.search(repo or ""))


def original_for(repo: str) -> dict[str, Any] | None:
    """The curated model an abliterated repo was made from, if we know it."""
    for cid, repos in ABLITERATED.items():
        if repo in repos:
            return next((c for c in CURATED if c["id"] == cid), None)
    if not is_abliterated(repo):
        return None
    low = repo.lower()
    hits = [(len(stem), c) for c in CURATED
            if (stem := c["repo"].split("/")[-1].lower().removesuffix("-gguf")) and stem in low]
    return max(hits, key=lambda h: h[0])[1] if hits else None  # longest name wins: GLM-5.3-Flash over GLM-5.3


def abliterated(force: bool = False) -> dict[str, Any]:
    """Curated abliterated builds of the featured models, plus a live feed of abliterated /
    uncensored GGUF models on the Hub (cached for 30 minutes)."""
    cur = []
    by_id = {c["id"]: c for c in CURATED}
    for cid, repos in ABLITERATED.items():
        c = by_id.get(cid)
        if c:
            for r in repos:
                cur.append({"repo": r, "of": c["name"], "of_repo": c["repo"], "params": c.get("params"),
                            "active": c.get("active"), "family": c.get("family")})
    with _lock:
        if not force and _abl["items"] and time.time() - _abl["at"] < 1800:
            return {"curated": cur, "live": _abl["items"], "error": _abl["error"]}
    items: dict[str, dict[str, Any]] = {}
    err = None
    curated_repos = {x["repo"] for x in cur}
    try:
        for word in ABLITERATED_WORDS:
            for sort, n in (("downloads", 60), ("createdAt", 40)):
                for it in hub.search(word, limit=n, sort=sort):
                    if it["id"] not in items and it["id"] not in curated_repos and is_abliterated(it["id"]):
                        items[it["id"]] = it
    except Exception as e:
        err = net.http_error_text(e)
    out = list(items.values())
    for it in out:
        it["age_days"] = round(_age_days(it.get("created")), 1)
    # a re-upload nobody downloaded after a few days is noise, not a release
    out = [it for it in out if it.get("downloads", 0) > 0 or it["age_days"] <= 3]
    for it in out:
        it["new"] = it["age_days"] <= 14
        orig = original_for(it["id"])
        it["of"] = orig["name"] if orig else None
    # newest builds of featured models first, then MoE by popularity, then everything else
    out.sort(key=lambda x: (not (x["new"] and x["of"]), not x["moe"], -x.get("downloads", 0)))
    seen: dict[str, int] = {}
    kept = []
    for it in out:
        key = (it.get("of") or it.get("base") or it["id"]).lower()
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= 3:
            kept.append(it)
    with _lock:
        _abl.update({"at": time.time(), "items": kept[:80], "error": err})
        return {"curated": cur, "live": _abl["items"], "error": err}
