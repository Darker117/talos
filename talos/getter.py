"""One step from "whatever the user pasted" to a running model.

Accepts a Hugging Face link (to the repo, a folder or a single file), `owner/repo`, `owner/repo:Q4_K_M`
(the Ollama-style tag), a plain name to search for, or the path of a .gguf file or folder on this PC.
Picks the best version for this machine, downloads it and loads it when the download finishes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from . import backend, catalog, hub, models, planner

HF_URL = re.compile(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/(?P<repo>[\w.-]+/[\w.-]+?)"
                    r"(?:/(?:blob|resolve|tree)/(?P<rev>[^/]+)(?:/(?P<path>.+?))?)?(?:\?.*)?/?$", re.I)
REPO_REF = re.compile(r"^(?:hf\.co/)?(?P<repo>[A-Za-z0-9][\w.-]*/[\w.-]+?)(?::(?P<quant>[\w.-]+))?$")
# Uploaders whose GGUF conversions Talos trusts most when a repo has no GGUF files itself.
PUBLISHERS = ("unsloth", "ggml-org", "bartowski", "lmstudio-community", "mradermacher", "Qwen", "QuantFactory")
FULL_PRECISION = re.compile(r"(?:^|[-_.])(?:F16|BF16|F32|FP16)(?:$|[-_.])", re.I)


def looks_like_ref(text: str) -> bool:
    """True when a chat message is a model reference rather than a question for the model."""
    t = text.strip().strip('"\'')
    if not t or "\n" in t or " " in t and not Path(t).exists():
        return False
    if HF_URL.match(t):
        return True
    if t.lower().endswith(".gguf") or (len(t) > 3 and Path(t).exists() and (Path(t).is_dir() or t.lower().endswith(".gguf"))):
        return True
    return bool(REPO_REF.match(t)) and "/" in t and not t.startswith(("/", "./", "../"))


def parse(text: str) -> dict[str, Any]:
    t = text.strip().strip('"\'')
    if t and Path(t).expanduser().exists():
        return {"kind": "file", "path": str(Path(t).expanduser())}
    if re.match(r"^(?:[a-zA-Z]:[\\/]|\\\\|~[\\/]|\.{1,2}[\\/])", t) or (t.lower().endswith(".gguf") and not HF_URL.match(t)):
        return {"kind": "missing", "path": t}
    m = HF_URL.match(t)
    if m:
        path = m.group("path") or ""
        quant = hub.quant_label(path) if path.lower().endswith(".gguf") else (path.rstrip("/").rsplit("/", 1)[-1] or None)
        return {"kind": "repo", "repo": m.group("repo"), "quant": quant, "file": path if path.endswith(".gguf") else None}
    m = REPO_REF.match(t)
    if m and "/" in t:
        return {"kind": "repo", "repo": m.group("repo"), "quant": m.group("quant")}
    return {"kind": "search", "query": t}


def _fit_rank(v: dict[str, Any]) -> tuple:
    verdict = v["fit"]["verdict"]
    full = bool(FULL_PRECISION.search(v["label"]) or FULL_PRECISION.search(v["key"]))
    order = {"vram": 0, "ram": 1, "stream": 2, "nodisk": 9}[verdict]
    # inside "fits": the biggest (best quality) that is not full precision; when streaming: the smallest
    return (order, full, -v["size"] if verdict in ("vram", "ram") else v["size"])


def pick_variant(variants: list[dict[str, Any]], quant: str | None = None) -> tuple[dict[str, Any] | None, str]:
    if quant:
        q = quant.lower()
        exact = [v for v in variants if v["label"].lower() == q or v["key"].lower().rstrip("/").endswith(q)]
        loose = exact or [v for v in variants if q in v["label"].lower() or q in v["key"].lower()]
        if loose:
            return loose[0], f"the {loose[0]['label']} version you asked for"
    usable = [v for v in variants if v["fit"]["verdict"] != "nodisk"]
    if not usable:
        return None, "not enough disk space for any version of this model"
    best = sorted(usable, key=_fit_rank)[0]
    why = {"vram": "the best quality that fits in your GPU memory",
           "ram": "the best quality that fits in your GPU + RAM",
           "stream": "the smallest version, because every version is bigger than your GPU + RAM (it streams from your SSD)",
           }[best["fit"]["verdict"]]
    return best, why


def _gguf_twin(repo: str) -> str | None:
    """A GGUF conversion of a repo that only has safetensors weights."""
    name = repo.split("/", 1)[1]
    try:
        hits = hub.search(name, limit=30, gguf=True)
    except Exception:
        return None
    base = re.sub(r"[-_.]", "", name.lower())
    good = [h for h in hits if base in re.sub(r"[-_.]", "", h["id"].split("/", 1)[1].lower())]
    if not good:
        return None
    pub = {p.lower(): i for i, p in enumerate(PUBLISHERS)}

    def exact(h: dict[str, Any]) -> int:  # "Name-GGUF" beats "Name-Instruct-2507-GGUF"
        other = re.sub(r"[-_.]", "", h["id"].split("/", 1)[1].lower())
        return 0 if other in (base + "gguf", base) else 1
    good.sort(key=lambda h: (exact(h), pub.get(h["id"].split("/")[0].lower(), 99), -(h.get("downloads") or 0)))
    return good[0]["id"]


def installed_variant(repo: str, label: str) -> dict[str, Any] | None:
    for m in models.scan():
        if m["repo"] == repo and m["complete"] and m.get("engine") != "vllm" and m["quant"].lower() == label.lower():
            return m
    return None


def resolve(text: str) -> dict[str, Any]:
    """Work out what to do with a reference. Raises ValueError with a plain-language message."""
    p = parse(text)
    if p["kind"] == "missing":
        raise ValueError(f"there is no file or folder at {p['path']}. Check the path (copy it from File Explorer's "
                         "address bar), or paste a Hugging Face link instead.")
    if p["kind"] == "file":
        m = models.add_external(p["path"])
        return {"action": "load", "model": m, "reason": "a model file on this PC", "repo": None}
    note = None
    results: list[dict[str, Any]] = []
    if p["kind"] == "search":
        try:
            results = hub.search(p["query"], limit=10, gguf=True)
        except Exception as e:
            raise ValueError(f"couldn't search Hugging Face: {e}") from None
        if not results:
            raise ValueError(f"nothing on Hugging Face matches {p['query']!r}. Try another name.")
        p = {"kind": "repo", "repo": results[0]["id"], "quant": None}
        note = f"best match on Hugging Face for {text.strip()!r}"
    repo = p["repo"]
    try:
        tree = hub.repo_tree(repo)
    except Exception as e:
        raise ValueError(f"couldn't open {repo} on Hugging Face ({e}). Check the name or link.") from None
    g = hub.group_variants(tree)
    if not g["variants"]:
        twin = _gguf_twin(repo)
        if not twin:
            raise ValueError(f"{repo} has no GGUF files and Talos found no GGUF conversion of it. "
                             f"Search for \"{repo.split('/')[1]} GGUF\" to find one.")
        note = f"{repo} only has full-size weights, so Talos picked {twin}, a GGUF version of it"
        repo = twin
        g = hub.group_variants(hub.repo_tree(repo))
        if not g["variants"]:
            raise ValueError(f"{repo} has no GGUF files")
    hw = backend.probe_hardware()
    cur = next((c for c in catalog.CURATED if c["repo"] == repo), None)
    ratio = (cur["active"] / cur["params"]) if cur and cur.get("params") and cur.get("active") else None
    for v in g["variants"]:
        v["fit"] = planner.quick_fit(v["size"], hw, ratio)
    v, why = pick_variant(g["variants"], p.get("quant"))
    if not v:
        raise ValueError(f"{why}: the smallest version of {repo} needs "
                         f"{min(x['size'] for x in g['variants']) / 1e9:.0f} GB, "
                         f"and {hw.disk_free / 1e9:.0f} GB is free.")
    out = {"repo": repo, "variant": v["label"], "key": v["key"], "size": v["size"], "fit": v["fit"],
           "reason": why, "note": note, "parts": v["parts"],
           "others": [{"label": x["label"], "size": x["size"], "fit": x["fit"]["label"]} for x in g["variants"]],
           "results": [{"id": r["id"], "downloads": r.get("downloads", 0)} for r in results[:8]]}
    have = installed_variant(repo, v["label"])
    out.update({"action": "load", "model": have} if have else {"action": "download"})
    return out
