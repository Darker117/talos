"""Hugging Face Hub client: search, repo listings and quant grouping."""

from __future__ import annotations

import re
import urllib.parse
from typing import Any

from . import net
from .gguf import SPLIT_RE

QUANT_RE = re.compile(r"(?i)(?:^|[-_.])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP\d\w*|TQ\d_\d))(?=[-_.]|$)")
MOE_NAME = re.compile(
    r"(?i)(\d+(\.\d+)?B-A\d+(\.\d+)?B|-A\d+B\b|\bmoe\b|mixtral|deepseek-v[234]|deepseek-r1|glm-?[45]|kimi-k|"
    r"minimax-m|gpt-oss|hy4|hunyuan|ling-|inkling|qwen3\.8-flash|olmoe|granite.*-a\d+m|jamba|arctic|dbrx|grok|"
    r"llama-?4|ernie-4\.5|step-?3|longcat|mimo-v2)")


def is_aux_file(path: str) -> bool:
    b = path.rsplit("/", 1)[-1].lower()
    return (b.startswith("mmproj") or "imatrix" in b or b.startswith(("dspark", "dflash", "draft"))
            or b.endswith(".gguf_file"))


def quant_label(path: str) -> str:
    """Best-effort quant name: from the file name, else from its folder."""
    name = path.rsplit("/", 1)[-1]
    m = SPLIT_RE.match(name)
    stem = m.group("base") if m else re.sub(r"\.gguf$", "", name, flags=re.I)
    hits = QUANT_RE.findall(stem)
    if hits:
        return hits[-1].upper().replace("UD-", "UD-")
    if "/" in path:
        return path.rsplit("/", 2)[-2]
    return stem


def search(query: str, limit: int = 40, sort: str = "downloads", gguf: bool = True,
           author: str | None = None) -> list[dict[str, Any]]:
    q = {"sort": sort, "direction": "-1", "limit": str(limit)}
    if query:
        q["search"] = query
    if author:
        q["author"] = author
    url = f"{net.HF}/api/models?" + urllib.parse.urlencode(q)
    if gguf:
        url += "&filter=gguf"
    items = net.get_json(url, ttl=300)
    out = []
    for it in items:
        rid = it.get("id") or it.get("modelId")
        tags = it.get("tags") or []
        base = next((t.split(":", 2)[-1] for t in tags if t.startswith("base_model:quantized:")), None) \
            or next((t.split(":", 1)[-1] for t in tags if t.startswith("base_model:") and t.count(":") == 1), None)
        out.append({
            "id": rid, "downloads": it.get("downloads", 0), "likes": it.get("likes", 0),
            "created": it.get("createdAt"), "pipeline": it.get("pipeline_tag"), "base": base,
            "moe": bool(MOE_NAME.search(rid or "")) or any(t in ("moe", "mixture-of-experts") for t in tags),
            "gated": it.get("gated", False),
        })
    return out


def repo_tree(repo: str, revision: str = "main") -> list[dict[str, Any]]:
    url = f"{net.HF}/api/models/{repo}/tree/{revision}?recursive=true"
    files = []
    for x in net.get_json_paged(url):
        if x.get("type") != "file":
            continue
        lfs = x.get("lfs") or {}
        files.append({"path": x["path"], "size": int(lfs.get("size") or x.get("size") or 0),
                      "sha256": lfs.get("oid") if lfs.get("oid") and len(lfs.get("oid", "")) == 64 else None})
    return files


def group_variants(files: list[dict[str, Any]]) -> dict[str, Any]:
    """Group GGUF files into downloadable variants (handles split files and subfolders)."""
    groups: dict[str, dict[str, Any]] = {}
    extras = {"drafters": [], "mmproj": [], "engram": []}
    for f in files:
        p = f["path"]
        low = p.lower()
        if low.endswith(".gguf_file") and "engram" in low:
            extras["engram"].append(f)
            continue
        if not low.endswith(".gguf"):
            continue
        base = p.rsplit("/", 1)[-1].lower()
        if base.startswith("mmproj"):
            extras["mmproj"].append(f)
            continue
        if base.startswith(("dspark", "dflash", "draft")):
            extras["drafters"].append(f)
            continue
        if "imatrix" in base:
            continue
        m = SPLIT_RE.match(p.rsplit("/", 1)[-1])
        key = (p.rsplit("/", 1)[0] + "/" if "/" in p else "") + (m.group("base") if m else p.rsplit("/", 1)[-1])
        g = groups.setdefault(key, {"key": key, "label": quant_label(p), "files": [], "size": 0})
        g["files"].append(f)
        g["size"] += f["size"]
    variants = []
    for g in groups.values():
        g["files"].sort(key=lambda f: f["path"])
        g["parts"] = len(g["files"])
        g["first"] = g["files"][0]["path"]
        variants.append(g)
    variants.sort(key=lambda g: g["size"])
    # The DeepSeek Engram table lives inside the last split file; report its size so the
    # UI can explain that most of the bytes are a sparse lookup table.
    return {"variants": variants, **extras}


def model_info(repo: str) -> dict[str, Any]:
    d = net.get_json(f"{net.HF}/api/models/{repo}", ttl=3600)
    st = d.get("safetensors") or {}
    card = d.get("cardData") or {}
    return {
        "id": d.get("id"), "created": d.get("createdAt"), "modified": d.get("lastModified"),
        "gated": d.get("gated"), "downloads": d.get("downloads"), "likes": d.get("likes"),
        "params": st.get("total"), "license": card.get("license"), "tags": d.get("tags", []),
        "pipeline": d.get("pipeline_tag"),
    }


def resolve_url(repo: str, path: str, revision: str = "main") -> str:
    return f"{net.HF}/{repo}/resolve/{revision}/" + urllib.parse.quote(path)
