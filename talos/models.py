"""Installed models: Talos's own models folder, files the user added, GGUFs other apps keep
(LM Studio, Ollama, Hugging Face cache, Jan, GPT4All, Downloads), which Talos uses where they are,
and the safetensors models vLLM keeps in the Hugging Face cache (engine "vllm")."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from . import config, finder, gguf, hub, paths


def _external_file() -> Path:
    return paths.app_dir() / "external_models.json"


def externals() -> list[str]:
    try:
        return [p for p in json.loads(_external_file().read_text(encoding="utf-8")) if isinstance(p, str)]
    except (OSError, ValueError):
        return []


def add_external(path: str) -> dict[str, Any]:
    p = Path(str(path).strip().strip('"')).expanduser().resolve()
    if p.is_dir():
        found = sorted(x for x in p.rglob("*.gguf") if finder.is_main_file(x))
        if not found:
            raise ValueError("there are no .gguf model files in that folder")
        p = found[0]
    if not p.exists():
        raise ValueError(f"there is no file at {p}")
    if p.suffix.lower() != ".gguf" and not gguf.is_gguf(p):
        raise ValueError(f"{p.name} is not a GGUF model file. Talos runs .gguf files: search Hugging Face "
                         "for a GGUF version of the model")
    m = gguf.SPLIT_RE.match(p.name)
    if m and int(m.group("idx")) != 1:  # picked part 3 of 5: use part 1
        p = gguf.split_siblings(p)[0]
    try:
        gguf.read_local(p)  # validates every split part is present and readable
    except gguf.GGUFError as e:
        raise ValueError(f"{p.name} can't be used: {e}") from None
    if str(p).lower() in {h.lower() for h in finder.hidden()}:
        finder.unhide(str(p))
    for have in scan():  # already listed (own folder, added before, or found in another app)
        try:
            if Path(have["path"]).resolve() == p:
                return have
        except OSError:
            continue
    cur = externals()
    if str(p) not in cur:
        cur.append(str(p))
        _external_file().write_text(json.dumps(cur, indent=1), encoding="utf-8")
    return describe(p, external=True)


def describe(first: Path, external: bool = False, source: str | None = None, name: str | None = None,
             repo: str = "", mmproj: str | None = None) -> dict[str, Any]:
    parts = gguf.split_siblings(first)
    present = [p for p in parts if p.exists()]
    pending = [p for p in parts if not p.exists()]
    size = sum(p.stat().st_size for p in present)
    root = config.models_dir()
    try:
        rel = first.relative_to(root)
        repo_folder = rel.parts[0]
        repo = repo_folder.replace("__", "/", 1)
        rid = rel.as_posix()
        rdir = root / repo_folder
    except ValueError:
        rid, rdir = str(first), first.parent
    if external:
        # A file outside Talos's folder: only trust extras sitting right next to it, and only when
        # that folder holds this one model (a Downloads folder may hold drafters for other models).
        near = _listdir(rdir)
        alone = sum(1 for x in near if x.suffix.lower() == ".gguf" and finder.is_main_file(x)) <= 1
        low = lambda x: x.name.lower()  # noqa: E731
        drafters = sorted(x for x in near if alone and low(x).endswith(".gguf") and low(x).startswith(("dspark", "dflash", "draft")))
        mm = sorted(x for x in near if alone and low(x).endswith(".gguf") and low(x).startswith("mmproj"))
        ple = sorted(x for x in near if alone and low(x).endswith(".gguf_file") and "engram" in low(x))
    else:
        drafters = sorted(x for x in rdir.rglob("*.gguf") if x.name.lower().startswith(("dspark", "dflash", "draft")))
        mm = sorted(x for x in rdir.rglob("mmproj*.gguf"))
        ple = sorted(x for x in rdir.rglob("*engram*.gguf_file"))
    quant = finder.ollama_quant(first) if source == "Ollama" else hub.quant_label(rid if not external else first.name)
    return {
        "id": rid, "path": str(first), "repo": repo,
        "name": name or first.name.split("-00001-of-")[0].removesuffix(".gguf"),
        "quant": quant, "size": size,
        "parts": len(parts), "complete": not pending, "missing": [p.name for p in pending],
        "drafter": str(drafters[0]) if drafters else None,
        "mmproj": mmproj or (str(mm[0]) if mm else None),
        "ple": str(ple[0]) if ple else None,
        "external": external, "source": source or ("added" if external else "talos"),
    }


def _listdir(d: Path) -> list[Path]:
    try:
        return [x for x in d.iterdir() if x.is_file()]
    except OSError:
        return []


def scan() -> list[dict[str, Any]]:
    root = config.models_dir()
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in sorted(root.rglob("*.gguf")):
        if hub.is_aux_file(p.name):
            continue
        m = gguf.SPLIT_RE.match(p.name)
        if m and int(m.group("idx")) != 1:
            continue
        key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            out.append(describe(p))
        except OSError:
            continue
    # split models still downloading: show them as incomplete
    for p in sorted(root.rglob("*-00001-of-*.gguf.part")):
        first = p.with_name(p.name[:-5])
        if str(first).lower() not in seen:
            d = describe(first)
            d["complete"] = False
            d["downloading"] = True
            out.append(d)
            seen.add(str(first).lower())
    hide = {h.lower() for h in finder.hidden()}
    for e in externals():
        if Path(e).exists() and e.lower() not in seen and e.lower() not in hide:
            seen.add(e.lower())
            out.append(describe(Path(e), external=True))
    if config.get("find_other_apps"):
        for f in finder.scan():
            k = f["path"].lower()
            if k in seen or k in hide:
                continue
            seen.add(k)
            try:
                out.append(describe(Path(f["path"]), external=True, source=f["app"], name=f.get("name"),
                                    repo=f.get("repo", ""), mmproj=f.get("mmproj")))
            except OSError:
                continue
    # what vLLM serves: whole safetensors models in the Hugging Face cache, listed by repo id
    for v in finder.vllm_models():
        k = v["path"].lower()
        if k in seen or v["dir"].lower() in hide:
            continue
        seen.add(k)
        out.append({
            "id": v["repo"], "path": v["path"], "repo": v["repo"], "name": v["repo"].rsplit("/", 1)[-1],
            "quant": v["quant"], "size": v["size"], "parts": v["parts"], "complete": True, "missing": [],
            "drafter": None, "mmproj": None, "ple": None,
            "external": True, "source": "Hugging Face cache", "engine": "vllm",
        })
    return out


def find(model_id: str) -> dict[str, Any] | None:
    ms = scan()
    for m in ms:
        if m["id"] == model_id or m["path"] == model_id or m["name"] == model_id:
            return m
    low = model_id.lower()
    for m in ms:
        if low in m["id"].lower() or low == m["name"].lower():
            return m
    return None


def delete(model_id: str) -> None:
    m = find(model_id)
    if not m:
        raise ValueError("model not found")
    if m.get("engine") == "vllm":
        # the cache folder, not the snapshot inside it: a newer revision of the repo stays hidden too
        finder.hide(str(Path(m["path"]).parents[1]))
        return
    if m["external"]:
        # Files outside Talos's folder belong to the user or another app: never delete them, only
        # stop listing them.
        cur = [p for p in externals() if p != m["path"]]
        _external_file().write_text(json.dumps(cur, indent=1), encoding="utf-8")
        if m.get("source") not in (None, "added"):
            finder.hide(m["path"])
        return
    first = Path(m["path"])
    for p in gguf.split_siblings(first):
        for q in (p, Path(str(p) + ".part"), Path(str(p) + ".part.json")):
            try:
                q.unlink()
            except OSError:
                pass
    # remove the repo folder when nothing but drafters/aux files remain
    root = config.models_dir()
    try:
        repo_dir = root / first.relative_to(root).parts[0]
        if not any(not hub.is_aux_file(x.name) for x in repo_dir.rglob("*.gguf")):
            shutil.rmtree(repo_dir, ignore_errors=True)
    except ValueError:
        pass
