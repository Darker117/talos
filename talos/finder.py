"""GGUF models that other apps already downloaded: LM Studio, Ollama, the Hugging Face cache, Jan,
GPT4All, and loose files in Downloads.

Talos runs them where they are. It never copies, moves or deletes them: removing one from Talos's
list only hides it.
"""

from __future__ import annotations

import json
import os
import re
import string
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import config, gguf, hub, paths

TTL = 30.0          # seconds a scan stays fresh
MIN_SIZE = 20 << 20  # smaller .gguf files are vocab/test files, not models
_lock = threading.Lock()
_cache: dict[str, Any] = {"t": 0.0, "items": []}
_vcache: dict[str, Any] = {"t": 0.0, "items": []}
_ollama_quant: dict[tuple[str, int, float], str] = {}


# --------------------------------------------------------------------------- where other apps keep models

def _home() -> Path:
    return Path(os.environ.get("TALOS_FINDER_HOME") or Path.home())


def _env_dir(name: str) -> list[Path]:
    v = os.environ.get(name)
    return [Path(v)] if v else []


def lmstudio_dirs() -> list[Path]:
    home = _home()
    out: list[Path] = []
    try:  # LM Studio lets people move its models folder; its settings say where
        s = json.loads((home / ".lmstudio" / "settings.json").read_text(encoding="utf-8"))
        f = s.get("downloadsFolder") if isinstance(s, dict) else None
        if isinstance(f, str) and f.strip():
            out.append(Path(f.strip()))
    except (OSError, ValueError):
        pass
    return out + [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models"]


def hf_cache_dirs() -> list[Path]:
    home = _home()
    out = _env_dir("HF_HUB_CACHE")
    if os.environ.get("HF_HOME"):
        out.append(Path(os.environ["HF_HOME"]) / "hub")
    return out + [home / ".cache" / "huggingface" / "hub"]


def _xdg(name: str, default: str) -> Path:
    return Path(os.environ.get(name) or _home() / default)


def jan_dirs() -> list[Path]:
    home = _home()
    appdata = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming")
    out = [appdata / "Jan" / "data" / "models", appdata / "Jan" / "data" / "llamacpp" / "models",
           home / "jan" / "models"]
    if os.name != "nt":  # Linux: ~/.config/Jan/data (newer) or ~/.local/share/Jan/data
        for base in (_xdg("XDG_CONFIG_HOME", ".config"), _xdg("XDG_DATA_HOME", ".local/share")):
            out += [base / "Jan" / "data" / "models", base / "Jan" / "data" / "llamacpp" / "models"]
    return out


def gpt4all_dirs() -> list[Path]:
    home = _home()
    local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
    out = [local / "nomic.ai" / "GPT4All"]
    if os.name != "nt":
        out.append(_xdg("XDG_DATA_HOME", ".local/share") / "nomic.ai" / "GPT4All")
    return out


def ollama_dir() -> Path:
    if os.environ.get("OLLAMA_MODELS"):
        return Path(os.environ["OLLAMA_MODELS"])
    own = _home() / ".ollama" / "models"
    # Linux's install script runs Ollama as a system service with its models under the ollama user
    system = Path("/usr/share/ollama/.ollama/models")
    if os.name != "nt" and not (own / "manifests").is_dir() and (system / "manifests").is_dir() \
            and not os.environ.get("TALOS_FINDER_HOME"):
        return system
    return own


SOURCES: list[tuple[str, Any, int]] = [  # (app name, folders, how deep to look)
    ("LM Studio", lmstudio_dirs, 5),
    ("Hugging Face cache", hf_cache_dirs, 6),
    ("Jan", jan_dirs, 4),
    ("GPT4All", gpt4all_dirs, 2),
    ("Downloads", lambda: [_home() / "Downloads"], 2),
]


# --------------------------------------------------------------------------- scanning

def _walk(root: Path, depth: int):
    """Yield .gguf files under root, at most `depth` folders deep, skipping hidden folders."""
    stack = [(root, 0)]
    while stack:
        d, lvl = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_dir():
                            if lvl < depth and not e.name.startswith((".", "$")) and e.name != "node_modules":
                                stack.append((Path(e.path), lvl + 1))
                        elif e.name.lower().endswith(".gguf"):
                            yield Path(e.path)
                    except OSError:
                        continue
        except OSError:
            continue


def is_main_file(p: Path) -> bool:
    """The first (or only) file of a model, not a vision projector, drafter, vocab or later split part."""
    name = p.name.lower()
    if hub.is_aux_file(name) or name.startswith("ggml-vocab"):
        return False
    m = gguf.SPLIT_RE.match(p.name)
    if m and int(m.group("idx")) != 1:
        return False
    try:
        return m is not None or p.stat().st_size >= MIN_SIZE
    except OSError:
        return False


def _repo_of(app: str, root: Path, p: Path) -> str:
    try:
        rel = p.relative_to(root).parts
    except ValueError:
        return ""
    if app == "LM Studio" and len(rel) >= 3:       # models/<owner>/<repo>/<file>
        return f"{rel[0]}/{rel[1]}"
    if app == "Hugging Face cache" and rel and rel[0].startswith("models--"):
        bits = rel[0][len("models--"):].split("--", 1)  # models--owner--name/snapshots/<rev>/<file>
        return "/".join(bits)
    return ""


def _ollama() -> list[dict[str, Any]]:
    """Ollama keeps each model as a GGUF 'blob' with no file extension; its manifests name them."""
    root = ollama_dir()
    man = root / "manifests"
    out: list[dict[str, Any]] = []
    if not man.is_dir():
        return out
    for mf in man.rglob("*"):
        try:
            if not mf.is_file():
                continue
            data = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rel = mf.relative_to(man).parts  # registry.ollama.ai/library/qwen3/30b
        if len(rel) < 3:
            continue
        tag = f"{rel[-2]}:{rel[-1]}"
        if rel[-3] != "library":
            tag = f"{rel[-3]}/{tag}"
        weights = mmproj = None
        for layer in data.get("layers", []) if isinstance(data, dict) else []:
            digest = str(layer.get("digest", "")).replace(":", "-")
            blob = root / "blobs" / digest
            mt = layer.get("mediaType", "")
            if mt == "application/vnd.ollama.image.model":
                weights = blob
            elif mt == "application/vnd.ollama.image.projector":
                mmproj = blob
        if weights and gguf.is_gguf(weights):
            out.append({"path": str(weights), "app": "Ollama", "repo": "", "name": tag,
                        "mmproj": str(mmproj) if mmproj and mmproj.exists() else None})
    return out


def ollama_quant(path: Path) -> str:
    """Ollama blobs have no quant in their name: read it from the GGUF header (cached)."""
    try:
        st = path.stat()
    except OSError:
        return "?"
    key = (str(path), st.st_size, st.st_mtime)
    if key not in _ollama_quant:
        try:
            _ollama_quant[key] = gguf.read_local(path).file_type_name or "?"
        except (gguf.GGUFError, OSError):
            _ollama_quant[key] = "?"
    return _ollama_quant[key]


def scan(force: bool = False) -> list[dict[str, Any]]:
    """Every model file other apps keep on this PC: [{path, app, repo, name?, mmproj?}]."""
    with _lock:
        if not force and time.time() - _cache["t"] < TTL:
            return list(_cache["items"])
    own = config.models_dir().resolve()
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for app, dirs, depth in SOURCES:
        for root in dirs():
            if not root.is_dir():
                continue
            for p in _walk(root, depth):
                try:
                    real = p.resolve()
                except OSError:
                    continue
                key = str(real).lower()
                if key in seen or own in real.parents or not is_main_file(p):
                    continue
                seen.add(key)
                items.append({"path": str(p), "app": app, "repo": _repo_of(app, root, p)})
    for it in _ollama():
        key = str(Path(it["path"]).resolve()).lower()
        if key not in seen:
            seen.add(key)
            items.append(it)
    with _lock:
        _cache.update(t=time.time(), items=items)
    return list(items)


def forget() -> None:
    with _lock:
        _cache["t"] = 0.0
        _vcache["t"] = 0.0


# --------------------------------------------------------------------------- vLLM models (safetensors)

_SHARD_RE = re.compile(r"^(?P<base>.+)-\d{5}-of-(?P<n>\d{5})\.safetensors$")
_VQUANT_RE = re.compile(r"(?i)(?:^|[-_.])(nvfp4|fp8|fp4|awq|gptq|int4|int8|w4a16|w8a8|w8a16|4bit|8bit|bnb)(?=$|[-_.])")
_DTYPES = {"bfloat16": "BF16", "float16": "FP16", "float32": "FP32"}


def _snapshot(repo_dir: Path) -> Path | None:
    """The revision a Hugging Face cache folder is on: what refs/main names, else the newest one."""
    snaps = repo_dir / "snapshots"
    try:
        rev = (repo_dir / "refs" / "main").read_text(encoding="utf-8").strip()
        if rev and (snaps / rev).is_dir():
            return snaps / rev
    except OSError:
        pass
    try:
        return max((d for d in snaps.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, default=None)
    except OSError:
        return None


def safetensors_weights(folder: Path) -> tuple[int, int, dict[str, Any]] | None:
    """(bytes, files, config) of a whole transformers model in `folder`; None while any weight file
    is missing (still downloading) or when the folder is not a model."""
    try:
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        have = sorted(e.name for e in os.scandir(folder) if e.name.endswith(".safetensors"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict) or not have:
        return None
    want: set[str] = set()
    try:  # a sharded model lists every file it needs
        idx = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))
        want = {v for v in idx["weight_map"].values() if isinstance(v, str)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    if not want:
        for n in have:
            m = _SHARD_RE.match(n)
            if m:
                want |= {f"{m.group('base')}-{i:05d}-of-{m.group('n')}.safetensors" for i in range(1, int(m.group("n")) + 1)}
    try:
        size = sum((folder / n).stat().st_size for n in (want or have))
    except OSError:
        return None
    return size, len(want or have), cfg


def safetensors_quant(repo: str, cfg: dict[str, Any]) -> str:
    hit = _VQUANT_RE.findall(repo.rsplit("/", 1)[-1])
    if hit:
        return hit[-1].upper()
    return _DTYPES.get(str(cfg.get("torch_dtype") or cfg.get("dtype") or ""), "safetensors")


def vllm_models(force: bool = False) -> list[dict[str, Any]]:
    """Whole safetensors models in the Hugging Face cache, which is where vLLM keeps what it serves:
    [{path, dir, repo, size, parts, quant}]. GGUF runs on llama.cpp; these run on vLLM."""
    with _lock:
        if not force and time.time() - _vcache["t"] < TTL:
            return list(_vcache["items"])
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for root in hf_cache_dirs():
        try:
            dirs = sorted(d for d in root.iterdir() if d.name.startswith("models--") and d.is_dir())
        except OSError:
            continue
        for d in dirs:
            bits = d.name[len("models--"):].split("--", 1)
            if len(bits) != 2 or "/".join(bits).lower() in seen:
                continue
            snap = _snapshot(d)
            w = safetensors_weights(snap) if snap else None
            if not w:
                continue
            repo = "/".join(bits)
            seen.add(repo.lower())
            items.append({"path": str(snap), "dir": str(d), "repo": repo, "size": w[0], "parts": w[1],
                          "quant": safetensors_quant(repo, w[2])})
    with _lock:
        _vcache.update(t=time.time(), items=items)
    return list(items)


# --------------------------------------------------------------------------- hidden list

def _hidden_file() -> Path:
    return paths.app_dir() / "hidden_models.json"


def hidden() -> list[str]:
    try:
        return [p for p in json.loads(_hidden_file().read_text(encoding="utf-8")) if isinstance(p, str)]
    except (OSError, ValueError):
        return []


def hide(path: str) -> None:
    cur = hidden()
    if path not in cur:
        cur.append(path)
        _hidden_file().write_text(json.dumps(cur, indent=1), encoding="utf-8")


def unhide(path: str) -> None:
    cur = [p for p in hidden() if p.lower() != path.lower()]
    _hidden_file().write_text(json.dumps(cur, indent=1), encoding="utf-8")


def unhide_all() -> int:
    n = len(hidden())
    try:
        _hidden_file().unlink()
    except OSError:
        pass
    return n


# --------------------------------------------------------------------------- dropped files

SKIP_DIRS = {"windows", "program files", "program files (x86)", "programdata", "$recycle.bin", "appdata",
             "system volume information", "node_modules", "recovery", "perflogs", "msocache"}


def locate(name: str, size: int | None = None, budget: float = 8.0) -> str | None:
    """Find where a file dropped on the window lives. The browser only tells us its name and size,
    so look in the usual places: known model folders, then the user's folders, then each drive."""
    name_l = name.lower()

    def ok(p: Path) -> bool:
        try:
            return p.name.lower() == name_l and (size is None or p.stat().st_size == size)
        except OSError:
            return False

    from . import models  # late: models imports this module
    for first in [it["path"] for it in scan()] + models.externals():
        for part in gguf.split_siblings(Path(first)):  # a dropped "part 2 of 3" is still that model
            if ok(part):
                return str(part)
    for p in config.models_dir().rglob(name):
        if ok(p):
            return str(p)
    home = _home()
    roots = [r for _, dirs, _ in SOURCES for r in dirs()]  # other apps' folders (some are hidden dot-folders)
    roots += [home / d for d in ("Downloads", "Desktop", "Documents", "OneDrive", "Videos", "Models", "models")]
    roots += [home / x for x in os.listdir(home) if x.lower().startswith("onedrive")] if home.is_dir() else []
    roots += [Path(f"{d}:\\") for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")] if os.name == "nt" else [Path("/")]
    deadline = time.time() + budget
    done: set[str] = set()
    for root in roots:
        key = str(root).lower()
        if key in done or not root.is_dir():
            continue
        done.add(key)
        stack = [(root, 0)]
        while stack:
            if time.time() > deadline:
                return None
            d, lvl = stack.pop()
            try:
                with os.scandir(d) as it:
                    for e in it:
                        try:
                            if e.is_dir(follow_symlinks=False):
                                if lvl < 6 and e.name.lower() not in SKIP_DIRS and not e.name.startswith("."):
                                    stack.append((Path(e.path), lvl + 1))
                            elif e.name.lower() == name_l and ok(Path(e.path)):
                                return e.path
                        except OSError:
                            continue
            except OSError:
                continue
    return None


def _pick_file_linux() -> str | None:
    """The desktop's own Open dialog on Linux: zenity (GNOME, Xfce...) or kdialog (KDE)."""
    import shutil
    import subprocess
    start = str(_home() / "Downloads") if (_home() / "Downloads").is_dir() else str(_home())
    if os.environ.get("XDG_CURRENT_DESKTOP", "").upper().find("KDE") >= 0 and shutil.which("kdialog"):
        cmds = [["kdialog", "--title", "Open a GGUF model", "--getopenfilename", start, "GGUF models (*.gguf)"]]
    else:
        cmds = []
    if shutil.which("zenity"):
        cmds.append(["zenity", "--file-selection", "--title=Open a GGUF model", f"--filename={start}/",
                     "--file-filter=GGUF models | *.gguf", "--file-filter=All files | *"])
    if shutil.which("kdialog") and not cmds:
        cmds.append(["kdialog", "--title", "Open a GGUF model", "--getopenfilename", start, "GGUF models (*.gguf)"])
    for cmd in cmds:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=900)
        except (OSError, subprocess.SubprocessError):
            continue
        return r.stdout.strip() or None
    return None


def pick_file() -> str | None:
    """The system's own Open dialog, on top of the Talos window. Returns the chosen path or None."""
    if sys.platform.startswith("linux"):
        return _pick_file_linux()
    if os.name != "nt":
        return None
    import subprocess
    ps = ("Add-Type -AssemblyName System.Windows.Forms;"
          "$o = New-Object System.Windows.Forms.Form -Property @{TopMost=$true; ShowInTaskbar=$false};"
          "$d = New-Object System.Windows.Forms.OpenFileDialog;"
          "$d.Title = 'Open a GGUF model';"
          "$d.Filter = 'GGUF models (*.gguf)|*.gguf|All files (*.*)|*.*';"
          "$d.InitialDirectory = [Environment]::GetFolderPath('UserProfile') + '\\Downloads';"
          "if ($d.ShowDialog($o) -eq 'OK') { [Console]::Out.Write($d.FileName) }")
    try:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-Command", ps],
                           capture_output=True, text=True, encoding="utf-8", timeout=900, creationflags=0x08000000)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None
