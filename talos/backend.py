"""llama.cpp kernel backend: find, install, update and probe `llama-server`.

Talos does the planning; llama.cpp (MIT, ggml-org) supplies the compute
kernels for CUDA, ROCm, Vulkan, SYCL and CPU. Builds are taken from the
official ggml-org GitHub releases and checked against the SHA-256 digest
GitHub publishes for each asset.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

from . import config, hardware, net, paths

RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30"
EXE = "llama-server.exe" if sys.platform == "win32" else "llama-server"
NO_WINDOW = hardware.NO_WINDOW

VARIANTS = {
    # variant: (asset pattern, extra runtime asset pattern or None, description)
    "vulkan": (r"bin-win-vulkan-x64\.zip$", None, "Vulkan: any NVIDIA, AMD or Intel GPU"),
    "cuda-13.5": (r"bin-win-cuda-13\.\d-x64\.zip$", r"^cudart-llama-bin-win-cuda-13\.\d-x64\.zip$",
                  "CUDA 13: NVIDIA RTX 20-series and newer, recent driver"),
    "cuda-12.4": (r"bin-win-cuda-12\.\d-x64\.zip$", r"^cudart-llama-bin-win-cuda-12\.\d-x64\.zip$",
                  "CUDA 12: NVIDIA, older drivers"),
    "rocm": (r"bin-win-(rocm|hip)[^/]*-x64\.zip$", None, "ROCm/HIP: AMD Radeon RX 7000/9000"),
    "sycl": (r"bin-win-sycl-x64\.zip$", None, "SYCL/oneAPI: Intel Arc"),
    "cpu": (r"bin-win-cpu-x64\.zip$", None, "CPU only"),
}

_lock = threading.Lock()
_install_state: dict[str, Any] = {"active": False, "variant": None, "done": 0, "total": 0, "error": None, "phase": ""}


def _version_of(exe: Path) -> str:
    m = re.search(r"b(\d{4,6})", str(exe.parent.name))
    return f"b{m.group(1)}" if m else exe.parent.name


def candidates() -> list[dict[str, Any]]:
    """Every llama-server we can use, newest first: downloaded, bundled, dev vendor dir."""
    found: list[dict[str, Any]] = []
    custom = config.get("backend_path")
    if custom and Path(custom).exists():
        p = Path(custom)
        found.append({"exe": str(p), "variant": "custom", "version": _version_of(p), "source": "custom"})
    for d in sorted(paths.backends_dir().glob("*"), reverse=True):
        exe = d / EXE
        if exe.exists():
            variant = d.name.split("-", 1)[1] if "-" in d.name else d.name
            found.append({"exe": str(exe), "variant": variant, "version": d.name.split("-", 1)[0], "source": "downloaded"})
    for root in (paths.install_dir() / "backend", paths.install_dir() / "vendor"):
        if root.exists():
            for d in sorted(root.glob("*")):
                exe = d / EXE
                if exe.exists():
                    variant = d.name.replace("llama-", "")
                    found.append({"exe": str(exe), "variant": variant, "version": _read_tag(d), "source": "bundled"})
    which = shutil.which("llama-server")
    if which:
        found.append({"exe": which, "variant": "system", "version": "", "source": "path"})
    return found


def _read_tag(d: Path) -> str:
    try:
        return (d / "VERSION").read_text().strip()
    except OSError:
        return ""


# Repairs Talos made on its own (shown in the GPU panel and the load steps), newest last.
NOTES: list[dict[str, Any]] = []


def note(text: str) -> None:
    if not NOTES or NOTES[-1]["text"] != text:
        NOTES.append({"t": time.time(), "text": text})
        del NOTES[:-20]


def devices(exe: str) -> list[dict[str, Any]]:
    """The devices this llama-server build can use, cached per binary (memory and disk)."""
    try:
        mtime = os.path.getmtime(exe)
    except OSError:
        return []
    hit = _dev_cache.get(exe)
    if hit and hit[0] == mtime:
        return hit[1]
    disk = paths.cache_dir() / "backend-devices.json"
    try:
        saved = json.loads(disk.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    rec = saved.get(exe)
    if rec and rec.get("mtime") == mtime:
        devs = rec["devices"]
    else:
        try:
            devs = list_devices(exe)
        except Exception:
            devs = []
        saved[exe] = {"mtime": mtime, "devices": devs}
        try:
            disk.write_text(json.dumps(saved), encoding="utf-8")
        except OSError:
            pass
    _dev_cache[exe] = (mtime, devs)
    return devs


def sees_gpu(exe: str) -> bool:
    return any(not d["name"].upper().startswith("CPU") for d in devices(exe))


_last_active: dict[str, Any] = {"set": False, "value": None}


def last_active() -> dict[str, Any] | None:
    """The build active() picked last time, without probing anything (for the status bar, asked every second).
    Before the first pick it names the first build on disk, so a fresh install doesn't say "no backend"."""
    if _last_active["set"]:
        return _last_active["value"]
    c = candidates()
    return c[0] if c else None


def active(exclude: set[str] | None = None) -> dict[str, Any] | None:
    """The llama-server to run (see _active), remembered for last_active()."""
    b = _active(exclude)
    if not exclude:
        _last_active.update(set=True, value=b)
    return b


def _active(exclude: set[str] | None = None) -> dict[str, Any] | None:
    """The llama-server to run: the chosen or recommended build, skipping builds that cannot see the GPU.

    A build that lists no GPU on a machine that has one would silently run the model on the CPU
    (for example a ROCm build on an APU it was not compiled for), so Talos moves on to the next build
    and leaves a note saying so."""
    cands = [c for c in candidates() if not exclude or c["exe"] not in exclude]
    if not cands:
        return None
    if config.get("backend_path") and not exclude:
        return cands[0]
    hw = hardware.probe()
    want = config.get("backend_variant") or "auto"
    rec = recommended_variant(hw)
    order = [c for c in cands if c["variant"] == want] if want != "auto" else []
    order += [c for c in cands if c["variant"] == rec]
    order += [c for c in cands if c["source"] == "downloaded"] + cands
    seen: set[str] = set()
    for c in order:
        if c["exe"] in seen:
            continue
        seen.add(c["exe"])
        if not hw.gpus or sees_gpu(c["exe"]):
            if want != "auto" and c["variant"] != want and order[0]["variant"] == want:
                note(f"the {want} build can't see your GPU, so Talos uses llama.cpp {c['variant']} "
                     f"{c['version']} instead")
            return c
    return order[0]


def recommended_variant(hw: hardware.Hardware) -> str:
    """Pick the llama.cpp build for the strongest GPU: NVIDIA -> CUDA, AMD -> Vulkan, Intel Arc -> SYCL."""
    if not hw.gpus:
        return "cpu"
    best = max(hw.gpus, key=lambda g: (not g.integrated, g.vram_total))
    rec = hardware.vendor_report(hardware.Hardware(gpus=[best]))[0].get("llamacpp", "vulkan")
    if len({g.vendor for g in hw.gpus if not g.integrated}) > 1:
        return "vulkan"  # mixed vendors: Vulkan drives them all
    return rec


# --------------------------------------------------------------------------- probing

_caps_cache: dict[str, tuple[float, set[str], str]] = {}
_dev_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def _run(exe: str, args: list[str], timeout: float = 60) -> str:
    r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout,
                       cwd=str(Path(exe).parent), creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
    return (r.stdout or "") + "\n" + (r.stderr or "")


def capabilities(exe: str) -> tuple[set[str], str]:
    """Flags this llama-server accepts (parsed from --help), cached per binary."""
    mtime = os.path.getmtime(exe)
    hit = _caps_cache.get(exe)
    if hit and hit[0] == mtime:
        return hit[1], hit[2]
    text = _run(exe, ["--help"])
    flags = set(re.findall(r"(?<![\w-])(--?[a-zA-Z][\w-]*)", text))
    _caps_cache[exe] = (mtime, flags, text)
    return flags, text


def list_devices(exe: str) -> list[dict[str, Any]]:
    text = _run(exe, ["--list-devices"], timeout=60)
    devs = []
    for m in re.finditer(r"^\s*([A-Za-z]+\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)", text, re.M):
        devs.append({"name": m.group(1), "desc": m.group(2).strip(), "total_mib": int(m.group(3)),
                     "free_mib": int(m.group(4))})
    return devs


def parse_version(text: str) -> str:
    """"version: 13304 (2dbf557c4)" (older builds) or "version: 1.1.1-dev (build 13304, commit 2dbf557c4)" -> b13304"""
    m = re.search(r"version:\s*(\d+)\s*\(", text) or re.search(r"\(build\s*(\d+)", text)
    return f"b{m.group(1)}" if m else ""


def version(exe: str) -> str:
    return parse_version(_run(exe, ["--version"], timeout=30))


def probe_hardware(force: bool = False) -> hardware.Hardware:
    """Hardware probe enriched with the backend's own device list (cached on disk).

    A build that lists no GPU, or hangs listing them, is remembered as such for 10 minutes: asking again
    on every request is what used to keep the window waiting."""
    cache = paths.cache_dir() / "devices.json"
    b = active()
    devs = None
    if b and not force:
        try:
            c = json.loads(cache.read_text(encoding="utf-8"))
            ttl = 3600 if c["devices"] else 600
            if c.get("exe") == b["exe"] and time.time() - c.get("at", 0) < ttl:
                devs = c["devices"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if b and devs is None:
        _listing.set()
        try:
            devs = list_devices(b["exe"])
        except Exception:
            devs = []
        finally:
            _listing.clear()
        try:
            cache.write_text(json.dumps({"exe": b["exe"], "at": time.time(), "devices": devs}), encoding="utf-8")
        except OSError:
            pass
    return hardware.probe(force=force, backend_devices=devs)


_listing = threading.Event()            # set while llama.cpp lists its devices
_bg: dict[str, Any] = {"thread": None, "done": 0.0}


def hardware_now() -> tuple[hardware.Hardware, bool]:
    """(hardware, still looking for GPUs) without ever waiting: the window asks every second, and the first
    look at a new PC (PowerShell, nvidia-smi, llama.cpp's device list) can take a while. A background
    thread keeps the picture fresh."""
    t = _bg["thread"]
    if not (t and t.is_alive()) and time.time() - _bg["done"] > 2:
        def run() -> None:
            try:
                probe_hardware()
            except Exception:
                pass
            finally:
                _bg["done"] = time.time()
        _bg["thread"] = threading.Thread(target=run, daemon=True, name="talos-hw")
        _bg["thread"].start()
    hw = hardware.last()
    if hw is None:
        return hardware.placeholder(), True
    return hw, hardware.probing() or _listing.is_set()


# --------------------------------------------------------------------------- install / update

def latest_release(force: bool = False) -> dict[str, Any]:
    """The newest llama.cpp build that ships Windows binaries.

    ggml-org now publishes stable vX.Y.Z releases (marked "latest" on GitHub, with no binaries) next to
    the bNNNNN builds that carry them (flagged as pre-releases), so "latest" is the wrong question."""
    rels = net.get_json(RELEASES, ttl=0 if force else 3600)
    rel = None
    for r in rels if isinstance(rels, list) else []:
        if r.get("draft") or not any("-bin-win-" in a.get("name", "") for a in r.get("assets", [])):
            continue
        if rel is None or (r.get("published_at") or "") > (rel.get("published_at") or ""):
            rel = r
    if rel is None:
        raise RuntimeError("no llama.cpp release with Windows builds found on GitHub")
    return {"tag": rel.get("tag_name"), "published": rel.get("published_at"),
            "assets": [{"name": a["name"], "size": a["size"], "url": a["browser_download_url"],
                        "digest": a.get("digest")} for a in rel.get("assets", [])]}


def update_available() -> dict[str, Any]:
    b = active()
    try:
        rel = latest_release()
    except Exception as e:
        return {"error": net.http_error_text(e)}
    cur = (b or {}).get("version", "")
    cur_n = int(re.sub(r"\D", "", cur) or 0)
    new_n = int(re.sub(r"\D", "", rel["tag"] or "") or 0)
    return {"current": cur, "latest": rel["tag"], "update": new_n > cur_n, "published": rel["published"]}


def install_status() -> dict[str, Any]:
    return dict(_install_state)


def install_and_wait(variant: str, on_progress=None, timeout: float = 1800) -> dict[str, Any]:
    """Install a build and block until it is done (used by self-repair). Returns the final status."""
    install(variant)
    t0 = time.time()
    while _install_state["active"] and time.time() - t0 < timeout:
        if on_progress:
            on_progress(dict(_install_state))
        time.sleep(0.5)
    return dict(_install_state)


def install(variant: str) -> None:
    """Download and unpack a llama.cpp build in the background."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    with _lock:
        if _install_state["active"]:
            raise RuntimeError("an install is already running")
        _install_state.update({"active": True, "variant": variant, "done": 0, "total": 0, "error": None,
                               "phase": "checking latest release"})
    threading.Thread(target=_install, args=(variant,), daemon=True).start()


def _install(variant: str) -> None:
    try:
        rel = latest_release(force=True)
        pat, extra, _ = VARIANTS[variant]
        assets = [a for a in rel["assets"] if re.search(pat, a["name"]) and not a["name"].startswith("cudart")]
        if not assets:
            raise RuntimeError(f"release {rel['tag']} has no {variant} build for this platform")
        picks = [assets[0]]
        if extra:
            picks += [a for a in rel["assets"] if re.search(extra, a["name"])][:1]
        _install_state["total"] = sum(a["size"] for a in picks)
        target = paths.backends_dir() / f"{rel['tag']}-{variant}"
        tmp_dir = paths.backends_dir() / f".tmp-{rel['tag']}-{variant}"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True)
        done_before = 0
        for a in picks:
            _install_state["phase"] = f"downloading {a['name']}"
            zpath = tmp_dir / a["name"]
            h = hashlib.sha256()
            with net.open_url(a["url"], timeout=60) as r, open(zpath, "wb") as out:
                while True:
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
                    h.update(buf)
                    _install_state["done"] = done_before + out.tell()
            done_before += a["size"]
            digest = (a.get("digest") or "").removeprefix("sha256:")
            if digest and h.hexdigest() != digest:
                raise RuntimeError(f"checksum mismatch for {a['name']}")
            _install_state["phase"] = f"unpacking {a['name']}"
            with zipfile.ZipFile(zpath) as z:
                for m in z.infolist():
                    name = Path(m.filename)
                    if name.is_absolute() or ".." in name.parts:
                        raise RuntimeError("unsafe path in archive")
                z.extractall(tmp_dir / "x")
            zpath.unlink()
        x = tmp_dir / "x"
        exe = next(x.rglob(EXE), None)
        if not exe:
            raise RuntimeError("llama-server not found in the archive")
        if exe.parent != x:  # flatten one nested folder
            for item in exe.parent.iterdir():
                shutil.move(str(item), str(x / item.name))
        shutil.rmtree(target, ignore_errors=True)
        x.rename(target)
        (target / "VERSION").write_text(rel["tag"])
        shutil.rmtree(tmp_dir, ignore_errors=True)
        config.update({"backend_variant": variant})
        try:
            (paths.cache_dir() / "devices.json").unlink()
        except OSError:
            pass
        _install_state.update({"phase": f"installed {rel['tag']} ({variant})"})
    except Exception as e:
        _install_state["error"] = net.http_error_text(e)
        _install_state["phase"] = "failed"
    finally:
        _install_state["active"] = False
