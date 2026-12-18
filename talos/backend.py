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
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

from . import config, hardware, net, paths

RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30"
EXE = "llama-server.exe" if sys.platform == "win32" else "llama-server"
NO_WINDOW = hardware.NO_WINDOW


def platform_key() -> str:
    """Which set of llama.cpp builds fits this computer: win, linux-x64, linux-arm64 (or other)."""
    if sys.platform == "win32":
        return "win"
    if sys.platform.startswith("linux"):
        return "linux-arm64" if platform.machine().lower() in ("aarch64", "arm64") else "linux-x64"
    return "other"


# variant: (asset pattern, extra runtime asset pattern or None, description)
ALL_VARIANTS: dict[str, dict[str, tuple[str, str | None, str]]] = {
    "win": {
        "vulkan": (r"bin-win-vulkan-x64\.zip$", None, "Vulkan: any NVIDIA, AMD or Intel GPU"),
        "cuda-13.5": (r"bin-win-cuda-13\.\d-x64\.zip$", r"^cudart-llama-bin-win-cuda-13\.\d-x64\.zip$",
                      "CUDA 13: NVIDIA RTX 20-series and newer, recent driver"),
        "cuda-12.4": (r"bin-win-cuda-12\.\d-x64\.zip$", r"^cudart-llama-bin-win-cuda-12\.\d-x64\.zip$",
                      "CUDA 12: NVIDIA, older drivers"),
        "rocm": (r"bin-win-(rocm|hip)[^/]*-x64\.zip$", None, "ROCm/HIP: AMD Radeon RX 7000/9000"),
        "sycl": (r"bin-win-sycl-x64\.zip$", None, "SYCL/oneAPI: Intel Arc"),
        "cpu": (r"bin-win-cpu-x64\.zip$", None, "CPU only"),
    },
    # Linux builds are tar.gz files for Ubuntu; they keep their libraries next to llama-server ($ORIGIN),
    # so they run on any distribution with a recent enough glibc.
    "linux-x64": {
        "vulkan": (r"bin-ubuntu-vulkan-x64\.tar\.gz$", None,
                   "Vulkan: any NVIDIA, AMD or Intel GPU (needs the distro's Vulkan driver)"),
        "cuda-13.5": (r"bin-ubuntu-cuda-13\.\d-x64\.tar\.gz$", r"^cudart-llama-.*bin-ubuntu-cuda-13\.\d-x64\.tar\.gz$",
                      "CUDA 13: NVIDIA RTX 20-series and newer, driver 580 or newer"),
        "cuda-12.8": (r"bin-ubuntu-cuda-12\.\d-x64\.tar\.gz$", r"^cudart-llama-.*bin-ubuntu-cuda-12\.\d-x64\.tar\.gz$",
                      "CUDA 12: NVIDIA, driver 570 or newer"),
        "rocm": (r"bin-ubuntu-(rocm|hip)[\d.\-]*-x64\.tar\.gz$", None,
                 "ROCm/HIP: AMD Radeon RX 7000/9000 and Ryzen AI (needs the amdgpu driver)"),
        "sycl": (r"bin-ubuntu-sycl-fp16-x64\.tar\.gz$", None, "SYCL: Intel Arc (needs Intel's oneAPI runtime)"),
        "cpu": (r"bin-ubuntu-x64\.tar\.gz$", None, "CPU only"),
    },
    "linux-arm64": {
        "vulkan": (r"bin-ubuntu-vulkan-arm64\.tar\.gz$", None, "Vulkan: any GPU with a Vulkan driver"),
        "cuda-13.5": (r"bin-ubuntu-cuda-13\.\d-arm64\.tar\.gz$",
                      r"^cudart-llama-.*bin-ubuntu-cuda-13\.\d-arm64\.tar\.gz$", "CUDA 13: NVIDIA (DGX Spark, Jetson Thor)"),
        "cpu": (r"bin-ubuntu-arm64\.tar\.gz$", None, "CPU only"),
    },
}
VARIANTS = ALL_VARIANTS.get(platform_key(), {})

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


# Linux: system libraries llama.cpp builds load, and the package that has each one, per distro family
LIB_PKGS = {
    "libgomp.so.1": {"debian": "libgomp1", "fedora": "libgomp", "arch": "gcc-libs", "suse": "libgomp1"},
    "libvulkan.so.1": {"debian": "libvulkan1 mesa-vulkan-drivers", "fedora": "vulkan-loader mesa-vulkan-drivers",
                       "arch": "vulkan-icd-loader", "suse": "libvulkan1"},
    "libssl.so.3": {"debian": "libssl3", "fedora": "openssl-libs", "arch": "openssl", "suse": "libopenssl3"},
    "libcrypto.so.3": {"debian": "libssl3", "fedora": "openssl-libs", "arch": "openssl", "suse": "libopenssl3"},
    "libcurl.so.4": {"debian": "libcurl4", "fedora": "libcurl", "arch": "curl", "suse": "libcurl4"},
    "libstdc++.so.6": {"debian": "libstdc++6", "fedora": "libstdc++", "arch": "gcc-libs", "suse": "libstdc++6"},
    "libnuma.so.1": {"debian": "libnuma1", "fedora": "numactl-libs", "arch": "numactl", "suse": "libnuma1"},   # vLLM's CPU build
    "g++": {"debian": "g++", "fedora": "gcc-c++", "arch": "gcc", "suse": "gcc-c++"},   # vLLM's CPU build compiles its kernels
}
MISSING_LIB = re.compile(r"(lib[\w.+-]+?\.so(?:\.\d+)*): cannot open shared object file")
GPU_RUNTIME_LIB = re.compile(r"^lib(amdhip|hipblas|rocblas|rocm|hsa-runtime|cublas|cudart|cuda\.|nvidia|sycl|ze_loader|"
                             r"mkl|svml|OpenCL|vulkan)", re.I)


def distro_family(os_release: str = "/etc/os-release", text: str | None = None) -> str:
    """debian, fedora, arch, suse, or '' (for package-install hints). `text`: an os-release read elsewhere (WSL)."""
    if text is None:
        try:
            text = Path(os_release).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
    txt = text.lower()
    ids = " ".join(re.findall(r"^(?:id|id_like)=\"?([^\"\n]+)", txt, re.M))
    for fam, keys in (("arch", ("arch", "manjaro", "endeavouros", "cachyos")), ("fedora", ("fedora", "rhel", "centos", "nobara")),
                      ("suse", ("suse",)), ("debian", ("debian", "ubuntu", "mint", "pop"))):
        if any(k in ids for k in keys):
            return fam
    return ""


def install_hint(libs: list[str], family: str | None = None) -> str:
    """The command that installs these libraries on this distro, e.g. 'sudo apt install libgomp1'."""
    fam = distro_family() if family is None else family
    pkgs = []
    for lib in libs:
        p = LIB_PKGS.get(lib, {}).get(fam or "debian")
        if p and p not in pkgs:
            pkgs.append(p)
    if not pkgs:
        return ""
    cmd = {"arch": "sudo pacman -S --needed", "fedora": "sudo dnf install", "suse": "sudo zypper install"}.get(fam, "sudo apt install")
    return f"{cmd} {' '.join(pkgs)}"


def missing_libs(exe: str) -> list[str]:
    """Linux: shared libraries the engine needs that this system doesn't have (from ldd)."""
    if not sys.platform.startswith("linux") or not shutil.which("ldd"):
        return []
    try:
        r = subprocess.run(["ldd", exe], capture_output=True, text=True, timeout=20, cwd=str(Path(exe).parent))
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted({m.group(1) for m in re.finditer(r"^\s*(\S+)\s*=>\s*not found", r.stdout, re.M)})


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

def _has_builds(assets: list[dict[str, Any]]) -> bool:
    """Does this release carry a build for this computer (its Vulkan or CPU build, say)?"""
    pats = [p for p, _, _ in VARIANTS.values()]
    return any(re.search(p, a.get("name", "")) for a in assets for p in pats)


def latest_release(force: bool = False) -> dict[str, Any]:
    """The newest llama.cpp build that ships binaries for this computer.

    ggml-org now publishes stable vX.Y.Z releases (marked "latest" on GitHub, with no binaries) next to
    the bNNNNN builds that carry them (flagged as pre-releases), so "latest" is the wrong question."""
    if not VARIANTS:
        raise RuntimeError(f"Talos has no llama.cpp builds for {platform.system()} {platform.machine()}; "
                           "install llama-server yourself and set its path in Settings")
    rels = net.get_json(RELEASES, ttl=0 if force else 3600)
    rel = None
    for r in rels if isinstance(rels, list) else []:
        if r.get("draft") or not _has_builds(r.get("assets", [])):
            continue
        if rel is None or (r.get("published_at") or "") > (rel.get("published_at") or ""):
            rel = r
    if rel is None:
        raise RuntimeError(f"no llama.cpp release with {platform_key()} builds found on GitHub")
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


def _strip_top(names: list[str]) -> str:
    """The single folder every entry sits in ("llama-b13435/"), or "" when there isn't one."""
    tops = {n.replace("\\", "/").lstrip("./").split("/", 1)[0] for n in names if n.strip("./")}
    if len(tops) != 1:
        return ""
    top = tops.pop()
    return top + "/" if any("/" in n.replace("\\", "/").lstrip("./") for n in names) else ""


def extract(archive: Path, dest: Path) -> None:
    """Unpack a .zip or .tar.gz build into dest, dropping the one folder it is wrapped in (llama-b13435/,
    cudart-llama-…/) so the CUDA runtime lands next to llama-server. Refuses paths that leave dest."""
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            infos = z.infolist()
            top = _strip_top([i.filename for i in infos])
            for i in infos:
                rel = i.filename.replace("\\", "/")
                rel = rel[len(top):] if top and rel.startswith(top) else rel
                p = Path(rel)
                if not rel or p.is_absolute() or ".." in p.parts:
                    if rel:
                        raise RuntimeError("unsafe path in archive")
                    continue
                if i.is_dir():
                    (dest / p).mkdir(parents=True, exist_ok=True)
                    continue
                (dest / p).parent.mkdir(parents=True, exist_ok=True)
                with z.open(i) as src, open(dest / p, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
        return
    if name.endswith((".tar.gz", ".tgz", ".tar.xz", ".tar")):
        with tarfile.open(archive) as t:
            members = t.getmembers()
            top = _strip_top([m.name for m in members])
            keep = []
            for m in members:
                n = m.name.lstrip("./")
                if top:
                    if not n.startswith(top):
                        continue  # the wrapping folder itself
                    m.name = n[len(top):]
                if not m.name:
                    continue
                if m.name.startswith("/") or ".." in Path(m.name).parts:
                    raise RuntimeError("unsafe path in archive")
                if (m.issym() or m.islnk()) and (m.linkname.startswith("/") or ".." in Path(m.linkname).parts):
                    raise RuntimeError("unsafe link in archive")
                if m.islnk() and top and m.linkname.startswith(top):
                    m.linkname = m.linkname[len(top):]
                keep.append(m)
            try:
                t.extractall(dest, members=keep, filter="data")
            except TypeError:  # Python without extraction filters (checked above instead)
                t.extractall(dest, members=keep)
        return
    raise RuntimeError(f"don't know how to unpack {archive.name}")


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
            extract(zpath, tmp_dir / "x")
            zpath.unlink()
        x = tmp_dir / "x"
        exe = next(x.rglob(EXE), None)
        if not exe:
            raise RuntimeError("llama-server not found in the archive")
        if exe.parent != x:  # flatten one nested folder
            for item in exe.parent.iterdir():
                shutil.move(str(item), str(x / item.name))
            exe = x / EXE
        if os.name != "nt":
            exe.chmod(exe.stat().st_mode | 0o111)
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
