"""vLLM serving engine for multi-user deployments.

llama.cpp is Talos's default: it runs anything on anything by tiering weights
across VRAM, RAM and SSD. vLLM is the choice when several people share one
GPU server: continuous batching and paged attention serve many concurrent
requests far more efficiently.

vLLM runs on Linux only (its docs point Windows users to WSL2), so Talos launches it one of five ways:
  managed  Talos's own vLLM: installed by Talos (with uv) into a folder of its own, the right build for the
           GPU (CUDA 13, CUDA 12, ROCm, Intel XPU, or CPU for testing). On Windows it lives inside WSL2.
  native   `vllm` already on PATH (a Linux install of your own)
  wsl      your own vLLM inside WSL2 on Windows (NVIDIA GPUs are passed through)
  docker   the official container (vllm/vllm-openai, -rocm, -xpu)
  external an existing vLLM server, by URL
"""

from __future__ import annotations

import collections
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import backend, config, hardware, hub, net, paths, uvtool
from .hardware import GB, NO_WINDOW

VLLM_FALLBACK = "0.35.0"        # newest release Talos was tested with; PyPI is asked for the current one
CUDA12_VLLM = "0.32.0"          # the last vLLM built for CUDA 12 (vLLM 0.33+ need a CUDA 13 driver)
DOCKER_IMAGES = {"nvidia": "vllm/vllm-openai:latest", "amd": "vllm/vllm-openai-rocm:latest",
                 "intel": "vllm/vllm-openai-xpu:latest", "cpu": "vllm/vllm-openai-cpu:latest"}
CONTAINER = "talos-vllm"
MANAGED_DIRNAME = "vllm"        # under Talos's data folder on Linux; ~/.local/share/talos-vllm inside WSL
STATUS_FILE = "talos-vllm.json"
NIGHTLY_INDEX = "https://wheels.vllm.ai/nightly"             # CUDA 13 builds of vLLM's main branch
ROCM_NIGHTLY_INDEX = "https://wheels.vllm.ai/rocm/nightly"   # one folder per ROCm version (rocm101/, ...)
NIGHTLY_TARGETS = ("cuda13", "rocm")                         # the builds vLLM publishes every night

TARGETS: dict[str, dict[str, str]] = {
    "cuda13": {"label": "NVIDIA, CUDA 13", "python": "3.12"},
    "cuda12": {"label": f"NVIDIA, CUDA 12 (vLLM {CUDA12_VLLM})", "python": "3.12"},
    "rocm": {"label": "AMD, ROCm", "python": "3.14"},       # vLLM's ROCm wheels are built for Python 3.14 only
    "xpu": {"label": "Intel Arc, XPU", "python": "3.12"},
    "cpu": {"label": "CPU only (slow: for trying vLLM out)", "python": "3.12"},
}


def _run(cmd: list[str], timeout: float = 20, env: dict[str, str] | None = None) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, creationflags=NO_WINDOW, env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)
    raw = (r.stdout or b"") + (r.stderr or b"")
    text = raw.decode("utf-16-le", "ignore") if raw[:2] in (b"\xff\xfe",) or b"\x00" in raw[:40] else \
        raw.decode("utf-8", "replace")
    return r.returncode, text.replace("\x00", "")


# --------------------------------------------------------------------------- where vLLM lives (managed)

def _wsl_distros() -> list[str]:
    if sys.platform != "win32" or not shutil.which("wsl"):
        return []
    code, text = _run(["wsl", "-l", "-q"])
    if code != 0:
        return []
    return [d.strip() for d in text.splitlines() if d.strip() and "docker-desktop" not in d.lower()]


def wsl_distro() -> str | None:
    ds = _wsl_distros()
    want = config.get("vllm_wsl_distro") or ""
    return want if want in ds else (ds[0] if ds else None)


class Place:
    """Where Talos's own vLLM is installed: a folder on Linux, or a folder inside a WSL distro on Windows.

    Commands are built as lists; inside WSL they are wrapped in `wsl -d <distro> -- env K=V ...`."""

    def __init__(self) -> None:
        self.wsl = sys.platform == "win32"
        self.distro = wsl_distro() if self.wsl else None
        self._home: str | None = None

    @property
    def ok(self) -> bool:
        return not self.wsl or bool(self.distro)

    def home(self) -> str:
        if not self.wsl:
            return str(Path.home())
        if self._home is None:
            code, text = _run(["wsl", "-d", self.distro or "", "--", "sh", "-c", 'printf %s "$HOME"'], 60)
            self._home = text.strip().splitlines()[-1] if code == 0 and text.strip() else "/root"
        return self._home

    def dir(self) -> str:
        if not self.wsl:
            return str(paths.app_dir() / MANAGED_DIRNAME)
        return self.home() + "/.local/share/talos-vllm"

    def join(self, *parts: str) -> str:
        return "/".join([self.dir().rstrip("/"), *parts]) if self.wsl else str(Path(self.dir(), *parts))

    def cmd(self, argv: list[str], env: dict[str, str] | None = None) -> list[str]:
        if not self.wsl:
            return argv
        pre = ["wsl", "-d", self.distro or "", "--"]
        return pre + (["env", *[f"{k}={v}" for k, v in (env or {}).items()]] if env else []) + argv

    def env(self, extra: dict[str, str] | None = None) -> dict[str, str] | None:
        """Environment for Popen: on Linux the variables go here; inside WSL they ride on the command."""
        if self.wsl:
            return None
        return dict(os.environ, **(extra or {}))

    def read(self, rel: str) -> str | None:
        if not self.wsl:
            try:
                return Path(self.join(rel)).read_text(encoding="utf-8")
            except OSError:
                return None
        code, text = _run(self.cmd(["cat", self.join(rel)]), 30)
        return text if code == 0 else None

    def free_bytes(self) -> int:
        if not self.wsl:
            d = Path(self.dir())
            while not d.exists():
                d = d.parent
            return shutil.disk_usage(d).free
        code, text = _run(self.cmd(["df", "-B1", "--output=avail", self.home()]), 30)
        nums = re.findall(r"^\s*(\d+)\s*$", text, re.M)
        return int(nums[-1]) if code == 0 and nums else 0

    def size_bytes(self) -> int:
        if not self.wsl:
            total = 0
            for root, _dirs, files in os.walk(self.dir()):
                for f in files:
                    try:
                        total += os.lstat(os.path.join(root, f)).st_size
                    except OSError:
                        pass
            return total
        code, text = _run(self.cmd(["du", "-sb", self.dir()]), 60)
        m = re.match(r"\s*(\d+)", text)
        return int(m.group(1)) if code == 0 and m else 0


def managed_status(place: Place | None = None) -> dict[str, Any] | None:
    """Talos's own vLLM, if it is set up: {target, version, python, installed, dir, where}."""
    place = place or Place()
    if not place.ok:
        return None
    raw = place.read(STATUS_FILE)
    if not raw:
        return None
    try:
        st = json.loads(raw)
    except ValueError:
        return None
    st.update(dir=place.dir(), where=f"WSL ({place.distro})" if place.wsl else "this computer")
    return st


def managed_exe(place: Place | None = None) -> str:
    place = place or Place()
    return place.join("venv", "bin", "vllm")


# --------------------------------------------------------------------------- detection

def detect() -> dict[str, Any]:
    """Which vLLM launchers work here, and which GPUs vLLM can use."""
    hw = hardware.probe()
    report = hardware.vendor_report(hw)
    place = Place()
    out: dict[str, Any] = {"gpus": report, "native": None, "wsl": None, "docker": None, "managed": None,
                           "external": config.get("vllm_url") or None, "platform": sys.platform,
                           "target": pick_target(report), "targets": {k: v["label"] for k, v in TARGETS.items()},
                           "setup": setup_status(), "place": place.dir() if place.ok else None,
                           "channel": config.get("vllm_channel") or "release", "nightly_targets": list(NIGHTLY_TARGETS)}
    try:
        out["managed"] = managed_status(place)
    except Exception:
        out["managed"] = None
    if out["managed"]:
        out["channel"] = out["managed"].get("channel") or "release"
    exe = shutil.which("vllm")
    if exe:
        code, text = _run([exe, "--version"], 60)
        out["native"] = {"exe": exe, "version": text.strip().splitlines()[-1] if code == 0 and text.strip() else ""}
    distros = _wsl_distros()
    if distros:
        distro = place.distro or distros[0]
        c2, t2 = _run(["wsl", "-d", distro, "--", "bash", "-lc",
                       "command -v vllm >/dev/null && vllm --version 2>/dev/null | tail -1"], 90)
        out["wsl"] = {"distros": distros, "distro": distro, "vllm": t2.strip() if c2 == 0 and t2.strip() else None}
    elif sys.platform == "win32":
        out["wsl"] = {"distros": [], "distro": None, "vllm": None,
                      "missing": "WSL has no Linux distribution: run  wsl --install -d Ubuntu-24.04  and restart"}
    if shutil.which("docker"):
        code, text = _run(["docker", "info", "--format", "{{json .Runtimes}}"], 20)
        if code == 0:
            out["docker"] = {"running": True, "nvidia_runtime": "nvidia" in text}
        else:
            out["docker"] = {"running": False}
    vendors = {g["vendor"] for g in report if g.get("vllm_ok")}
    out["supported_gpu"] = bool(vendors)
    out["launcher"] = pick_launcher(out)
    return out


def pick_launcher(d: dict[str, Any]) -> str | None:
    want = config.get("vllm_launcher") or "auto"
    if want != "auto":
        return want
    if d.get("external"):
        return "external"
    if d.get("managed"):
        return "managed"
    if d.get("native"):
        return "native"
    if (d.get("wsl") or {}).get("vllm"):
        return "wsl"
    if (d.get("docker") or {}).get("running"):
        return "docker"
    return None


def pick_target(report: list[dict[str, Any]]) -> str | None:
    """The vLLM build for the strongest GPU vLLM supports here (None: no such GPU)."""
    ok = [g for g in report if g.get("vllm_ok")]
    if not ok:
        return None
    best = max(ok, key=lambda g: (not g.get("integrated"), g.get("vram_gb") or 0))
    if best["vendor"] == "nvidia":
        return "cuda13" if (best.get("vllm_cuda") or 13) >= 13 else "cuda12"
    return {"amd": "rocm", "intel": "xpu"}.get(best["vendor"])


# --------------------------------------------------------------------------- setup (managed install)

_setup_lock = threading.Lock()
SETUP: dict[str, Any] = {"active": False, "target": None, "steps": [], "error": None, "done": False,
                         "log": collections.deque(maxlen=400), "started": 0.0, "finished": 0.0,
                         "bytes": 0, "need": 0, "fixes": []}

STEP_NAMES = [("check", "Check the GPU, driver and disk"), ("uv", "Get uv (Python installer)"),
              ("python", "Get Python"), ("vllm", "Download vLLM and PyTorch"),
              ("kernels", "Download GPU kernels"), ("verify", "Check vLLM sees the GPU")]


def setup_status() -> dict[str, Any]:
    with _setup_lock:
        s = dict(SETUP)
        s["log"] = list(SETUP["log"])[-30:]
        s["steps"] = [dict(x) for x in SETUP["steps"]]
        return s


def _step(key: str, state: str, detail: str = "") -> None:
    with _setup_lock:
        for st in SETUP["steps"]:
            if st["key"] == key:
                st["state"] = state
                if detail:
                    st["detail"] = detail
                if state == "active" and not st.get("t0"):
                    st["t0"] = time.time()
                if state in ("done", "error", "skipped"):
                    st["t1"] = time.time()


def latest_version() -> str:
    try:
        return str(net.get_json("https://pypi.org/pypi/vllm/json", ttl=3600)["info"]["version"])
    except Exception:
        return VLLM_FALLBACK


def _cpu_wheel(version: str, machine: str) -> str:
    """The CPU build of vLLM is a file on its GitHub release, not on PyPI."""
    arch = "aarch64" if machine.lower() in ("aarch64", "arm64") else "x86_64"
    rel = net.get_json(f"https://api.github.com/repos/vllm-project/vllm/releases/tags/v{version}", ttl=3600)
    for a in rel.get("assets", []):
        if re.match(rf"^vllm-{re.escape(version)}\+cpu-.*manylinux_\d+_\d+_{arch}\.whl$", a.get("name", "")):
            return a["browser_download_url"]
    raise RuntimeError(f"vLLM {version} has no CPU build for {arch}")


def _version_key(v: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", v.split("+")[0]))


def _index_wheels(url: str, python: str = "") -> list[str]:
    """vLLM versions a wheel index has (a PEP 503 page), newest last; `python` (3.14) keeps the wheels built
    for that Python (or for every Python: abi3)."""
    with net.open_url(url.rstrip("/") + "/vllm/", timeout=30) as r:
        page = r.read().decode("utf-8", "replace")
    tag = "cp" + python.replace(".", "")
    found = set()
    for name in re.findall(r">\s*(vllm-[^<\s]+\.whl)\s*<", page):
        parts = name[:-4].replace("%2B", "+").split("-")
        if len(parts) >= 5 and (not python or parts[2] == tag or parts[3] == "abi3"):
            found.add(parts[1])
    return sorted(found, key=_version_key)


def nightly(target: str) -> tuple[str, str]:
    """(index URL, version) of the newest nightly build of vLLM for this target.

    Models newer than the last vLLM release need one: vLLM says so in the model's recipe."""
    if target not in NIGHTLY_TARGETS:
        raise RuntimeError(f"vLLM has no nightly build for {TARGETS.get(target, {}).get('label', target)}; "
                           f"nightly builds exist for {' and '.join(TARGETS[t]['label'] for t in NIGHTLY_TARGETS)}")
    py = TARGETS[target]["python"]
    if target == "cuda13":
        versions = _index_wheels(NIGHTLY_INDEX)
        if not versions:
            raise RuntimeError(f"no nightly build of vLLM at {NIGHTLY_INDEX}")
        return NIGHTLY_INDEX, versions[-1]
    with net.open_url(ROCM_NIGHTLY_INDEX + "/", timeout=30) as r:
        folders = re.findall(r'href="(rocm\d+)/"', r.read().decode("utf-8", "replace"))
    best: tuple[str, str] | None = None
    for f in folders:   # each ROCm version has its own index; take the one with the newest vLLM for this Python
        try:
            versions = _index_wheels(f"{ROCM_NIGHTLY_INDEX}/{f}", py)
        except OSError:
            continue
        if versions and (best is None or _version_key(versions[-1]) > _version_key(best[1])):
            best = (f"{ROCM_NIGHTLY_INDEX}/{f}/", versions[-1])
    if not best:
        raise RuntimeError(f"no nightly ROCm build of vLLM for Python {py} at {ROCM_NIGHTLY_INDEX}")
    return best


def pip_args(target: str, version: str, machine: str = "x86_64", nightly_index: str = "") -> list[str]:
    """What `uv pip install` gets for each build (from vLLM's install docs for 0.35).

    nightly_index: install `version` from that index (see nightly()) in place of the release."""
    if nightly_index:
        # the exact version: a pre-release is only installed when it is asked for by name
        args = [f"vllm=={version}", "--extra-index-url", nightly_index]
        return args + ["--torch-backend=auto"] if target == "cuda13" else args
    if target == "cuda13":
        return [f"vllm=={version}", "--torch-backend=auto"]
    if target == "cuda12":
        return [f"vllm=={CUDA12_VLLM}", "--extra-index-url", f"https://wheels.vllm.ai/{CUDA12_VLLM}/cu129",
                "--torch-backend=cu129"]
    if target == "rocm":
        # the ROCm index has the newest ROCm build; uv prefers it over PyPI's CUDA one
        return ["vllm", "--extra-index-url", "https://wheels.vllm.ai/rocm/"]
    if target == "xpu":
        return [f"vllm=={version}", "--extra-index-url", f"https://wheels.vllm.ai/{version}/xpu",
                "--extra-index-url", "https://download.pytorch.org/whl/xpu", "--index-strategy", "unsafe-best-match",
                "--find-links", "https://vllm-project.github.io/vllm-xpu-kernels/whl/vllm-xpu-kernels/"]
    if target == "cpu":
        return [_cpu_wheel(version, machine), "--torch-backend", "cpu"]
    raise ValueError(f"unknown vLLM build {target}")


def uv_refused_wheel(log: str) -> str | None:
    """The package (name==version) uv gave up on because one of its commands has a name uv calls invalid."""
    if not re.search(r"(?i)invalid (entry point|console script|script) name|entry point name", log):
        return None
    m = re.search(r"\(([A-Za-z0-9_.\-]+==[^)\s]+)\)", log) or re.search(r"`([A-Za-z0-9_.\-]+==[^`\s]+)`", log)
    return m.group(1) if m else None


def _index_args(args: list[str]) -> list[str]:
    """The package indexes among uv's arguments, in the form pip takes them."""
    out: list[str] = []
    for i, a in enumerate(args):
        if a in ("--extra-index-url", "--find-links", "--index-url") and i + 1 < len(args):
            out += [a, args[i + 1]]
    return out


NEED_GB = {"cuda13": 25, "cuda12": 25, "rocm": 40, "xpu": 25, "cpu": 8}

_SIZE = re.compile(r"Downloading\s+(\S+)\s+\(([\d.]+)\s*([KMG]i?B)\)")
_UNIT = {"KIB": 1024, "KB": 1000, "MIB": 1024 ** 2, "MB": 1000 ** 2, "GIB": 1024 ** 3, "GB": 1000 ** 3}


def start_setup(target: str | None = None, channel: str | None = None) -> dict[str, Any]:
    """Install vLLM for this GPU into Talos's own folder (in WSL on Windows), in the background.

    channel: "release" (the newest release) or "nightly" (the newest build of vLLM's main branch, for models
    that came out after the last release); None keeps the one chosen before."""
    with _setup_lock:
        if SETUP["active"]:
            return setup_status()
        SETUP.update(active=True, target=target, error=None, done=False, started=time.time(), finished=0.0,
                     bytes=0, need=0, fixes=[], steps=[{"key": k, "label": v, "state": "pending", "detail": ""}
                                                         for k, v in STEP_NAMES])
        SETUP["log"].clear()
    threading.Thread(target=_setup_guard, args=(target, channel), daemon=True, name="talos-vllm-setup").start()
    return setup_status()


def _setup_guard(target: str | None, channel: str | None = None) -> None:
    try:
        _setup_worker(target, channel)
    except Exception as e:
        with _setup_lock:
            SETUP["error"] = str(e) or type(e).__name__
            for st in SETUP["steps"]:
                if st["state"] == "active":
                    st["state"] = "error"
    finally:
        with _setup_lock:
            SETUP["active"] = False
            SETUP["finished"] = time.time()


def _log(line: str) -> None:
    with _setup_lock:
        SETUP["log"].append(line.rstrip()[:400])


def _stream(cmd: list[str], env: dict[str, str] | None, on_line=None, timeout: float = 7200) -> int:
    _log("$ " + " ".join(shlex.quote(c) for c in cmd if not c.startswith(("HF_TOKEN=", "VLLM_API_KEY="))))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                         creationflags=NO_WINDOW, text=True, encoding="utf-8", errors="replace", bufsize=1)
    t0 = time.time()
    for line in p.stdout:  # type: ignore[union-attr]
        line = line.rstrip()
        if line:
            _log(line)
            if on_line:
                on_line(line)
        if time.time() - t0 > timeout:
            p.kill()
            break
    return p.wait()


def _setup_worker(target: str | None, channel: str | None = None) -> None:
    place = Place()
    channel = channel or config.get("vllm_channel") or "release"
    if channel not in ("release", "nightly"):
        raise RuntimeError(f"unknown vLLM channel {channel}")
    hw = hardware.probe()
    report = hardware.vendor_report(hw)
    # ---- 1. GPU, driver, disk
    _step("check", "active")
    if sys.platform == "win32" and not place.ok:
        raise RuntimeError("vLLM runs on Linux. On Windows Talos sets it up inside WSL2, which has no Linux "
                           "distribution yet: run  wsl --install -d Ubuntu-24.04  in PowerShell, restart, "
                           "then set up vLLM again.")
    target = target or pick_target(report)
    if not target:
        why = "; ".join(f"{g['name']}: {g['vllm']}" for g in report) or "no GPU found"
        raise RuntimeError(f"no GPU here that vLLM supports ({why}). Use the llama.cpp engine, or choose "
                           "the CPU build to try vLLM out.")
    if target not in TARGETS:
        raise RuntimeError(f"unknown vLLM build {target}")
    if place.wsl and target in ("rocm", "xpu"):
        raise RuntimeError("vLLM's AMD and Intel builds need Linux itself; WSL2 only passes NVIDIA GPUs through. "
                           "Run Talos on Linux to serve with vLLM on this GPU.")
    with _setup_lock:
        SETUP["target"] = target
    machine = "x86_64"
    if place.wsl:
        code, text = _run(place.cmd(["uname", "-m"]), 60)
        machine = text.strip().splitlines()[-1] if code == 0 and text.strip() else "x86_64"
    else:
        import platform as _pf
        machine = _pf.machine()
    free = place.free_bytes()
    need = NEED_GB[target] * GB
    if free and free < need:
        raise RuntimeError(f"vLLM and PyTorch need about {NEED_GB[target]} GB; {place.dir()} has "
                           f"{free / GB:.0f} GB free")
    nightly_index = ""
    if channel == "nightly":
        nightly_index, version = nightly(target)
    else:
        version = CUDA12_VLLM if target == "cuda12" else latest_version()
    what = f"nightly {version}" if nightly_index else version if target != "rocm" else "newest ROCm build"
    _step("check", "done", f"{TARGETS[target]['label']} · vLLM {what}"
                           f" · {free / GB:.0f} GB free" + (f" · WSL {place.distro}" if place.wsl else ""))

    # ---- 2. uv
    _step("uv", "active")
    base = place.dir()
    if place.wsl:
        uv_local = uvtool.download("linux", machine)
        code, win_path = _run(["wsl", "-d", place.distro or "", "--", "wslpath", "-a", str(uv_local)], 60)
        if code != 0:
            raise RuntimeError(f"WSL couldn't see {uv_local}: {win_path.strip()}")
        uv = place.join("bin", "uv")
        code, text = _run(place.cmd(["sh", "-c", f'mkdir -p "$(dirname {shlex.quote(uv)})" && '
                                                 f'cp {shlex.quote(win_path.strip())} {shlex.quote(uv)} && '
                                                 f'chmod +x {shlex.quote(uv)}']), 120)
        if code != 0:
            raise RuntimeError(f"couldn't copy uv into WSL: {text.strip()[-300:]}")
    else:
        Path(base).mkdir(parents=True, exist_ok=True)
        uv = uvtool.ensure()
    code, text = _run(place.cmd([uv, "--version"]), 60)
    if code != 0:
        raise RuntimeError(f"uv doesn't run: {text.strip()[-300:]}")
    _step("uv", "done", text.strip().splitlines()[-1])

    uv_env = {"UV_CACHE_DIR": place.join("uv-cache"), "UV_PYTHON_INSTALL_DIR": place.join("python"),
              "UV_NO_PROGRESS": "1", "UV_PYTHON_PREFERENCE": "only-managed", "UV_NO_CONFIG": "1"}
    # ---- 3. Python (uv downloads its own build: no system Python needed)
    py = TARGETS[target]["python"]
    _step("python", "active", f"Python {py}")
    venv = place.join("venv")
    if _stream(place.cmd([uv, "venv", "--clear", "--seed", "--python", py, venv], uv_env),
               place.env(uv_env)) != 0:
        raise RuntimeError(f"uv couldn't create a Python {py} environment (see the log)")
    _step("python", "done", f"Python {py} in {venv}")

    # ---- 4. vLLM + PyTorch for this GPU
    args = pip_args(target, version, machine, nightly_index)
    _step("vllm", "active", "resolving packages")
    python = place.join("venv", "bin", "python")
    sizes: dict[str, int] = {}
    got: set[str] = set()

    def on_line(line: str) -> None:
        m = _SIZE.search(line)
        if m:
            sizes[m.group(1)] = int(float(m.group(2)) * _UNIT.get(m.group(3).upper(), 1))
            _step("vllm", "active", f"downloading {m.group(1)} ({m.group(2)} {m.group(3)})")
        m2 = re.search(r"^\s*Downloaded\s+(\S+)", line)
        if m2:
            got.add(m2.group(1))
        if re.search(r"^(Prepared|Installed)\s+\d+\s+packages?", line.strip()):
            _step("vllm", "active", line.strip())
        with _setup_lock:
            SETUP["need"] = sum(sizes.values())
            SETUP["bytes"] = sum(v for k, v in sizes.items() if k in got)

    rc = 1
    dropped = False
    by_pip: set[str] = set()
    while True:
        rc = _stream(place.cmd([uv, "pip", "install", "--python", python, *args], uv_env), place.env(uv_env), on_line)
        if rc == 0:
            break
        tail = "\n".join(list(SETUP["log"])[-15:])
        wheel = uv_refused_wheel(tail)
        if wheel and wheel not in by_pip:
            # uv won't install a wheel whose commands have names it calls invalid (rocm-sdk-core: "amdclang++").
            # pip installs it; uv then finds it there and carries on with the rest
            by_pip.add(wheel)
            with _setup_lock:
                SETUP["fixes"].append(f"uv refused {wheel}; installed it with pip")
            _step("vllm", "active", f"installing {wheel} with pip")
            if _stream(place.cmd([python, "-m", "pip", "install", "--no-deps", wheel, *_index_args(args)], uv_env),
                       place.env(uv_env), on_line) == 0:
                continue
            break
        if not dropped and re.search(r"(?i)timed out|connection|reset by peer|temporar|network|503|502", tail):
            dropped = True  # one retry: a dropped connection mid-download is the usual failure
            with _setup_lock:
                SETUP["fixes"].append("the download dropped; trying again")
            continue
        break
    if rc != 0:
        tail = "\n".join(list(SETUP["log"])[-6:])
        raise RuntimeError(f"installing vLLM failed:\n{tail}")
    code, text = _run(place.cmd([python, "-c", "import vllm,sys;sys.stdout.write(vllm.__version__)"]), 300)
    installed = text.strip().splitlines()[-1] if code == 0 and text.strip() else version
    _step("vllm", "done", f"vLLM {installed}")

    # ---- 5. FlashInfer's precompiled kernels (NVIDIA): without them vLLM compiles for minutes at start
    if target in ("cuda13", "cuda12"):
        _step("kernels", "active", "vllm download-kernels")
        rc = _stream(place.cmd([place.join("venv", "bin", "vllm"), "download-kernels"], uv_env), place.env(uv_env))
        _step("kernels", "done" if rc == 0 else "skipped",
              "FlashInfer kernels ready" if rc == 0 else "not available; vLLM builds them the first time it starts")
    else:
        _step("kernels", "skipped", "not needed for this build")

    # ---- 6. does PyTorch see the GPU?
    _step("verify", "active")
    probe = ("import json,torch,sys;d={'torch':torch.__version__,'cuda':torch.cuda.is_available(),"
             "'n':torch.cuda.device_count() if torch.cuda.is_available() else 0,"
             "'hip':getattr(torch.version,'hip',None),"
             "'xpu':bool(getattr(torch,'xpu',None) and torch.xpu.is_available())};"
             "d['name']=torch.cuda.get_device_name(0) if d['cuda'] else '';sys.stdout.write(json.dumps(d))")
    def ask_torch() -> dict[str, Any]:
        cenv = target_env(place, target)
        code, text = _run(place.cmd([python, "-c", probe], cenv), 600, env=place.env(cenv))
        try:
            return json.loads(text.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise RuntimeError(f"PyTorch didn't start: {text.strip()[-400:]}") from None

    info = ask_torch()
    sees = info.get("cuda") or info.get("xpu")
    if target == "cuda13" and not sees and "+cpu" in str(info.get("torch")):
        # uv couldn't read the driver version (it happens inside WSL) and fell back to PyTorch's CPU build:
        # ask for the CUDA 13 build by name
        with _setup_lock:
            SETUP["fixes"].append("uv picked PyTorch's CPU build; reinstalling the CUDA 13 build")
        _step("verify", "active", "reinstalling PyTorch for CUDA 13")
        _stream(place.cmd([uv, "pip", "install", "--python", python, f"vllm=={installed}", "--torch-backend=cu130",
                           "--reinstall-package", "torch"], uv_env), place.env(uv_env))
        info = ask_torch()
        sees = info.get("cuda") or info.get("xpu")
    if target != "cpu" and not sees:
        raise RuntimeError(f"vLLM is installed, but PyTorch {info.get('torch')} can't see the GPU. "
                           + gpu_access_hint(target, place))
    # vLLM's compiled kernels load system libraries (the CPU build: libnuma). vLLM itself only warns when one is
    # missing and then fails much later with an unrelated-looking error, so check here and say what to install.
    cenv = target_env(place, target)
    if target != "cpu":
        # PyTorch seeing the GPU isn't the whole story: vLLM picks its platform its own way (on ROCm by asking the
        # AMD SMI library), and "Failed to infer device type" at the first model is a poor place to find out
        code, text = _run(place.cmd([python, "-c", "from vllm.platforms import current_platform as p;import sys;"
                                                   "sys.stdout.write('\\nplatform=' + str(p.device_type or ''))"], cenv),
                          600, env=place.env(cenv))
        found = re.search(r"platform=(\w*)", text or "")
        if code != 0 or not found or not found.group(1):
            raise RuntimeError(f"vLLM is installed and PyTorch {info.get('torch')} sees the GPU, but vLLM itself "
                               f"can't tell which GPU platform this is. " + gpu_access_hint(target, place)
                               + f"\n{(text or '').strip()[-300:]}")
    code, text = _run(place.cmd([python, "-c", "import vllm._C"], cenv), 300, env=place.env(cenv))
    m = backend.MISSING_LIB.search(text or "")
    build = {"cuda13": "CUDA 13", "cuda12": "CUDA 12", "rocm": "ROCm", "xpu": "Intel XPU", "cpu": "CPU"}.get(target, target)
    if m:
        raise RuntimeError(missing_lib_message(m.group(1), place, f"vLLM's {build} build"))
    if target == "cpu":
        # the CPU build compiles its kernels with PyTorch's compiler when it starts, which calls g++
        code, _ = _run(place.cmd(["sh", "-c", "command -v g++ || command -v c++"]), 30)
        if code != 0:
            raise RuntimeError(missing_lib_message("g++", place, f"vLLM's {build} build").replace(
                "a system library", "a C++ compiler (vLLM builds its CPU kernels when it starts), which"))
    detail = (f"{info.get('name') or 'GPU'} · PyTorch {info.get('torch')}" if sees else f"CPU · PyTorch {info.get('torch')}")
    status = {"target": target, "version": installed, "python": py, "installed": time.time(), "torch": info.get("torch"),
              "gpu": info.get("name") or "", "machine": machine, "channel": channel}
    blob = json.dumps(status)
    if place.wsl:
        code, text = _run(place.cmd(["sh", "-c", f"printf %s {shlex.quote(blob)} > {shlex.quote(place.join(STATUS_FILE))}"]), 60)
        if code != 0:
            raise RuntimeError(f"couldn't save the setup inside WSL: {text.strip()}")
    else:
        Path(place.join(STATUS_FILE)).write_text(blob, encoding="utf-8")
    _step("verify", "done", detail)
    if config.get("vllm_launcher") in ("native", "wsl"):
        config.update({"vllm_launcher": "auto"})  # use the vLLM Talos just set up
    if config.get("vllm_channel") != channel:
        config.update({"vllm_channel": channel})   # "Reinstall" keeps the channel
    with _setup_lock:
        SETUP["done"] = True


def too_old_message(launcher: str | None = None) -> str:
    """vLLM (or the Transformers inside it) doesn't know this model's architecture yet: say how to get one that does."""
    st = (managed_status() or {}) if launcher == "managed" else {}
    have = f"vLLM {st['version']}" if st.get("version") else "This vLLM"
    msg = f"{have} is older than this model: it doesn't know the model's architecture yet. "
    if launcher == "managed" and st.get("channel") != "nightly" and st.get("target") in NIGHTLY_TARGETS:
        return msg + ("Set up vLLM's nightly build, which has the newest models: Settings > Serving > Set up vLLM "
                      "with 'nightly build' ticked, or  talos-cli vllm setup --nightly")
    if launcher == "managed" and st.get("channel") == "nightly":
        return msg + ("This is already the nightly build: set up vLLM again for today's build, check the model's "
                      "page for the vLLM it needs, or use llama.cpp with a GGUF of the model.")
    if launcher == "docker":
        return msg + "Pull a newer image (docker pull, or set a nightly image in Settings), or use llama.cpp with a GGUF."
    return msg + "Update vLLM (the model's page says which version it needs), or use llama.cpp with a GGUF of the model."


def missing_lib_message(lib: str, place: Place | None = None, what: str = "vLLM") -> str:
    place = place or Place()
    fam = ""
    if place.wsl:
        code, text = _run(place.cmd(["cat", "/etc/os-release"]), 30)
        fam = backend.distro_family(text=text) if code == 0 else ""
    hint = backend.install_hint([lib], fam if place.wsl else None)
    where = f"the WSL distro {place.distro}" if place.wsl else "this PC"
    how = (f"Install it{' inside WSL' if place.wsl else ''} with:  {hint}" if hint else "Install it with your package manager")
    return f"{what} needs {lib}, a system library {where} doesn't have. {how}  and try again."


def wsl_commit_warning(p: dict[str, Any]) -> str:
    """Windows: vLLM inside WSL runs in a virtual machine whose memory Windows charges against its commit limit
    (RAM + page file). When that runs out, Windows shuts the whole VM down mid-start. Say so beforehand."""
    if sys.platform != "win32":
        return ""
    limit, avail = hardware.commit()
    if not limit:
        return ""
    need = 6 * GB + int(p.get("weights") or 0)          # PyTorch and vLLM's processes, plus the weights it reads
    if p.get("cpu"):
        need += int(float(config.get("vllm_cpu_kv_gb") or 4) * GB)
    if avail >= need:
        return ""
    ram = hardware.memory()[0]
    page = max(0, limit - ram)
    want = int(-(-(page + need + 8 * GB - avail) // (16 * GB)) * 16)
    return (f"vLLM runs inside WSL, whose memory counts against Windows' limit (RAM + page file). About "
            f"{need / GB:.0f} GB is needed and {avail / GB:.0f} GB is free, so Windows may shut WSL down while vLLM "
            f"starts. Close other apps, or set the page file to at least {want} GB: Settings > System > About > "
            f"Advanced system settings > Performance > Advanced > Virtual memory.")


def gpu_access_hint(target: str, place: Place) -> str:
    if place.wsl:
        return ("Update the NVIDIA driver on Windows (WSL uses the Windows driver; don't install one inside "
                "the distro), then run  wsl --shutdown  and try again.")
    if target in ("cuda13", "cuda12"):
        return ("Check that the NVIDIA driver is installed and loaded (nvidia-smi should list the GPU); vLLM "
                f"{'0.33+ needs driver 580 or newer (CUDA 13)' if target == 'cuda13' else '0.32 needs CUDA 12.9 or newer'}.")
    if target == "rocm":
        groups = _run(["id", "-nG"])[1].split()
        missing = [g for g in ("render", "video") if g not in groups]
        tip = (f"add yourself to the {' and '.join(missing)} group{'s' if len(missing) > 1 else ''}: "
               f"sudo usermod -aG render,video $USER, then log out and back in" if missing else "")
        if not os.path.exists("/dev/kfd"):
            return "the amdgpu kernel driver isn't exposing /dev/kfd (a newer kernel or the amdgpu-dkms driver fixes this)."
        if not os.access("/dev/kfd", os.R_OK | os.W_OK):
            return f"this user can't open /dev/kfd: {tip or 'check its permissions'}."
        return tip or "check that the amdgpu driver is loaded (ls /dev/dri should list renderD nodes)."
    if target == "xpu":
        return "install Intel's GPU driver (intel-opencl-icd / level-zero) and add yourself to the render group."
    return ""


def _cpu_env(place: Place, target: str) -> dict[str, str] | None:
    """vLLM's CPU build wants Intel's OpenMP preloaded (it comes with the wheel's dependencies)."""
    if target != "cpu":
        return None
    env = {"VLLM_CPU_KVCACHE_SPACE": str(int(config.get("vllm_cpu_kv_gb") or 4))}
    if not place.wsl:
        hits = sorted(Path(place.join("venv")).glob("lib/python*/site-packages/**/libiomp5.so")) + \
               sorted(Path(place.join("venv")).glob("lib/libiomp5.so"))
        if hits:
            env["LD_PRELOAD"] = str(hits[0])
    else:
        code, text = _run(place.cmd(["sh", "-c", f"find {shlex.quote(place.join('venv'))} -name libiomp5.so | head -1"]), 60)
        if code == 0 and text.strip():
            env["LD_PRELOAD"] = text.strip().splitlines()[-1]
    return env


AMDSMI_LINK = "talos-amdsmi.so"


def _rocm_env(place: Place) -> dict[str, str] | None:
    """ROCm: make PyTorch count GPUs with the AMD SMI library its own wheels ship.

    PyTorch redirects every load of libamd_smi.so to a system copy first ($ROCM_PATH, /opt/rocm on the linker
    path). A system copy of another version answers "no GPUs": torch.cuda.device_count() is then 0 and vLLM
    stops with "Failed to infer device type". amdsmi loads the file AMDSMI_LIB_OVERRIDE names instead, and a
    name that isn't libamd_smi.so* passes PyTorch's redirect, so a link with another name to the bundled copy
    is what it gets."""
    if place.wsl:
        return None
    venv = Path(place.join("venv"))
    libs = sorted(venv.glob("lib/python*/site-packages/_rocm_sdk_core/lib/libamd_smi.so.*"), key=lambda p: len(p.name))
    if not libs:
        return None
    link = venv / AMDSMI_LINK
    try:
        if not (link.is_symlink() and os.readlink(link) == str(libs[0])):
            link.unlink(missing_ok=True)
            link.symlink_to(libs[0])
    except OSError:
        return None
    return {"AMDSMI_LIB_OVERRIDE": str(link)}


def target_env(place: Place, target: str) -> dict[str, str] | None:
    """Environment the vLLM of this build needs, for setup's checks and for serving."""
    if target == "cpu":
        return _cpu_env(place, target)
    if target == "rocm":
        return _rocm_env(place)
    return None


def remove_managed() -> None:
    place = Place()
    if SETUP["active"]:
        raise RuntimeError("vLLM is being set up; wait for it to finish")
    if place.wsl:
        if place.ok:
            _run(place.cmd(["rm", "-rf", place.dir()]), 600)
    else:
        shutil.rmtree(place.dir(), ignore_errors=True)
    with _setup_lock:
        SETUP.update(done=False, error=None, steps=[])


# --------------------------------------------------------------------------- planning

def _repo_config_file(repo: str) -> dict[str, Any]:
    try:
        with net.open_url(hub.resolve_url(repo, "config.json"), timeout=30) as r:
            cfg = json.loads(r.read().decode("utf-8"))
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def _text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg


def _repo_config(repo: str) -> dict[str, Any]:
    return _text_config(_repo_config_file(repo))


def remote_code(repo: str, whole: dict[str, Any] | None = None) -> str:
    """What in this repo is Python code vLLM would have to run to load it ("tokenizer", "model", "tokenizer and
    model"), or "". Transformers runs such code only with --trust-remote-code, which is the user's call."""
    parts = []
    try:
        with net.open_url(hub.resolve_url(repo, "tokenizer_config.json"), timeout=30) as r:
            tok = json.loads(r.read().decode("utf-8"))
        if isinstance(tok, dict) and (tok.get("auto_map") or {}).get("AutoTokenizer"):
            parts.append("tokenizer")
    except Exception:
        pass
    cfg = whole if whole is not None else _repo_config_file(repo)
    auto = cfg.get("auto_map") if isinstance(cfg.get("auto_map"), dict) else {}
    if any(k.startswith("AutoModel") or k == "AutoConfig" for k in auto):
        parts.append("model")
    return " and ".join(parts)


def remote_code_message(repo: str, what: str = "") -> str:
    owner = repo.split("/")[0] if is_repo_id(repo) else "its author"
    return (f"{repo.rsplit('/', 1)[-1]} runs Python code that ships in its repo ({what or 'its tokenizer or model'}), "
            f"and vLLM only runs that when you allow it. If you trust {owner}, turn on 'Trust remote code' in "
            f"Settings > Serving and load it again.")


# Models whose answers come with their thinking and tool calls in a format of their own: the vLLM parsers that
# split them out (by config.json model_type), so "content" is the answer alone. From each model's vLLM recipe.
PARSERS = {"qwen4_moe": ("qwen4", "qwen4"), "qwen4_moe_text": ("qwen4", "qwen4")}


def _keeps_state(cfg: dict[str, Any]) -> bool:
    kinds = cfg.get("layer_types") or cfg.get("layers_block_type") or []
    return isinstance(kinds, list) and any(re.search(r"linear_attention|mamba", str(k)) for k in kinds)


def ngram_table_bytes(cfg: dict[str, Any], whole: dict[str, Any] | None = None) -> int:
    """Size of the n-gram embedding table of a model that has one (Qwen4: 20B of its parameters), else 0.

    vLLM doesn't treat it like the other weights: it is a lookup table that can sit in system RAM (pinned, vLLM's
    default) or on the GPU, so the plan has to place it. cfg is the text config, whole the full config.json."""
    try:
        vocab = int(cfg.get("ngram_vocab_size_base") or 0)
        heads = int(cfg.get("heads_per_ngram") or 0) * max(0, int(cfg.get("ngram_size") or 0) - 1)
        dim = int(cfg.get("ple_embed_dim") or 0)
    except (TypeError, ValueError):
        return 0
    if not (vocab and heads and dim and cfg.get("ple_layer_ids")):
        return 0
    quant = (whole or cfg).get("quantization_config") or {}
    fp8 = "fp8" in str(quant.get("quant_method") if isinstance(quant, dict) else quant).lower()
    return vocab * heads * (dim // heads) * (1 if fp8 else 2)   # one row per n-gram hash, FP8 or BF16


def trained_context(cfg: dict[str, Any]) -> int:
    """The longest context the model supports, as vLLM derives it (max_position_embeddings, times a RoPE
    scaling factor when the config has one). 0 when the config doesn't say."""
    keys = ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "model_max_length",
            "max_sequence_length", "max_seq_length", "seq_len")
    vals = [int(cfg[k]) for k in keys if isinstance(cfg.get(k), (int, float)) and cfg[k] > 0]
    if not vals:
        return 0
    n = float(min(vals))
    rs = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    kind = (rs.get("rope_type") or rs.get("type") or "") if isinstance(rs, dict) else ""
    if isinstance(rs, dict) and rs.get("factor") and kind not in ("su", "longrope", "llama3", "default"):
        if kind == "yarn" and rs.get("original_max_position_embeddings"):
            n = float(rs["original_max_position_embeddings"])
        n *= float(rs["factor"])
    return int(n)


def plan(repo: str, ctx: int, users: int) -> dict[str, Any]:
    """Will this model serve `users` concurrent requests of `ctx` tokens on this machine?"""
    hw = hardware.probe()
    files = hub.repo_tree(repo)
    weights = sum(f["size"] for f in files if f["path"].endswith(".safetensors"))
    if not weights:
        weights = sum(f["size"] for f in files if f["path"].endswith((".bin", ".pt")))
    whole = _repo_config_file(repo)
    cfg = _text_config(whole)
    table = ngram_table_bytes(cfg, whole)
    layers = int(cfg.get("num_hidden_layers") or 0)
    heads = int(cfg.get("num_attention_heads") or 1)
    kv_heads = int(cfg.get("num_key_value_heads") or heads)
    head_dim = int(cfg.get("head_dim") or (int(cfg.get("hidden_size") or 4096) // max(1, heads)))
    kv_bpe = 1 if config.get("vllm_kv_fp8") else 2
    if cfg.get("kv_lora_rank"):
        per_tok = layers * (int(cfg["kv_lora_rank"]) + int(cfg.get("qk_rope_head_dim") or 64)) * kv_bpe
    else:
        per_tok = layers * kv_heads * head_dim * 2 * kv_bpe
    experts = int(cfg.get("n_routed_experts") or cfg.get("num_experts") or cfg.get("num_local_experts") or 0)
    notes = []
    code = remote_code(repo, whole)
    if code and not config.get("vllm_trust_remote_code"):
        notes.append(remote_code_message(repo, code))
    trained = trained_context(cfg)
    if trained and ctx > trained:
        notes.append(f"context set to {trained:,} tokens, the most this model supports ({ctx:,} asked)")
        ctx = trained

    report = hardware.vendor_report(hw)
    usable = [g for g, r in zip(hw.gpus, report) if r.get("vllm_ok")]
    managed = None
    try:
        managed = managed_status()
    except Exception:
        pass
    cpu_mode = bool(managed and managed.get("target") == "cpu") or (not usable and config.get("vllm_launcher") == "external")
    n_gpu = len(usable)
    tp = 1 << int(math.log2(n_gpu)) if n_gpu else 0       # tensor parallel must divide heads: use a power of two
    vram = sum(g.vram_total for g in usable[:tp]) if tp else 0
    util = float(config.get("vllm_gpu_util") or 0.9)
    act = int(1.5 * GB) * max(1, tp)
    usable_vram = vram * util - act
    kv_need_one = per_tok * ctx
    problems = []
    if cpu_mode:
        kv_gb = float(config.get("vllm_cpu_kv_gb") or 4)
        fits = weights + kv_gb * GB < hw.ram_total * 0.8
        if not fits:
            problems.append(f"the CPU build keeps the {weights / GB:.0f} GB model in RAM; this machine has "
                            f"{hw.ram_total / GB:.0f} GB")
        max_seqs = int(kv_gb * GB // kv_need_one) if kv_need_one else users
        return {"repo": repo, "weights": weights, "kv_per_token": per_tok, "experts": experts, "tp": 1, "vram": 0,
                "cpu_offload_gb": 0, "max_full_seqs": max_seqs, "ctx": ctx, "users": users, "ok": fits,
                "problems": notes + problems, "gpu_vendor": "cpu", "cpu": True, "trained_ctx": trained,
                "remote_code": code, "why": problems[0] if problems else ""}
    # A model with an n-gram table: vLLM pins it in system RAM unless told to keep it on the GPU. On a GPU that
    # shares the machine's memory (a big carve-out, little RAM left) the GPU is the place for it when it fits.
    table_on = ""
    on_gpu = weights
    if table and n_gpu:
        ram_ok = table + 4 * GB <= hw.ram_total * 0.6
        gpu_ok = weights + kv_need_one <= usable_vram
        unified = any(g.integrated for g in usable[:tp])
        table_on = ("gpu" if gpu_ok else "ram" if ram_ok else "") if unified else \
                   ("ram" if ram_ok else "gpu" if gpu_ok else "")
        if table_on == "ram":
            on_gpu = weights - table
            notes.append(f"the {table / GB:.0f} GB n-gram table stays in RAM (pinned), the other "
                         f"{on_gpu / GB:.0f} GB of weights go on the GPU")
        elif table_on == "gpu":
            notes.append(f"the {table / GB:.0f} GB n-gram table goes on the GPU with the rest of the weights "
                         f"(vLLM would pin it in RAM, and this machine has {hw.ram_total / GB:.0f} GB)")
        else:
            smaller = ("" if "fp8" in str(whole.get("quantization_config") or "").lower() else
                       " An FP8 build of this model is about half the size (look for the repo ending in -FP8).")
            problems.append(f"this model has a {table / GB:.0f} GB n-gram table that vLLM keeps whole in RAM or on "
                            f"the GPU: RAM is {hw.ram_total / GB:.0f} GB, and the GPU has "
                            f"{max(0, usable_vram) / GB:.0f} GB for {weights / GB:.0f} GB of weights with it."
                            f"{smaller} llama.cpp runs a GGUF of it in less.")
    offload = max(0, on_gpu + kv_need_one - usable_vram)
    offload_gb = math.ceil(offload / GB) if offload > 0 else 0
    kv_budget = max(0, usable_vram - (on_gpu - offload_gb * GB))
    max_seqs = int(kv_budget // kv_need_one) if kv_need_one else 0
    if table and n_gpu and not table_on:
        return {"repo": repo, "weights": weights, "kv_per_token": per_tok, "experts": experts, "tp": tp, "vram": vram,
                "cpu_offload_gb": 0, "max_full_seqs": 0, "ctx": ctx, "users": users, "ok": False,
                "problems": notes + problems, "gpu_vendor": usable[0].vendor, "trained_ctx": trained,
                "table": table, "table_on": "", "remote_code": code, "why": problems[0]}
    if not n_gpu:
        problems.append("no GPU that vLLM supports on this OS (vLLM needs NVIDIA CUDA, AMD ROCm on Linux, or Intel XPU on Linux)")
    if offload_gb and offload_gb > hw.ram_total * 0.7 / GB:
        problems.append(f"needs {offload_gb} GB of CPU offload but RAM is {hw.ram_total / GB:.0f} GB; "
                        "use the llama.cpp engine, which streams from SSD")
    if offload_gb:
        problems.append(f"{offload_gb} GB of weights are offloaded to RAM; vLLM moves them over PCIe every step, "
                        "so throughput drops sharply. llama.cpp is usually faster for models that do not fit in VRAM.")
    if max_seqs < users and n_gpu:
        problems.append(f"KV cache fits about {max_seqs} full-length request(s) at {ctx} tokens; "
                        f"lower the context or users ({users} asked)")
    return {
        "repo": repo, "weights": weights, "kv_per_token": per_tok, "experts": experts, "tp": tp,
        "vram": vram, "cpu_offload_gb": offload_gb, "max_full_seqs": max_seqs, "ctx": ctx, "users": users,
        "ok": bool(n_gpu) and (not offload_gb or offload_gb <= hw.ram_total * 0.7 / GB),
        "problems": notes + problems, "gpu_vendor": usable[0].vendor if usable else None, "trained_ctx": trained,
        "table": table, "table_on": table_on, "remote_code": code,
        "why": problems[0] if problems else "",   # what stops it when ok is False (the notes come before it)
        # Layers with a state per request (Mamba, linear attention) need a cache block each for every request
        # vLLM may run at once, and it refuses to start when its default (1024) is more than there are blocks
        "max_seqs": min(256, max(64, users * 8)) if _keeps_state(cfg) else 0,
        "parsers": list(PARSERS.get(str(whole.get("model_type") or cfg.get("model_type") or ""), ())),
    }


def serve_args(p: dict[str, Any], host: str, port: int, model: str) -> list[str]:
    args = ["--host", host, "--port", str(port), "--max-model-len", str(p["ctx"]),
            "--enable-prefix-caching", "--served-model-name", model]
    # 0: vLLM sizes the batch from the memory it has (it batches every request it can fit). The plan sets a limit
    # for models that keep state per request (see plan): vLLM's default of 1024 doesn't fit next to big weights
    seqs = int(config.get("vllm_max_seqs") or p.get("max_seqs") or 0)
    if seqs > 0:
        args += ["--max-num-seqs", str(seqs)]
    if not p.get("cpu"):
        args += ["--gpu-memory-utilization", str(config.get("vllm_gpu_util") or 0.9)]
    if p.get("tp", 1) > 1:
        args += ["--tensor-parallel-size", str(p["tp"])]
        if p.get("experts"):
            args += ["--enable-expert-parallel"]
    if p.get("cpu_offload_gb"):
        args += ["--cpu-offload-gb", str(p["cpu_offload_gb"])]
    if config.get("vllm_kv_fp8") and not p.get("cpu"):
        args += ["--kv-cache-dtype", "fp8"]
    if config.get("vllm_trust_remote_code"):
        args += ["--trust-remote-code"]
    extra = str(config.get("vllm_extra_args") or "").strip()
    if len(p.get("parsers") or ()) == 2:
        reasoning, tools = p["parsers"]
        if reasoning and "--reasoning-parser" not in extra:
            args += ["--reasoning-parser", reasoning]
        if tools and "--tool-call-parser" not in extra:
            args += ["--enable-auto-tool-choice", "--tool-call-parser", tools]
    if p.get("table_on") == "gpu" and "--engram-config" not in extra:
        args += ["--engram-config", '{"cpu_offload":false}']   # the n-gram table on the GPU, not pinned in RAM
    if extra:
        args += shlex.split(extra)
    return args


def build_command(launcher: str, model: str, port: int, p: dict[str, Any],
                  env: dict[str, str] | None = None) -> list[str]:
    """The command that starts vLLM. Secrets (HF_TOKEN, VLLM_API_KEY) travel in the environment, never here:
    for WSL and Docker only their names are passed (WSLENV / -e NAME)."""
    host = "0.0.0.0" if launcher == "docker" else "127.0.0.1"
    if launcher == "native":
        return ["vllm", "serve", model, *serve_args(p, host, port, model)]
    if launcher == "managed":
        place = Place()
        exe = managed_exe(place)
        if not place.wsl:
            return [exe, "serve", model, *serve_args(p, host, port, model)]
        # WSL2 forwards 127.0.0.1 to Windows, so vLLM listens on loopback only
        plain = {k: v for k, v in (env or {}).items() if k not in ("HF_TOKEN", "VLLM_API_KEY")}
        return place.cmd([exe, "serve", model, *serve_args(p, host, port, model)], plain or None)
    if launcher == "wsl":
        cmd = f"exec vllm serve {shlex.quote(model)} " + " ".join(shlex.quote(a) for a in serve_args(p, host, port, model))
        distro = config.get("vllm_wsl_distro")
        return ["wsl", *(["-d", distro] if distro else []), "--", "bash", "-lc", cmd]
    if launcher == "docker":
        vendor = "cpu" if p.get("cpu") else (p.get("gpu_vendor") or "nvidia")
        image = config.get("vllm_image") or DOCKER_IMAGES.get(vendor, DOCKER_IMAGES["nvidia"])
        if vendor == "nvidia":
            dev = ["--gpus", "all"]
        elif vendor == "amd":
            dev = ["--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video", "--group-add", "render",
                   "--security-opt", "seccomp=unconfined"]
        elif vendor == "intel":
            dev = ["--device", "/dev/dri", "--group-add", "render"]
        else:
            dev = []
        hf = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
        envs = [x for k in ("HF_TOKEN", "VLLM_API_KEY") if (env or {}).get(k) for x in ("-e", k)]
        return ["docker", "run", "--rm", "--name", CONTAINER, *dev, "--ipc=host", "-p", f"127.0.0.1:{port}:{port}",
                "-v", f"{hf}:/root/.cache/huggingface", *envs, image, model,
                *serve_args(p, host, port, model)]
    raise ValueError(f"unknown launcher {launcher}")


def run_env(launcher: str, base: dict[str, str], p: dict[str, Any]) -> dict[str, str]:
    """Environment for the vLLM process (the CPU build's OpenMP preload, secrets passed into WSL)."""
    env = dict(base)
    if launcher == "managed":
        place = Place()
        st = managed_status(place) or {}
        extra = target_env(place, st.get("target", "")) or {}
        env.update(extra)
        if place.wsl:
            names = [k for k in ("HF_TOKEN", "VLLM_API_KEY", *extra) if env.get(k)]
            env["WSLENV"] = ":".join([x for x in env.get("WSLENV", "").split(":") if x] + [f"{k}/u" for k in names])
    elif launcher == "wsl":
        names = [k for k in ("HF_TOKEN", "VLLM_API_KEY") if env.get(k)]
        env["WSLENV"] = ":".join([x for x in env.get("WSLENV", "").split(":") if x] + [f"{k}/u" for k in names])
    return env


def stop(launcher: str, port: int) -> None:
    if launcher == "docker":
        _run(["docker", "stop", "-t", "5", CONTAINER], 30)
    elif launcher in ("wsl", "managed") and sys.platform == "win32":
        distro = Place().distro if launcher == "managed" else config.get("vllm_wsl_distro")
        _run(["wsl", *(["-d", distro] if distro else []), "--", "pkill", "-f", f"vllm serve.*--port {port}"], 20)


def is_repo_id(s: str) -> bool:
    return bool(re.match(r"^[\w.-]+/[\w.-]+$", s))


# vLLM's start-up, in the words of its log (0.35): what Talos shows as the loading phase
PHASES = [
    (re.compile(r"(?i)downloading|fetching \d+ files"), "downloading weights from Hugging Face"),
    (re.compile(r"(?i)starting to load model|loading model weights|loading safetensors"), "loading weights"),
    (re.compile(r"(?i)model loading took|loading weights took"), "weights loaded"),
    (re.compile(r"(?i)memory profiling|profiling"), "measuring memory"),
    (re.compile(r"(?i)available kv cache memory|# (gpu|cpu) blocks|maximum concurrency"), "setting up the KV cache"),
    (re.compile(r"(?i)compil"), "compiling kernels"),
    (re.compile(r"(?i)capturing (cuda|hip)? ?graph|graph capturing"), "capturing GPU graphs"),
    (re.compile(r"(?i)application startup complete|uvicorn running|starting vllm api server"), "starting the server"),
]


def phase_of(line: str) -> str | None:
    for rx, label in PHASES:
        if rx.search(line):
            return label
    return None
