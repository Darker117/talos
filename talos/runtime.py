"""The running engine: plan -> launch -> watch -> calibrate -> warm the RAM tier."""

from __future__ import annotations

import atexit
import collections
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import backend, config, gguf, hardware, models, paths, planner, vllm_engine, loadopts
from .hardware import GB

OS_NAME = "Windows" if sys.platform == "win32" else "Linux" if sys.platform.startswith("linux") else "The system"

# Engine log lines that would hold what people typed or got back: request and response bodies, formatted
# prompts and token text, which llama.cpp prints at debug level and older vLLM at info level. Talos's logs
# keep how a request ran, never what it said.
PRIVATE_LINE = re.compile(r"request:\s+[\[{]|response:\s*[\[{]|formatted_chat|formatted prompt|prompt token\s+\d+\s*:|"
                          r"next token\s*:|\bprompt:\s*['\"]|prompt_token_ids|\"messages\"\s*:|\"prompt\"\s*:|"
                          r"\"content\"\s*:|\"input\"\s*:", re.I)
LOG_RECORD = re.compile(r"^(\d+\.\d+\.\d+\.\d+ [A-Z] |\(\w+ pid=|(INFO|WARNING|ERROR|DEBUG)\b|\$ |\[\w)")


class LogPrivacy:
    """Filters an engine's output so no prompt or answer reaches Talos's logs (in memory or on disk)."""

    def __init__(self) -> None:
        self.hiding = 0

    def filter(self, line: str) -> str | None:
        """The line to keep, a short note in place of a private one, or None to drop it."""
        if self.hiding and not LOG_RECORD.match(line) and self.hiding < 20000:
            self.hiding += 1
            return None                  # the rest of a multi-line prompt
        self.hiding = 0
        if PRIVATE_LINE.search(line):
            self.hiding = 1
            m = LOG_RECORD.match(line)
            return ((m.group(0).rstrip() + " ") if m else "") + "[a line with request or response text was left out of Talos's log]"
        return line


def _open_backend_log():
    """The engine's log on disk (llama.cpp or vLLM), appended to; one previous log is kept, ~20 MB each."""
    log_path = paths.logs_dir() / "backend.log"
    try:
        if log_path.stat().st_size > 20 * 1024 ** 2:
            log_path.replace(log_path.with_suffix(".log.1"))
    except OSError:
        pass
    # line-buffered: the log must survive Talos being killed mid-run
    return open(log_path, "a", encoding="utf-8", errors="replace", buffering=1)


OOM = re.compile(r"out of memory|failed to allocate|ErrorOutOfDeviceMemory|cudaMalloc failed|"
                 r"unable to allocate|bad_alloc|not enough memory|failed to load model|vk::.*OutOfDeviceMemory",
                 re.I)


# What went wrong, read from the backend log, so Talos can pick a fix (see Engine._repair).
DIAG = [
    # Linux: a system library the engine links against isn't installed (libgomp.so.1 on minimal installs)
    ("syslib", re.compile(r"error while loading shared libraries: (\S+?):", re.I)),
    # one GPU buffer bigger than the driver allows (AMD's Windows Vulkan driver: 2 GiB), e.g. the MoE cache
    ("buffer_limit", re.compile(r"exceeds device buffer size limit|failed to allocate buffer for MoE cache", re.I)),
    ("vision", re.compile(r"failed to load (?:the )?(?:multimodal|mmproj|vision)|clip_init: failed|"
                          r"failed to init(?:ialize)? (?:mtmd|multimodal|the vision)|"
                          r"mmproj.{0,60}(?:failed|error|not supported)|unknown projector type", re.I)),
    ("moe_cache", re.compile(r"MoE cache requires|moe[ _-]?cache.*(?:fail|error|unsupported|not supported)", re.I)),
    ("flag", re.compile(r"error: (?:invalid|unknown) argument:?\s*(\S+)|unrecognized (?:argument|option):?\s*'?(-[\w-]+)", re.I)),
    ("arch", re.compile(r"unknown model architecture|unknown architecture|unsupported model architecture|"
                        r"architecture .{0,40}not supported|unknown pre-tokenizer|unknown tokenizer", re.I)),
    ("corrupt", re.compile(r"not within the file bounds|failed to read (?:tensor|magic|header|key|the file)|"
                           r"invalid magic|unexpected(?:ly reached)? end of file|tensor data is not|file is truncated|"
                           r"GGUF.{0,30}(?:corrupt|invalid)", re.I)),
    ("gpu", re.compile(r"no usable GPU|ggml_vulkan: No devices|ErrorDeviceLost|ErrorIncompatibleDriver|"
                       r"ErrorInitializationFailed|hipError\w*|no kernel image is available|"
                       r"CUDA driver version is insufficient|ggml_cuda_init: failed|CUDA error|"
                       r"failed to initialize (?:CUDA|Vulkan|HIP)", re.I)),
    # llama.cpp tried to copy the host-side weights into RAM instead of memory-mapping them
    ("host_ram", re.compile(r"(?:failed|unable) to allocate CPU buffer", re.I)),
    ("oom", OOM),
]
# Windows exit codes: DLL missing / bad image / entry point missing -> the engine install is broken
DLL_EXIT = {0xC0000135, 0xC000007B, 0xC0000139, -1073741515, -1073741701, -1073741511}
NO_START = -9999   # Windows refused to run the engine program at all (missing, damaged, or blocked)
CRASH_EXIT = {0xC0000005, -1073741819, 0xC0000409, -1073740791, 0xC000001D, -1073741795}

LOAD_STEPS = [("engine", "Check the engine", 2), ("plan", "Plan memory", 3), ("start", "Start llama.cpp", 5),
              ("weights", "Load weights", 55), ("context", "Set up the KV cache", 15), ("warmup", "Warm up", 20)]


def diagnose(lines: list[str], exit_code: int | None, oom: bool) -> tuple[str, str]:
    """(kind, detail) for a failed start: the first matching pattern from the end of the log wins."""
    if exit_code == NO_START:
        return "dll", (lines[-1] if lines else "the engine program would not start")
    if exit_code is not None and exit_code in DLL_EXIT:
        return "dll", f"exit code {exit_code & 0xFFFFFFFF:#x}"
    tail = lines[-250:]
    for kind, rx in DIAG:
        for line in reversed(tail):
            m = rx.search(line)
            if m:
                if kind in ("flag", "syslib"):
                    return kind, next((g for g in m.groups() if g), "")
                return kind, line.strip()[:200]
    if oom:
        return "oom", ""
    if exit_code is not None and exit_code in CRASH_EXIT:
        return "crash", f"exit code {exit_code & 0xFFFFFFFF:#x}"
    return "unknown", next((x for x in reversed(tail) if " E " in x or "error" in x.lower()), "")[:200]


def _proc_bytes(proc: subprocess.Popen) -> int:
    """Bytes the backend has read or mapped in so far: drives the "Load weights" progress bar."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class IO(ctypes.Structure):
                _fields_ = [(n, ctypes.c_ulonglong) for n in ("ro", "wo", "oo", "rb", "wb", "ob")]

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + \
                           [(n, ctypes.c_size_t) for n in ("pws", "ws", "a", "b", "c", "d", "pf", "ppf")]
            h = int(proc._handle)  # type: ignore[attr-defined]
            io, pmc = IO(), PMC()
            pmc.cb = ctypes.sizeof(PMC)
            got_io = ctypes.windll.kernel32.GetProcessIoCounters(h, ctypes.byref(io))
            ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
            return max(io.rb if got_io else 0, pmc.ws)
        with open(f"/proc/{proc.pid}/io") as f:
            return int(next(x for x in f if x.startswith("rchar")).split()[1])
    except Exception:
        return 0


def hw_ssd() -> float:
    try:
        return max(0.3, hardware.probe().ssd_gbs)
    except Exception:
        return 2.0


def _without_flags(args: list[str], drop: set[str]) -> list[str]:
    """Remove flags (and their value) that this llama.cpp build rejected."""
    if not drop:
        return args
    out: list[str] = []
    skip = False
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        if a in drop:
            nxt = args[i + 1] if i + 1 < len(args) else ""
            skip = bool(nxt) and not nxt.startswith("-")
            continue
        out.append(a)
    return out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Job:
    """Windows job object so llama-server dies with Talos, even on a crash."""

    def __init__(self):
        self.handle = None
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.windll.kernel32
            self.handle = k32.CreateJobObjectW(None, None)

            class LIMIT(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class IO(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

            class EXT(ctypes.Structure):
                _fields_ = [("Basic", LIMIT), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                            ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                            ("PeakJobMemoryUsed", ctypes.c_size_t)]

            info = EXT()
            info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            k32.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info))
        except Exception:
            self.handle = None

    def add(self, proc: subprocess.Popen) -> None:
        if self.handle:
            try:
                import ctypes
                ctypes.windll.kernel32.AssignProcessToJobObject(self.handle, int(proc._handle))  # noqa: SLF001
            except Exception:
                pass
        elif sys.platform != "win32":
            # Linux/macOS have no job objects: Talos stops its engines on exit, and writes down what it
            # started so that a crashed Talos's leftovers are stopped the next time it starts (reap_orphans).
            self.procs.append(proc)
            self._save()

    procs: list[subprocess.Popen] = []

    def _save(self) -> None:
        self.procs[:] = [p for p in self.procs if p.poll() is None]
        try:
            _engines_file().write_text(json.dumps({"parent": os.getpid(), "pids": [p.pid for p in self.procs]}),
                                       encoding="utf-8")
        except OSError:
            pass

    def stop_all(self) -> None:
        for p in list(self.procs):
            if p.poll() is None:
                try:
                    p.terminate()
                    p.wait(8)
                except subprocess.TimeoutExpired:
                    p.kill()
                except OSError:
                    pass
        self.procs.clear()
        try:
            _engines_file().unlink()
        except OSError:
            pass


def _engines_file() -> Path:
    return paths.app_dir() / "engines.json"


def reap_orphans() -> list[int]:
    """Linux/macOS: stop llama-server or vLLM processes a previous Talos started and left behind when it
    crashed or was killed (on Windows the job object does this). Returns the pids that were stopped."""
    if sys.platform == "win32":
        return []
    try:
        rec = json.loads(_engines_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    parent = int(rec.get("parent") or 0)
    if parent and parent != os.getpid() and Path(f"/proc/{parent}").exists():
        cmd = Path(f"/proc/{parent}/cmdline").read_bytes().replace(b"\0", b" ") if Path(f"/proc/{parent}/cmdline").exists() else b""
        if b"talos" in cmd.lower():
            return []  # that Talos is still running: its engines are its own business
    stopped = []
    for pid in rec.get("pids") or []:
        try:
            cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").lower()
        except OSError:
            continue
        if b"llama-server" in cmd or b"vllm" in cmd:
            try:
                os.kill(int(pid), signal.SIGTERM)
                stopped.append(int(pid))
            except OSError:
                pass
    try:
        _engines_file().unlink()
    except OSError:
        pass
    return stopped


_JOB = _Job()
if sys.platform != "win32":
    atexit.register(_JOB.stop_all)


def exit_cleanly_on_signals() -> None:
    """Linux/macOS: `kill`, a closed terminal or a logout (SIGTERM, SIGHUP) end Talos the normal way, so the
    engines it started stop with it. Python's default for those signals skips the exit handlers."""
    if sys.platform == "win32" or threading.current_thread() is not threading.main_thread():
        return

    def _bye(signum, _frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            if signal.getsignal(sig) in (signal.SIG_DFL, None):
                signal.signal(sig, _bye)
        except (OSError, ValueError):
            pass


exit_cleanly_on_signals()


def _calibration_file() -> Path:
    return paths.app_dir() / "calibration.json"


def load_calibration() -> dict[str, Any]:
    try:
        return json.loads(_calibration_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_calibration(key: str, data: dict[str, Any]) -> None:
    cur = load_calibration()
    cur[key] = data
    _calibration_file().write_text(json.dumps(cur, indent=1), encoding="utf-8")


def model_alias(model: dict[str, Any]) -> str:
    """Name the API reports for the model: the file stem, never the local path."""
    stem = Path(model.get("path", "model")).name
    stem = re.sub(r"-\d{5}-of-\d{5}\.gguf$|\.gguf$", "", stem, flags=re.I)
    return stem or "model"


def backend_extras(caps: set[str], model: dict[str, Any]) -> list[str]:
    """Flags Talos adds to every llama-server launch, when this build supports them."""
    extra: list[str] = []
    if "--alias" in caps:
        extra += ["--alias", model_alias(model)]
    if "--fit" in caps:
        extra += ["--fit", "off"]          # Talos places every tensor itself
    if "-lv" in caps:
        extra += ["-lv", "4"]              # buffer sizes are logged at level 4 (used for calibration)
    return extra


VISION_BUFFER = 1 * GB  # image encoder compute buffers on top of the projector weights


def vision_projector(model: dict[str, Any], overrides: dict[str, Any] | None = None) -> str | None:
    """The mmproj file to load with this model, or None (setting off, none found, or turned off by a repair)."""
    mm = model.get("mmproj")
    want = (overrides or {}).get("vision")
    if not mm or not (config.get("vision") if want is None else want):
        return None
    return mm if Path(mm).exists() else None


def gtt_warning(plan: planner.Plan, hw: hardware.Hardware, mmproj_bytes: int = 0) -> str:
    """Linux, AMD iGPU without a big carve-out (Ryzen AI Max set to 512 MB in the BIOS, say): the GPU reaches
    RAM through GTT, which the kernel caps (by default at about half of RAM). Say how to raise it when this
    load wants more GPU memory than the cap and the machine has the RAM for it."""
    if not sys.platform.startswith("linux") or not plan.ngl:
        return ""
    g = next((x for x in hw.gpus if x.integrated and x.vendor == "amd" and x.gtt and x.dedicated < 2 * GB), None)
    if not g:
        return ""
    gpu = plan.tiers.get("vram", 0) + plan.kv_bytes + plan.compute_bytes + mmproj_bytes
    room = max(0, hw.ram_total - 8 * GB)
    if g.gtt >= room * 0.9 or plan.tiers.get("ram", 0) + plan.tiers.get("ssd", 0) < 2 * GB and gpu < g.gtt:
        return ""
    gib = int(room // GB)
    return (f"Linux lets the {g.name} use {g.gtt / GB:.0f} GB of RAM; this machine could give it about {gib} GB, "
            f"which keeps more of the model on the GPU. To raise it, add the kernel options "
            f"ttm.pages_limit={gib * 262144} amdgpu.gttsize={gib * 1024} (in GRUB_CMDLINE_LINUX_DEFAULT, then "
            f"sudo update-grub and restart), or set a larger UMA frame buffer in the BIOS.")


def commit_warning(plan: planner.Plan, hw: hardware.Hardware, mmproj_bytes: int = 0) -> str:
    """A plain-words warning when Windows' commit limit (RAM + page file) is too small for this load, or "".

    On an AMD iGPU (Ryzen AI Max and the like) the GPU memory llama.cpp reserves is charged against the
    commit limit even though it sits in the GPU's own share of memory. Windows grows a system-managed page
    file by itself, but a load can fail at the moment it has to."""
    if sys.platform != "win32" or not plan.ngl or not any(g.integrated for g in hw.gpus):
        return ""
    limit, avail = hardware.commit()
    if not limit:
        return ""
    gpu = plan.tiers.get("vram", 0) + plan.kv_bytes + plan.compute_bytes + mmproj_bytes
    if avail >= gpu + 4 * GB:
        return ""
    page = max(0, limit - hw.ram_total)
    want = int(-(-(page + gpu + 8 * GB - avail) // (16 * GB)) * 16)  # GB, rounded up to 16
    return (f"Windows' memory limit (RAM + page file) has {avail / GB:.0f} GB free, and on this chip the "
            f"{gpu / GB:.0f} GB Talos puts on the GPU counts against it. Windows may grow the page file in time; "
            f"for a dependable load, set it to at least {want} GB: Settings > System > About > Advanced system "
            f"settings > Performance > Advanced > Virtual memory.")


def plan_options(overrides: dict[str, Any] | None = None, model_path: str | None = None) -> planner.PlanOptions:
    cfg = config.load()
    o = overrides or {}
    opts = planner.PlanOptions(
        ctx=int(o.get("ctx") or cfg["ctx"]),
        kv_type=str(o.get("kv_type") or cfg["kv_type"]),
        gpu_reserve_gb=float(o.get("gpu_reserve_gb", cfg["gpu_reserve_gb"])),
        ram_reserve_gb=float(o.get("ram_reserve_gb", cfg["ram_reserve_gb"]) or 0),
        threads=int(o.get("threads", cfg["threads"]) or 0),
        mlock=str(o.get("mlock", cfg["mlock"])),
        use_gpu=bool(o.get("use_gpu", True)),
        users=max(1, int(o.get("users") or cfg["users"] or 1)),
        moe_cache=str(o.get("moe_cache") or cfg.get("moe_cache") or "auto"),
        load_mode=str(o.get("load_mode") or ""),
    )
    # LM Studio-style settings (from the model's saved settings or this one load)
    for key, cast in (("gpu_layers", int), ("cpu_moe_layers", int), ("batch", int), ("ubatch", int),
                      ("threads_batch", int), ("experts_used", int), ("seed", int), ("main_gpu", int),
                      ("rope_freq_base", float), ("rope_freq_scale", float)):
        if o.get(key) is not None:
            setattr(opts, key, cast(o[key]))
    for key in ("kv_type_v", "flash_attn", "rope_scaling", "kv_unified", "split_mode", "mmap", "reasoning"):
        if o.get(key):
            setattr(opts, key, str(o[key]))
    if o.get("kv_offload") is not None:
        opts.kv_offload = bool(o["kv_offload"])
    if o.get("swa_full") is not None:
        opts.swa_full = bool(o["swa_full"])
    b = backend.active()
    if b:
        try:
            caps, _ = backend.capabilities(b["exe"])
            opts.backend = b["variant"]
            opts.moe_cache_ok = "--moe-cache-mib" in caps and backend.sees_gpu(b["exe"])
        except Exception:
            pass
    # Vulkan drivers cap a single GPU buffer (AMD on Windows: 2 GiB), which limits the MoE cache
    opts.gpu_max_buffer = int(o.get("gpu_max_buffer") or
                              (hardware.vulkan_buffer_limit() if "vulkan" in opts.backend.lower() else 0) or 0)
    if model_path:
        cal = load_calibration().get(model_path) or {}
        opts.kv_bytes_per_token = float(cal.get("kv_bytes_per_token_f16") or 0)
        opts.compute_bytes = int(cal.get("compute_bytes") or 0)
    return opts


class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.state = "idle"            # idle | loading | ready | error | stopping
        self.model: dict[str, Any] | None = None
        self.plan: planner.Plan | None = None
        self.args: list[str] = []
        self.exe: str | None = None
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.logs: collections.deque[str] = collections.deque(maxlen=4000)
        self._upload_at = 0.0           # when llama.cpp finished reserving memory and began copying weights
        self.commit_warn = ""           # page file too small for this load (Windows, AMD iGPU)
        self.events: collections.deque[dict[str, Any]] = collections.deque(maxlen=200)
        self.error: str | None = None
        self.phase = ""
        self.loaded_at: float | None = None
        self.load_started: float | None = None
        self.attempt = 0
        self.buffers: dict[str, float] = {}
        self.stats: dict[str, Any] = {"tok_s": None, "prompt_tok_s": None, "ctx_used": 0, "draft_accept": None}
        self.warm: dict[str, Any] = {"active": False, "done": 0, "total": 0}
        self.steps: list[dict[str, Any]] = []
        self.fixes: list[str] = []
        self.vision = False
        self.moe_cache: dict[str, Any] | None = None
        self.exit_code: int | None = None
        self.kind = "llamacpp"         # llamacpp | vllm
        self.launcher: str | None = None
        self.upstream: tuple[str, int] | None = None
        # random per-launch key: llama-server allows any CORS origin, so without it any web page
        # could find its port and use it directly. Only Talos's proxy knows the key.
        self.backend_key: str | None = None
        self.served_name: str | None = None
        self.vplan: dict[str, Any] | None = None
        self._gen = 0
        atexit.register(self.unload)

    # ----------------------------------------------------------------- events
    def event(self, kind: str, text: str) -> None:
        self.events.append({"t": time.time(), "kind": kind, "text": text})
        for hook in EVENT_HOOKS:  # desktop notifications on Linux
            try:
                hook(kind, text)
            except Exception:
                pass

    # ----------------------------------------------------------------- load steps
    def _steps_reset(self) -> None:
        self.steps = [{"id": i, "label": label, "state": "pending", "detail": "", "progress": None, "w": w}
                      for i, label, w in LOAD_STEPS]
        self.fixes = []

    def _step(self, sid: str, state: str | None = None, detail: str | None = None,
              progress: float | None = None) -> None:
        with self.lock:
            for i, st in enumerate(self.steps):
                if st["id"] != sid:
                    continue
                if state == "active":
                    for prev in self.steps[:i]:  # everything before an active step is finished
                        if prev["state"] in ("pending", "active"):
                            prev["state"], prev["progress"] = "done", None
                            m = re.match(r"[\d.]+ / ([\d.]+ GB)$", prev.get("detail") or "")
                            if m:   # weights: done means all of it (page-cache hits never show as reads)
                                prev["detail"] = m.group(1)
                    st.setdefault("t0", time.time())
                if state in ("done", "error", "skipped"):
                    st["t1"] = time.time()
                    st["progress"] = None
                if state:
                    st["state"] = state
                if detail is not None:
                    st["detail"] = detail
                if progress is not None:
                    st["progress"] = round(max(0.0, min(1.0, progress)), 3)
                return

    def _fix(self, text: str) -> None:
        """Record a repair: shown as its own line in the step list and in the event feed."""
        with self.lock:
            self.fixes.append(text)
            at = next((i for i, st in enumerate(self.steps) if st["state"] != "done" and st.get("kind") != "fix"),
                      len(self.steps))
            self.steps.insert(at, {"id": f"fix{len(self.fixes)}", "label": text, "state": "done", "kind": "fix",
                                   "detail": "", "progress": None, "w": 0})
            for st in self.steps[at + 1:]:
                if st.get("kind") != "fix" and st["id"] not in ("engine", "plan"):
                    st.update({"state": "pending", "progress": None, "detail": ""})
                    st.pop("t0", None)
                    st.pop("t1", None)
        self.event("repair", text)

    def _progress(self) -> float:
        tot = done = 0.0
        for st in self.steps:
            tot += st["w"]
            if st["state"] in ("done", "skipped"):
                done += st["w"]
            elif st["state"] == "active":
                done += st["w"] * (st["progress"] or 0.0)
        return round(done / tot, 3) if tot else 0.0

    # ----------------------------------------------------------------- public
    def status(self) -> dict[str, Any]:
        with self.lock:
            p = self.plan.to_dict() if self.plan else None
            return {
                "kind": self.kind, "launcher": self.launcher, "vllm_plan": self.vplan,
                "served_name": self.served_name,
                "state": self.state, "phase": self.phase, "error": self.error,
                "model": self.model, "plan": p, "args": self.args, "exe": self.exe,
                "attempt": self.attempt, "loaded_at": self.loaded_at, "load_started": self.load_started,
                "stats": dict(self.stats), "warm": dict(self.warm), "buffers": dict(self.buffers),
                "events": list(self.events)[-40:],
                "steps": [{k: v for k, v in st.items() if k != "w"} for st in self.steps],
                "progress": self._progress() if self.state == "loading" else (1.0 if self.state == "ready" else 0.0),
                "fixes": list(self.fixes), "moe_cache": self.moe_cache, "vision": self.vision,
                "mmproj": (self.model or {}).get("mmproj"),
            }

    def make_plan(self, model: dict[str, Any], overrides: dict[str, Any] | None = None,
                  gpu_scale: float = 1.0) -> tuple[planner.Plan, gguf.ModelInfo]:
        mi = gguf.read_local(model["path"])
        hw = backend.probe_hardware()
        opts = plan_options(overrides, model["path"])
        opts.gpu_scale = gpu_scale
        mm = vision_projector(model, overrides)
        if mm:
            opts.gpu_reserve_gb += (Path(mm).stat().st_size + VISION_BUFFER) / GB
        return planner.plan(mi, hw, opts, model_id=model["id"]), mi

    def load(self, model_id: str, overrides: dict[str, Any] | None = None, use_saved: bool = True) -> None:
        model = models.find(model_id)
        if not model:
            raise ValueError(f"model {model_id!r} is not installed")
        if not model["complete"]:
            raise ValueError("this model is still downloading")
        if model.get("engine") == "vllm":   # safetensors from the Hugging Face cache: vLLM serves those
            o = overrides or {}
            return self.load_vllm(model["repo"], {k: o[k] for k in ("ctx", "users") if o.get(k)})
        b = backend.active()
        if not b:
            raise RuntimeError("no llama.cpp backend installed; open Settings > Backend to install one")
        self.unload()
        # the model's saved settings, then this load's (the settings form sends the whole set itself)
        overrides = loadopts.merged(model["id"] if use_saved else "", overrides)
        with self.lock:
            self._gen += 1
            gen = self._gen
            self.kind, self.launcher, self.vplan, self.served_name = "llamacpp", None, None, None
            self.state, self.model, self.error, self.exe = "loading", model, None, b["exe"]
            self.phase, self.load_started, self.loaded_at = "planning", time.time(), None
            self.stats = {"tok_s": None, "prompt_tok_s": None, "ctx_used": 0, "draft_accept": None}
            self.buffers = {}
            self.moe_cache = None
            self.vision = False
            self._steps_reset()
        config.update({"last_model": model["id"]})
        threading.Thread(target=self._load_guard, args=(gen, model, overrides or {}, b["exe"]),
                         daemon=True, name="talos-load").start()

    def unload(self) -> None:
        with self.lock:
            self._gen += 1
            proc, self.proc = self.proc, None
            launcher, port = self.launcher, self.port
            if self.state != "idle":
                self.state, self.phase = "stopping", "stopping"
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if self.kind == "vllm" and launcher in ("docker", "wsl") and port:
            vllm_engine.stop(launcher, port)
        with self.lock:
            self.state, self.phase, self.port, self.plan, self.upstream = "idle", "", None, None, None
            self.args, self.model, self.warm = [], None, {"active": False, "done": 0, "total": 0}

    # ----------------------------------------------------------------- vLLM
    def load_vllm(self, model: str, overrides: dict[str, Any] | None = None) -> None:
        """Serve a Hugging Face repo (safetensors) or local folder with vLLM."""
        o = overrides or {}
        info = vllm_engine.detect()
        launcher = o.get("launcher") or info["launcher"]
        if not launcher:
            if sys.platform == "win32":
                hint = ("Set it up from Settings > Serving > Set up vLLM (it installs into WSL2), start Docker "
                        "Desktop, or set an external vLLM URL.")
            else:
                hint = "Set it up from Settings > Serving > Set up vLLM, or set an external vLLM URL."
            raise RuntimeError("vLLM isn't set up yet. " + hint)
        if launcher != "external" and not vllm_engine.is_repo_id(model) and not Path(model).exists():
            raise ValueError("give a Hugging Face repo id (owner/name) or a local model folder")
        self.unload()
        ctx = int(o.get("ctx") or config.get("ctx"))
        users = max(1, int(o.get("users") or config.get("users") or 1))
        with self.lock:
            self._gen += 1
            gen = self._gen
            self.kind, self.launcher, self.served_name = "vllm", launcher, model
            self.state, self.error, self.phase = "loading", None, "planning"
            self.model = {"id": model, "name": model.rsplit("/", 1)[-1], "repo": model, "engine": "vllm"}
            self.load_started, self.loaded_at = time.time(), None
            self.stats = {"tok_s": None, "prompt_tok_s": None, "ctx_used": 0, "draft_accept": None}
            self.backend_key = None
        threading.Thread(target=self._vllm_worker, args=(gen, model, ctx, users, launcher),
                         daemon=True, name="talos-vllm").start()

    def _vllm_worker(self, gen: int, model: str, ctx: int, users: int, launcher: str) -> None:
        try:
            self._vllm_run(gen, model, ctx, users, launcher)
        except Exception as e:  # never leave the window on "loading"
            self._fail(gen, f"vLLM couldn't start: {type(e).__name__}: {e}")

    def _vllm_run(self, gen: int, model: str, ctx: int, users: int, launcher: str, retried: bool = False,
                  seqs: int = 0) -> None:
        if launcher == "external":
            url = (config.get("vllm_url") or "").rstrip("/")
            parsed = re.match(r"^https?://([^/:]+)(?::(\d+))?", url)
            if not parsed:
                return self._fail(gen, "set a valid external vLLM URL in Settings")
            host, port = parsed.group(1), int(parsed.group(2) or 80)
            with self.lock:
                self.upstream, self.port = (host, port), port
            try:
                with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as r:
                    names = [m["id"] for m in json.loads(r.read()).get("data", [])]
                if names:
                    self.served_name = names[0] if model not in names else model
                    self.model = {"id": self.served_name, "name": self.served_name, "repo": "", "engine": "vllm"}
            except Exception as e:
                return self._fail(gen, f"external vLLM server not reachable: {e}")
            with self.lock:
                self.state, self.phase, self.loaded_at = "ready", "ready", time.time()
            self.event("ready", f"connected to vLLM at {url}")
            return
        try:
            vp = vllm_engine.plan(model, ctx, users) if vllm_engine.is_repo_id(model) else \
                {"ctx": ctx, "users": users, "tp": 1, "cpu_offload_gb": 0, "problems": [], "ok": True}
        except Exception as e:
            return self._fail(gen, f"could not plan {model}: {e}")
        if launcher == "managed":
            st = vllm_engine.managed_status() or {}
            if st.get("target") == "cpu":
                vp["cpu"] = True
        if seqs:
            vp["max_seqs"] = seqs      # a repair: the most requests the cache holds, as vLLM worked it out
        self.vplan = vp
        self.commit_warn = ""
        if sys.platform == "win32" and (launcher == "wsl" or (launcher == "managed" and vllm_engine.Place().wsl)):
            self.commit_warn = vllm_engine.wsl_commit_warning(vp)
            if self.commit_warn:
                vp.setdefault("problems", []).append(self.commit_warn)
        for p in vp.get("problems", []):
            self.event("plan", p)
        if not vp.get("ok", True):
            return self._fail(gen, vp.get("why") or (vp["problems"][0] if vp.get("problems") else
                                                     "this model does not fit for vLLM"))
        if vp.get("remote_code") and not config.get("vllm_trust_remote_code") and \
                "--trust-remote-code" not in str(config.get("vllm_extra_args") or ""):
            # vLLM would get as far as the tokenizer and stop with an error that doesn't name the cause
            return self._fail(gen, vllm_engine.remote_code_message(model, vp["remote_code"]))
        port = _free_port()
        key = secrets.token_urlsafe(24)   # only Talos can reach the vLLM it started (it may listen beyond loopback)
        env = dict(os.environ, VLLM_API_KEY=key)
        if config.get("hf_token"):
            env["HF_TOKEN"] = config.get("hf_token")
        env = vllm_engine.run_env(launcher, env, vp)
        cmd = vllm_engine.build_command(launcher, model, port, vp, env)
        self.logs.append("$ " + subprocess.list2cmdline(cmd))
        with self.lock:
            if gen != self._gen:
                return
            self.args, self.port, self.upstream, self.backend_key = cmd, port, ("127.0.0.1", port), key
            self.phase = "starting vLLM (the first start downloads the weights)"
        try:
            log_file = _open_backend_log()   # vLLM's output too: a failed start can be read after Talos closes
            log_file.write(f"$ {subprocess.list2cmdline(cmd)}\n")
        except OSError:
            log_file = None
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    creationflags=hardware.NO_WINDOW, text=True, encoding="utf-8", errors="replace",
                                    bufsize=1, env=env)
        except OSError as e:
            if log_file:
                log_file.close()
            return self._fail(gen, f"{OS_NAME} could not start vLLM ({cmd[0]}): {e.strerror or e}")
        _JOB.add(proc)
        with self.lock:
            self.proc = proc

        def reader() -> None:
            priv = LogPrivacy()
            for line in proc.stdout:  # type: ignore[union-attr]
                line = priv.filter(line.rstrip())
                if line is None:
                    continue
                self.logs.append(line)
                if log_file:
                    try:
                        log_file.write(line + "\n")
                    except (OSError, ValueError):
                        pass
                ph = vllm_engine.phase_of(line)
                if ph and gen == self._gen and self.state == "loading":
                    self.phase = ph
            if log_file:
                log_file.close()

        threading.Thread(target=reader, daemon=True).start()
        while gen == self._gen:
            if proc.poll() is not None:
                time.sleep(0.3)   # the reader thread catches up with the last lines
                m = re.search(r"derived max_model_len \((?:\w+=)?(\d+)", "\n".join(list(self.logs)[-80:]))
                if m and not retried and int(m.group(1)) < vp["ctx"]:
                    fixed = (f"this model supports at most {int(m.group(1)):,} tokens of context, so Talos started "
                             f"vLLM again with that")
                    self.event("repair", fixed)
                    self.fixes.append(fixed)
                    return self._vllm_run(gen, model, int(m.group(1)), users, launcher, retried=True, seqs=seqs)
                m = re.search(r"lower max_num_seqs to at most (\d+)", "\n".join(list(self.logs)[-80:]))
                if m and not seqs and int(m.group(1)) > 0:
                    fixed = (f"the memory left after the weights holds {int(m.group(1)):,} requests at once, fewer "
                             f"than vLLM's default, so Talos started vLLM again with that limit")
                    self.event("repair", fixed)
                    self.fixes.append(fixed)
                    return self._vllm_run(gen, model, vp["ctx"], users, launcher, retried=retried, seqs=int(m.group(1)))
                return self._fail(gen, self._vllm_failure(proc.returncode))
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(1)
        else:
            return
        with self.lock:
            self.state, self.phase, self.loaded_at = "ready", "ready", time.time()
        seqs = int(config.get("vllm_max_seqs") or vp.get("max_seqs") or 0)
        self.event("ready", f"vLLM serving {model} · {vp['ctx']:,}-token context · "
                            + (f"up to {seqs} requests at once" if seqs else "batches every request that fits"))

    def _vllm_failure(self, code: int | None) -> str:
        tail = [l for l in list(self.logs)[-60:] if l.strip()]
        text = "\n".join(tail)
        why = ""
        lib = backend.MISSING_LIB.search("\n".join(self.logs))
        if re.search(r"ERROR_NETNAME_DELETED|network name is no longer available|Wsl/Service/", text):
            why = ("Windows shut down WSL's virtual machine while vLLM was starting. That happens when Windows runs out "
                   "of memory (RAM + page file). " + (self.commit_warn or "Close other apps or make the page file bigger, then try again."))
        elif re.search(r"InvalidCxxCompiler|No working C\+\+ compiler", text):
            why = vllm_engine.missing_lib_message("g++").replace(
                "a system library", "a C++ compiler (vLLM builds its CPU kernels when it starts), which")
        elif lib:
            why = vllm_engine.missing_lib_message(lib.group(1)) if self.launcher == "managed" else \
                f"vLLM needs {lib.group(1)}, a system library that isn't installed: {backend.install_hint([lib.group(1)]) or 'install it'}."
        elif re.search(r"(?i)out of memory|OutOfMemoryError|CUDA error: out of memory|HIP out of memory", text):
            why = ("The GPU ran out of memory. Lower the context length or concurrent users, turn on the FP8 KV "
                   "cache, or use the llama.cpp engine for models bigger than the GPU.")
        elif re.search(r"(?i)No available memory for the cache blocks|max_model_len.*(larger|greater) than", text):
            why = "The model fits, but not with this context length: lower it (Settings > Context) and try again."
        elif re.search(r"(?i)401|403|gated repo|access to model .* is restricted", text):
            why = "Hugging Face refused the download: this model is gated. Accept its license on huggingface.co and add your HF token in Settings."
        elif re.search(r"(?i)does not recognize this architecture|Transformers is out of date|"
                       r"cannot find model module|model architectures? .* (is|are) not supported", text):
            # the model came out after this vLLM (its Transformers doesn't know the architecture yet)
            why = vllm_engine.too_old_message(self.launcher)
        elif re.search(r"(?i)not supported|unsupported .*architecture|is not a supported", text):
            why = "This vLLM can't run this model's architecture; update vLLM (Set up vLLM again) or use llama.cpp."
        elif re.search(r"(?i)trust_remote_code|trust-remote-code|Couldn't instantiate the backend tokenizer", text):
            why = vllm_engine.remote_code_message(str((self.model or {}).get("repo") or self.served_name or "this model"))
        elif re.search(r"(?i)address already in use", text):
            why = "The port was taken; try again."
        last = "\n".join(tail[-8:])
        return (f"vLLM stopped while starting (exit code {code}). {why}\n{last}").strip()

    # ----------------------------------------------------------------- worker
    def _load_guard(self, gen: int, model: dict[str, Any], overrides: dict[str, Any], exe: str) -> None:
        """Never leave the UI stuck on "loading": anything unexpected ends the load with a clear message."""
        try:
            self._load_worker(gen, model, overrides, exe)
        except Exception as e:
            import traceback
            self.logs.append(traceback.format_exc().rstrip().splitlines()[-1])
            for st in self.steps:
                if st["state"] == "active":
                    st["state"] = "error"
            self._fail(gen, f"Couldn't load {model.get('name', 'the model')}: Talos hit an unexpected problem "
                            f"({type(e).__name__}: {e}). Type /doctor to check and fix the setup, then try again.")

    def _load_worker(self, gen: int, model: dict[str, Any], overrides: dict[str, Any], exe: str) -> None:
        """Plan, launch, and when the start fails: read the log, fix what it says, try again."""
        overrides = dict(overrides)
        scale = 1.0
        tried: set[str] = set()        # one-shot fixes already applied
        drop: set[str] = set()         # flags this build rejected
        bad_exes: set[str] = set()
        ooms = 0
        last = ("", "")
        for attempt in range(8):
            if gen != self._gen:
                return
            self.attempt = attempt
            b = next((c for c in backend.candidates() if c["exe"] == exe), None) or {"variant": "?", "version": ""}
            gpus = backend.devices(exe)
            gpu_txt = ", ".join(d["desc"] for d in gpus if not d["name"].upper().startswith("CPU")) or "CPU"
            self._step("engine", "active", f"llama.cpp {b['variant']} {b['version']} · {gpu_txt}")
            for n in backend.NOTES[-3:]:
                if n["t"] > (self.load_started or 0) - 5 and n["text"] not in self.fixes:  # notes from this load only
                    self._fix(n["text"])
            try:
                caps, help_text = backend.capabilities(exe)
            except (OSError, subprocess.SubprocessError) as e:  # the engine program itself won't run
                self.logs.append(f"{OS_NAME} could not start {Path(exe).name}: {getattr(e, 'strerror', None) or e}")
                self.exit_code = NO_START
                self._step("engine", "error", f"{OS_NAME} could not start this engine program")
                last = diagnose(list(self.logs), self.exit_code, False)
                fix = self._repair(last[0], last[1], exe, overrides, tried, drop, bad_exes, ooms)
                if fix is None:
                    break
                text, exe, _ = fix
                self._fix(text)
                continue
            self._step("plan", "active", "reading the model header")
            try:
                plan, mi = self.make_plan(model, overrides, gpu_scale=scale)
            except Exception as e:
                self._step("plan", "error", str(e))
                return self._fail(gen, f"could not read the model: {e}")
            drafter_arch = None
            spec = overrides.get("speculative")
            drafter = model.get("drafter") if (config.get("speculative") if spec is None else spec) else None
            if drafter:
                try:
                    drafter_arch = gguf.read_local(drafter).arch
                except Exception:
                    drafter = None
            port = _free_port()
            mm = vision_projector(model, overrides) if "--mmproj" in caps else None
            args = planner.build_args(plan, model["path"], caps, port, help_text, drafter=drafter,
                                      drafter_arch=drafter_arch, ple=None, mmproj=mm)
            with self.lock:
                self.vision = bool(mm)
            args += backend_extras(caps, model)
            args = _without_flags(args, drop)
            with self.lock:
                if gen != self._gen:
                    return
                self.plan, self.args, self.port, self.upstream = plan, args, port, ("127.0.0.1", port)
                self.exe = exe
                self.phase = f"starting backend (attempt {attempt + 1})" if attempt else "starting backend"
            t = plan.tiers
            where = f"VRAM {t['vram'] / GB:.1f} GB"
            if plan.moe_cache_mib:
                where += f" (MoE cache {plan.moe_cache_mib / 1024:.1f} GB)"
            if t["ram"]:
                where += f" · RAM {t['ram'] / GB:.1f} GB"
            if t["ssd"]:
                where += f" · SSD {t['ssd'] / GB:.1f} GB"
            self._step("plan", "done", f"{plan.verdict} · {where} · ~{plan.estimate['tok_s']} tok/s")
            if attempt == 0:
                hw_now, mm_bytes = backend.probe_hardware(), Path(mm).stat().st_size if mm else 0
                cw = commit_warning(plan, hw_now, mm_bytes) or gtt_warning(plan, hw_now, mm_bytes)
                if cw:
                    plan.warnings.append(cw)
                    self.commit_warn = cw
                    self.event("warn", cw)
            self.event("plan", f"{plan.verdict} · {plan.strategy} · VRAM {t['vram'] / GB:.1f}G · RAM {t['ram'] / GB:.1f}G · "
                               f"SSD {t['ssd'] / GB:.1f}G · sparse {t['sparse'] / GB:.1f}G · "
                               f"~{plan.estimate['tok_s']} tok/s")
            self._step("start", "active", f"port {port}")
            ok, oom = self._launch(gen, exe, args, plan)
            if ok:
                return self._ready(gen, model, plan)
            if gen != self._gen:
                return
            kind, detail = diagnose(list(self.logs), self.exit_code, oom)
            last = (kind, detail)
            fix = self._repair(kind, detail, exe, overrides, tried, drop, bad_exes, ooms)
            if fix is None:
                break
            text, exe, scale_mul = fix
            if kind in ("oom", "host_ram"):
                ooms += 1
            scale *= scale_mul
            self._fix(text)
        for st in self.steps:
            if st["state"] == "active":
                st["state"] = "error"
        kind, detail = last
        why = {
            "oom": "it does not fit in memory even after Talos shrank the GPU share, context and KV cache. "
                   "Pick a smaller quant, or close other apps using the GPU.",
            "host_ram": "it does not fit in RAM even memory-mapped. Pick a smaller quant, or close other apps.",
            "buffer_limit": "the GPU driver refused the memory layout even after Talos shrank the MoE cache and "
                            "turned it off. Try the CUDA or ROCm engine in the GPU panel (F5) if your card has one.",
            "arch": "this llama.cpp build does not know the model's architecture, and no newer build fixed it.",
            "corrupt": "the model file is damaged. Delete it in Models and download it again.",
            "gpu": "no GPU engine could start on this PC. Update the graphics driver, then try again.",
            "dll": "the engine's files are broken. Reinstall Talos, or install a backend from the GPU panel (F5).",
        }.get(kind, "the engine stopped while loading.")
        if kind in ("oom", "host_ram", "buffer_limit") and self.commit_warn:
            why += " " + self.commit_warn
        if kind == "syslib":
            hint = backend.install_hint([detail])
            why = (f"this PC is missing {detail}, a system library the engine needs. "
                   + (f"Install it with:  {hint}  and load again." if hint else "Install it with your package manager and load again."))
        tried_txt = (" Talos tried: " + "; ".join(self.fixes) + ".") if self.fixes else ""
        tail = "\n".join(list(self.logs)[-12:])
        self._fail(gen, f"Couldn't load {model['name']}: {why}{tried_txt}\n{tail}")

    def _repair(self, kind: str, detail: str, exe: str, overrides: dict[str, Any], tried: set[str],
                drop: set[str], bad_exes: set[str], ooms: int) -> tuple[str, str, float] | None:
        """Pick a fix for a failed start: (what Talos did, backend exe to use, GPU budget multiplier)."""
        if kind != "oom" and not config.get("self_repair"):
            return None
        if kind == "buffer_limit":
            if "buffer_limit" not in tried:
                tried.add("buffer_limit")
                b = next((c for c in backend.candidates() if c["exe"] == exe), None) or {}
                cur = int(overrides.get("gpu_max_buffer") or (hardware.vulkan_buffer_limit()
                          if "vulkan" in str(b.get("variant", "")).lower() else 0) or 0)
                lim = cur // 2 if cur else 2 * GB  # the plan already kept to the limit: leave more room
                overrides["gpu_max_buffer"] = lim
                return ("the GPU driver won't make one buffer that big, so Talos shrank the MoE cache to fit "
                        f"{lim / GB:g} GB buffers and keeps whole expert layers on the GPU instead"), exe, 1.0
            if "moe_cache" not in tried:
                tried.add("moe_cache")
                overrides["moe_cache"] = "off"
                return ("the MoE cache still didn't fit the GPU driver's buffer limit, so Talos switched to a "
                        "fixed expert split"), exe, 1.0
            return None
        if kind == "host_ram" and "load_mode" not in tried:
            tried.add("load_mode")
            overrides["load_mode"] = "mmap"
            return ("llama.cpp tried to copy the whole model into RAM, which is too small for it, so Talos made it "
                    "read the weights from the SSD as they're needed (memory-mapped)"), exe, 1.0
        if kind == "host_ram":
            kind = "oom"
        if kind == "oom":
            if ooms >= 3:
                return None
            n_layer = len(self.plan.layer_core_gpu) if self.plan and self.plan.layer_core_gpu else 0
            gl, cm = int(overrides.get("gpu_layers", -1)), int(overrides.get("cpu_moe_layers", -1))
            if gl > 0 or cm >= 0:
                # the user placed the layers: move them, rather than a budget the manual layout ignores
                parts = []
                if gl > 0:
                    overrides["gpu_layers"] = max(0, gl - max(1, gl // 4))
                    parts.append(f"GPU layers {gl} -> {overrides['gpu_layers']}")
                if cm >= 0 and n_layer and cm < n_layer:
                    overrides["cpu_moe_layers"] = min(n_layer, cm + max(1, n_layer // 5))
                    parts.append(f"expert layers on the CPU {cm} -> {overrides['cpu_moe_layers']}")
                if parts:
                    return ("out of memory with your GPU offload settings, so for this load: " + ", ".join(parts)
                            + " (your saved settings are unchanged)"), exe, 1.0
            if ooms == 0:
                return "out of memory: re-planned with 80% of the GPU budget", exe, 0.8
            ctx = int(overrides.get("ctx") or config.get("ctx") or 16384)
            if ctx > 4096:
                overrides["ctx"] = max(4096, ctx // 2)
                if ooms == 2:
                    overrides["kv_type"] = "q8_0"
                return (f"out of memory again: context lowered to {overrides['ctx']:,} tokens"
                        + (" and KV cache quantised to q8_0" if ooms == 2 else "")), exe, 0.85
            return "out of memory again: re-planned with less of the GPU", exe, 0.8
        if kind == "vision" and "vision" not in tried:
            tried.add("vision")
            overrides["vision"] = False
            return ("the vision projector wouldn't load with this llama.cpp build, so the model runs text-only "
                    "(updating the engine may fix images)"), exe, 1.0
        if kind == "moe_cache" and "moe_cache" not in tried:
            tried.add("moe_cache")
            overrides["moe_cache"] = "off"
            return "this llama.cpp build can't use the MoE cache here, so Talos switched to a fixed expert split", exe, 1.0
        if kind == "flag" and detail and detail not in drop:
            drop.add(detail)
            return f"removed the option {detail}, which this llama.cpp build doesn't know", exe, 1.0
        if kind == "arch" and "update" not in tried:
            tried.add("update")
            cur = next((c for c in backend.candidates() if c["exe"] == exe), None)
            variant = cur["variant"] if cur and cur["variant"] in backend.VARIANTS else \
                backend.recommended_variant(backend.probe_hardware())
            self._step("engine", "active", f"downloading a newer llama.cpp ({variant}) for this model")
            st = backend.install_and_wait(variant, lambda s: self._step(
                "engine", progress=(s["done"] / s["total"]) if s.get("total") else None))
            new = backend.active()
            if st.get("error") or not new:
                return None
            return f"this model needs a newer engine: updated llama.cpp to {new['version']} ({new['variant']})", new["exe"], 1.0
        if kind == "syslib":
            if not backend.GPU_RUNTIME_LIB.match(detail):
                return None   # every build needs it (libgomp, libstdc++): only the user can install it
            kind = "gpu"      # a GPU runtime that isn't installed (ROCm, CUDA, oneAPI): another build may work
        if kind in ("gpu", "dll", "crash"):
            bad_exes.add(exe)
            other = backend.active(exclude=bad_exes)
            if other and other["exe"] not in bad_exes:
                what = {"gpu": "couldn't start on your GPU", "dll": "is missing files",
                        "crash": "crashed while loading"}[kind]
                cur = next((c for c in backend.candidates() if c["exe"] == exe), None)
                name = f"llama.cpp {cur['variant']} {cur['version']}".strip() if cur else Path(exe).parent.name
                return f"the {name} engine {what}, so Talos switched to llama.cpp " \
                       f"{other['variant']} {other['version']}", other["exe"], 1.0
            if "reinstall" not in tried:
                tried.add("reinstall")
                variant = backend.recommended_variant(backend.probe_hardware())
                self._step("engine", "active", f"reinstalling llama.cpp ({variant})")
                st = backend.install_and_wait(variant, lambda s: self._step(
                    "engine", progress=(s["done"] / s["total"]) if s.get("total") else None))
                new = backend.active(exclude=bad_exes)
                if not st.get("error") and new:
                    return f"reinstalled llama.cpp {new['variant']} {new['version']}", new["exe"], 1.0
            if kind != "dll" and "cpu" not in tried:
                tried.add("cpu")
                overrides["use_gpu"] = False
                return "no GPU engine works on this PC right now, so the model runs on the CPU", exe, 1.0
            return None
        if kind == "corrupt" and "redownload" not in tried:
            tried.add("redownload")
            from . import downloads
            try:
                fixed = downloads.MANAGER.repair_model(self.model or {}, then_load=True) if downloads.MANAGER else None
            except Exception:
                fixed = None
            if fixed:
                self.event("repair", fixed)
                self.fixes.append(fixed)
            return None
        return None

    def _launch(self, gen: int, exe: str, args: list[str], plan: planner.Plan | None = None) -> tuple[bool, bool]:
        self.logs.append(f"$ {Path(exe).name} {subprocess.list2cmdline(args)}")
        log_file = _open_backend_log()
        self.backend_key = secrets.token_urlsafe(24)
        env = dict(os.environ, LLAMA_API_KEY=self.backend_key)  # env, so it never shows in args/UI
        try:
            proc = subprocess.Popen([exe, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, cwd=str(Path(exe).parent), env=env,
                                    creationflags=hardware.NO_WINDOW, text=True, encoding="utf-8",
                                    errors="replace", bufsize=1)
        except OSError as e:  # missing, damaged, or blocked by antivirus: self-repair swaps or reinstalls it
            log_file.close()
            self.logs.append(f"{OS_NAME} could not start {Path(exe).name}: {e.strerror or e}")
            self.exit_code = NO_START
            self._step("start", "error", f"{OS_NAME} could not start the engine program")
            return False, False
        _JOB.add(proc)
        with self.lock:
            self.proc = proc
        self.exit_code = None
        oom = [False]
        # bytes the GPU part needs from disk: the plan's VRAM minus the (empty at start) MoE cache
        need = max(1, (plan.tiers["vram"] - plan.moe_cache_mib * 1024 ** 2) if plan else 1)
        if plan and need < 64 * 1024 ** 2:
            need = max(1, int(plan.tiers.get("ram", 0)))   # no GPU part (CPU only): the weights read into RAM
        base = [0, 0, 0]   # process bytes and disk bytes at the baseline, and 1 once the copy began
        t_start = time.time()
        self._upload_at = 0.0

        def reader() -> None:
            priv = LogPrivacy()
            for line in proc.stdout:  # type: ignore[union-attr]
                line = priv.filter(line.rstrip())
                if line is None:
                    continue
                self.logs.append(line)
                log_file.write(line + "\n")
                if OOM.search(line):
                    oom[0] = True
                self._parse_line(line)
            log_file.close()

        threading.Thread(target=reader, daemon=True, name="talos-backend-log").start()
        url = f"http://127.0.0.1:{self.port}/health"
        while gen == self._gen:
            if proc.poll() is not None:
                time.sleep(0.3)
                self.exit_code = proc.returncode
                return False, oom[0]
            cur = next((st for st in self.steps if st["id"] == "weights"), None)
            if cur and cur["state"] == "active":
                got = _proc_bytes(proc)
                disk = hardware.disk_read_bytes()
                if not base[0] or (self._upload_at and not base[2]):
                    # llama.cpp first reserves the GPU memory (about a minute for 90 GB on an iGPU, while Windows
                    # prefetches the mapped files); the copy to the GPU starts once it prints the buffer sizes
                    base[0], base[1], base[2] = got or 1, disk, 1 if self._upload_at else 0
                # memory-mapped weights come in by page faults: only the disks' own counter sees those reads
                read = max(0, got - base[0], disk - base[1] if disk and base[1] else 0)
                if self._upload_at:
                    # a cold SSD read sets the pace; files already in the page cache load faster than this floor
                    by_time = (time.time() - self._upload_at) / max(2.0, need / (hw_ssd() * 0.7e9))
                    frac = 0.12 + 0.85 * min(1.0, max(read / need, by_time * (0.3 if disk else 0.9)))
                    detail = f"{min(read, need) / GB:.1f} / {need / GB:.1f} GB"
                else:
                    frac = min(0.12, (time.time() - cur.get("t0", t_start)) / 60 * 0.12)
                    detail = f"reserving {need / GB:.1f} GB on the GPU"
                self._step("weights", progress=min(0.97, frac), detail=detail)
            elif cur and cur["state"] == "pending":
                base[0], base[1] = _proc_bytes(proc), hardware.disk_read_bytes()
            try:
                with urllib.request.urlopen(url, timeout=2) as r:
                    if r.status == 200:
                        return True, False
            except Exception:
                pass
            time.sleep(0.5)
        return False, False

    def _parse_line(self, line: str) -> None:
        if "model buffer size" in line and not getattr(self, "_upload_at", 0.0):
            self._upload_at = time.time()   # GPU memory reserved: the weights are copied in from here
        if "loading model tensors" in line:
            self._step("weights", "active")
        elif "llama_context: constructing" in line:
            self._step("context", "active")
        elif "warming up the model" in line:
            self._step("warmup", "active")
        m = re.search(r"(\S+) MoE cache size\s*=\s*([\d.]+) MiB for ([\d.]+) MiB of host experts"
                      r"(?:, (\d+)% of the misses on the CPU)?", line)
        if m:
            self.moe_cache = {"device": m.group(1), "mib": float(m.group(2)), "experts_mib": float(m.group(3)),
                              "cpu_share": int(m.group(4) or 0) / 100}
            self._step("context", detail=f"MoE cache {float(m.group(2)) / 1024:.1f} GB on {m.group(1)} for "
                                         f"{float(m.group(3)) / 1024:.1f} GB of experts in host memory")
        m = re.search(r"(\S+) (model|KV|compute|RS) buffer size\s*=\s*([\d.]+) MiB", line)
        if m:
            key = f"{m.group(2)}:{m.group(1)}"
            self.buffers[key] = self.buffers.get(key, 0) + float(m.group(3))
            if m.group(2) == "model":
                self.phase = "mapping weights"
            elif m.group(2) == "KV":
                self.phase = "allocating KV cache"
        elif "load_tensors" in line or "loading model" in line:
            self.phase = "reading model"
        elif "warming up" in line.lower():
            self.phase = "warming up"
        m = re.search(r"draft acceptance rate\s*=\s*([\d.]+)", line)
        if m:
            self.stats["draft_accept"] = float(m.group(1))

    def _ready(self, gen: int, model: dict[str, Any], plan: planner.Plan) -> None:
        with self.lock:
            if gen != self._gen:
                return
            for st in self.steps:
                if st["state"] in ("pending", "active") and st.get("kind") != "fix":
                    st["state"], st["progress"] = "done", None
            kv = sum(v for k, v in self.buffers.items() if k.startswith("KV:"))
            if kv:
                for st in self.steps:
                    if st["id"] == "context" and not st["detail"]:
                        st["detail"] = f"KV cache {kv / 1024:.2f} GB ({plan.kv_type}) for {plan.ctx:,} tokens"
            self.state, self.phase, self.loaded_at = "ready", "ready", time.time()
        secs = self.loaded_at - (self.load_started or self.loaded_at)
        self.event("ready", f"{model['name']} ready in {secs:.0f}s")
        # calibrate: real KV and compute sizes improve the next plan for this model
        kv = sum(v for k, v in self.buffers.items() if k.startswith("KV:")) * 1024 ** 2
        comp = max([v for k, v in self.buffers.items() if k.startswith("compute:") and not k.endswith("CPU")]
                   or [0]) * 1024 ** 2
        if kv and plan.ctx:
            per_tok = kv / plan.ctx * (2 / planner.KV_BYTES.get(plan.kv_type, 2))
            save_calibration(model["path"], {"kv_bytes_per_token_f16": per_tok, "compute_bytes": int(comp),
                                             "at": time.time()})
        if config.get("warm_ram") and plan.warm_ranges:
            threading.Thread(target=self._warm, args=(gen, plan), daemon=True, name="talos-warm").start()

    def _warm(self, gen: int, plan: planner.Plan) -> None:
        """Read the RAM-tier tensors once so they sit in the OS page cache."""
        total = sum(r[2] for r in plan.warm_ranges)
        self.warm = {"active": True, "done": 0, "total": total}
        with self.lock:
            self.steps.append({"id": "prefetch", "label": "Pre-read experts into RAM (in the background)",
                               "state": "active", "detail": f"{total / GB:.1f} GB", "progress": 0.0, "w": 0})
        self.event("warm", f"pre-reading {total / GB:.1f} GB RAM tier")
        handles: dict[str, Any] = {}
        try:
            for loc, off, n in sorted(plan.warm_ranges):
                f = handles.get(loc) or handles.setdefault(loc, open(loc, "rb", buffering=0))
                f.seek(off)
                left = n
                while left > 0:
                    if gen != self._gen:
                        return
                    got = f.read(min(left, 8 << 20))
                    if not got:
                        break
                    left -= len(got)
                    self.warm["done"] += len(got)
                    if self.warm["done"] % (256 << 20) < len(got):
                        self._step("prefetch", progress=self.warm["done"] / max(1, total))
        except OSError:
            pass
        finally:
            for f in handles.values():
                f.close()
            self.warm["active"] = False
        if gen == self._gen:
            self._step("prefetch", "done", f"{total / GB:.1f} GB ready in RAM")
            self.event("warm", "RAM tier warm")

    def _fail(self, gen: int, msg: str) -> None:
        with self.lock:
            if gen != self._gen:
                return
            proc, self.proc = self.proc, None
            self.state, self.error, self.phase = "error", msg, "error"
        if proc and proc.poll() is None:
            proc.kill()
        self.event("error", msg.splitlines()[0])


EVENT_HOOKS: list[Callable[[str, str], None]] = []
ENGINE = Engine()
