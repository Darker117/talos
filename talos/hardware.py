"""Hardware probe: GPUs, memory, CPU and the disk holding the models."""

from __future__ import annotations

import functools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field

from . import config

GB = 1024 ** 3
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


@dataclass
class GPU:
    name: str
    vendor: str = "unknown"
    vram_total: int = 0          # bytes the planner may consider (dedicated for iGPUs)
    vram_free: int = 0
    dedicated: int = 0
    integrated: bool = False
    device: str = ""             # llama.cpp device name, e.g. Vulkan0 / CUDA0
    bandwidth_gbs: float = 0.0
    shares_ram: bool = False     # iGPU without a carve-out: its memory comes out of RAM
    gtt: int = 0                 # Linux amdgpu: system memory the GPU may map (GTT), on top of its own
    arch: str = ""               # AMD gfx target (gfx1151) or NVIDIA compute capability (8.9), when known
    pci: str = ""                # PCI slot (0000:c5:00.0) on Linux


@dataclass
class Hardware:
    os: str = ""
    cpu: str = ""
    cores: int = 1
    threads: int = 1
    avx2: bool = True
    ram_total: int = 0
    ram_available: int = 0
    gpus: list[GPU] = field(default_factory=list)
    disk_free: int = 0
    disk_total: int = 0
    disk_kind: str = "SSD"
    ssd_gbs: float = 3.0
    ram_gbs: float = 50.0
    probed_at: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def vram_total(self) -> int:
        return sum(g.vram_total for g in self.gpus)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["vram_total"] = self.vram_total
        return d


# Approximate memory bandwidth (GB/s) by GPU name; used only for speed estimates.
_GPU_BW = [
    (r"RTX\s*PRO\s*6000", 1790), (r"5090", 1792), (r"5080", 960), (r"5070\s*Ti", 896), (r"5070", 672),
    (r"5060", 448), (r"4090", 1008), (r"4080", 717), (r"4070\s*Ti", 504), (r"4070", 504),
    (r"4060\s*Ti", 288), (r"4060", 272), (r"3090", 936), (r"3080", 760), (r"3070", 448),
    (r"3060", 360), (r"2080", 448), (r"H100", 3350), (r"H200", 4800), (r"A100", 1935),
    (r"V100", 900), (r"P40", 346), (r"9070\s*XT", 640), (r"9070", 640), (r"7900\s*XTX", 960),
    (r"7900\s*XT", 800), (r"7800", 624), (r"7700", 432), (r"7600", 288), (r"R9700", 640),
    (r"8060S", 256), (r"8050S", 256), (r"890M", 120), (r"880M", 120), (r"780M", 100),
    (r"Arc.*B580", 456), (r"Arc.*A770", 560), (r"Arc.*A750", 512), (r"Arc", 120),
]


def _gpu_bw(name: str, integrated: bool) -> float:
    for pat, bw in _GPU_BW:
        if re.search(pat, name, re.I):
            return float(bw)
    return 90.0 if integrated else 300.0


def quiet_error_dialogs() -> None:
    """Windows: no "missing DLL" or crash dialogs from llama.cpp. Talos starts it with no window, so such a
    dialog is invisible and the process waits on it forever (a CUDA build missing its runtime, say).
    Child processes inherit the mode: they fail fast instead, and Talos reads the error."""
    if sys.platform == "win32":
        try:
            import ctypes
            # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
        except Exception:
            pass


def _vendor(text: str) -> str:
    t = text.upper()
    if "NVIDIA" in t or "VEN_10DE" in t or "GEFORCE" in t or "RTX" in t:
        return "nvidia"
    if "AMD" in t or "RADEON" in t or "VEN_1002" in t:
        return "amd"
    if "INTEL" in t or "VEN_8086" in t or "ARC" in t:
        return "intel"
    if "APPLE" in t:
        return "apple"
    return "unknown"


def _is_integrated(name: str, vendor: str, dedicated: int) -> bool:
    n = name.upper()
    if vendor == "amd":
        return bool(re.search(r"RADEON\(TM\)\s+\d{3,4}[MS]?\s+GRAPHICS|RADEON GRAPHICS|VEGA \d+ GRAPHICS|\d{3}M\b", n))
    if vendor == "intel":
        return not re.search(r"ARC\(TM\)\s*[AB]\d{3}|ARC [AB]\d{3}", n)
    if vendor == "apple":
        return True
    return False


# --------------------------------------------------------------------------- memory

def _mem_windows() -> tuple[int, int]:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return int(st.ullTotalPhys), int(st.ullAvailPhys)


def commit() -> tuple[int, int]:
    """Windows' commit limit (RAM + page file) and how much of it is left, in bytes; (0, 0) elsewhere.

    On AMD Ryzen AI chips the GPU memory llama.cpp reserves through the driver is charged here too, though it
    sits in the GPU's own share of memory: with a small page file a big model can't load."""
    if sys.platform != "win32":
        return 0, 0
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("phys", "aphys", "commit", "acommit", "virt", "avirt", "x")]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return 0, 0
        return int(st.commit), int(st.acommit)
    except Exception:
        return 0, 0


def memory() -> tuple[int, int]:
    try:
        if sys.platform == "win32":
            return _mem_windows()
        if sys.platform.startswith("linux"):
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k] = int(v.split()[0]) * 1024
            return info.get("MemTotal", 0), info.get("MemAvailable", info.get("MemFree", 0))
        if sys.platform == "darwin":
            total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
            return total, int(total * 0.6)
    except Exception:
        pass
    return 16 * GB, 8 * GB


# --------------------------------------------------------------------------- windows details

_PS = r"""
$ErrorActionPreference='SilentlyContinue'
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$gpus = @()
$base = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
Get-ChildItem $base | Where-Object { $_.PSChildName -match '^\d{4}$' } | ForEach-Object {
  $p = Get-ItemProperty $_.PSPath
  if ($p.DriverDesc) {
    $mem = $p.'HardwareInformation.qwMemorySize'
    if (-not $mem) { $m = $p.'HardwareInformation.MemorySize'; if ($m -is [byte[]]) { $mem = [BitConverter]::ToUInt32($m,0) } else { $mem = $m } }
    $gpus += [pscustomobject]@{ name = $p.DriverDesc; id = $p.MatchingDeviceId; mem = [uint64]$mem }
  }
}
$drive = (Resolve-Path $env:TALOS_PROBE_DIR).Drive.Name
$part = Get-Partition -DriveLetter $drive
$disk = if ($part) { Get-PhysicalDisk | Where-Object { $_.DeviceId -eq [string]$part.DiskNumber } } else { $null }
[pscustomobject]@{
  cpu = $cpu.Name; cores = $cpu.NumberOfCores; threads = $cpu.NumberOfLogicalProcessors
  gpus = $gpus; media = $disk.MediaType; bus = $disk.BusType
} | ConvertTo-Json -Depth 4 -Compress
"""


def _windows_details(probe_dir: str) -> dict:
    env = dict(os.environ, TALOS_PROBE_DIR=probe_dir)
    out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS],
                         capture_output=True, text=True, timeout=60, env=env,
                         creationflags=NO_WINDOW)
    txt = out.stdout.strip()
    return json.loads(txt) if txt else {}


def _nvidia_smi() -> list[GPU]:
    exe = shutil.which("nvidia-smi")
    if not exe and sys.platform == "win32":
        cand = r"C:\Windows\System32\nvidia-smi.exe"
        exe = cand if os.path.exists(cand) else None
    if not exe:
        return []
    def query(fields: str) -> str:
        return subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW).stdout
    try:
        out = query("name,memory.total,memory.free,compute_cap,pci.bus_id")
        if "Field" in out and "not a valid field" in out:  # very old drivers: no compute_cap
            out = query("name,memory.total,memory.free")
    except Exception:
        return []
    gpus = []
    for i, line in enumerate(out.strip().splitlines()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                total, free = int(float(parts[1])) * 1024 ** 2, int(float(parts[2])) * 1024 ** 2
            except ValueError:
                continue
            g = GPU(parts[0], "nvidia", total, free, total, False, f"CUDA{i}", _gpu_bw(parts[0], False))
            if len(parts) >= 4 and re.match(r"^\d+\.\d+$", parts[3]):
                g.arch = parts[3]
            if len(parts) >= 5:
                g.pci = parts[4].lower()[-12:] if parts[4] else ""
            gpus.append(g)
    return gpus


# --------------------------------------------------------------------------- linux details

PCI_VENDORS = {"0x1002": "amd", "0x10de": "nvidia", "0x8086": "intel"}


def _read(p, default: str = "") -> str:
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return default


def _read_int(p) -> int:
    try:
        return int(_read(p, "0") or 0)
    except ValueError:
        return 0


def _pci_name(slot: str, vendor_id: str, device_id: str) -> str:
    """The marketing name lspci knows for a PCI device ("Navi 31 [Radeon RX 7900 XTX]"), or ""."""
    lspci = shutil.which("lspci")
    if lspci and slot:
        try:
            out = subprocess.run([lspci, "-vmm", "-s", slot], capture_output=True, text=True, timeout=5).stdout
            m = re.search(r"^Device:\s*(.+)$", out, re.M)
            if m and not re.fullmatch(r"[0-9a-f]{4}", m.group(1).strip(), re.I):
                return m.group(1).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    ven, dev = vendor_id.lower().removeprefix("0x"), device_id.lower().removeprefix("0x")
    for db in ("/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids", "/usr/share/pci.ids"):
        try:
            with open(db, encoding="utf-8", errors="replace") as f:
                in_vendor = False
                for line in f:
                    if line.startswith("#") or not line.strip():
                        continue
                    if not line.startswith("\t"):
                        in_vendor = line[:4].lower() == ven
                    elif in_vendor and not line.startswith("\t\t") and line[1:5].lower() == dev:
                        return line[5:].strip()
        except OSError:
            continue
    return ""


def gfx_name(target_version: int) -> str:
    """KFD's gfx_target_version (110501) as the name ROCm uses (gfx1151): major*10000 + minor*100 + step."""
    if target_version <= 0:
        return ""
    major, rest = divmod(target_version, 10000)
    minor, step = divmod(rest, 100)
    return f"gfx{major}{minor}{step:x}"


def _kfd_targets(root: str = "/sys") -> dict[str, str]:
    """PCI slot -> gfx target, from the ROCm kernel driver's topology (AMD GPUs with /dev/kfd)."""
    out: dict[str, str] = {}
    base = os.path.join(root, "class", "kfd", "kfd", "topology", "nodes")
    try:
        nodes = os.listdir(base)
    except OSError:
        return out
    for n in nodes:
        props: dict[str, int] = {}
        for line in _read(os.path.join(base, n, "properties")).splitlines():
            k, _, v = line.partition(" ")
            try:
                props[k] = int(v)
            except ValueError:
                pass
        gfx = gfx_name(props.get("gfx_target_version", 0))
        if not gfx or not props.get("simd_count"):
            continue  # a CPU node
        loc, dom = props.get("location_id", 0), props.get("domain", 0)
        slot = f"{dom:04x}:{loc >> 8:02x}:{(loc >> 3) & 0x1f:02x}.{loc & 0x7}"
        out[slot] = gfx
    return out


def linux_gpus(root: str = "/sys") -> list[GPU]:
    """GPUs from sysfs (/sys/class/drm): vendor, name, memory (amdgpu reports VRAM and GTT), gfx target."""
    out: list[GPU] = []
    seen: set[str] = set()
    targets = _kfd_targets(root)
    drm = os.path.join(root, "class", "drm")
    try:
        cards = sorted(c for c in os.listdir(drm) if re.fullmatch(r"card\d+", c))
    except OSError:
        return out
    for card in cards:
        dev = os.path.join(drm, card, "device")
        slot = os.path.basename(os.path.realpath(dev))
        if slot in seen:
            continue
        seen.add(slot)
        if not _read(os.path.join(dev, "class")).startswith("0x03"):
            continue  # not a display controller
        vendor = PCI_VENDORS.get(_read(os.path.join(dev, "vendor")).lower())
        if not vendor:
            continue  # virtual adapters (virtio, VMware, Hyper-V)
        device_id = _read(os.path.join(dev, "device"))
        raw = _pci_name(slot, _read(os.path.join(dev, "vendor")), device_id)
        m = re.search(r"\[(.+)\]", raw)        # "Navi 31 [Radeon RX 7900 XTX]" -> "Radeon RX 7900 XTX"
        name = (m.group(1) if m else raw).strip()
        brand = {"amd": "AMD", "nvidia": "NVIDIA", "intel": "Intel"}[vendor]
        if not name:
            name = f"{brand} GPU ({device_id})"
        elif not name.lower().startswith(brand.lower()):
            name = f"{brand} {name}"
        vram = _read_int(os.path.join(dev, "mem_info_vram_total"))
        gtt = _read_int(os.path.join(dev, "mem_info_gtt_total"))
        vram_used = _read_int(os.path.join(dev, "mem_info_vram_used"))
        integ = _is_integrated(name, vendor, vram) or (vendor == "amd" and 0 < vram <= 4 * GB and gtt > vram)
        if vendor == "intel" and not integ and not vram:
            vram = _read_int(os.path.join(dev, "lmem_total_bytes"))  # Arc (xe/i915)
        g = GPU(name, vendor, vram, max(0, vram - vram_used), vram, integ, "", _gpu_bw(name, integ),
                gtt=gtt, arch=targets.get(slot, ""), pci=slot)
        out.append(g)
    return out


def _linux_cores() -> int:
    pairs: set[tuple[str, str]] = set()
    phys = core = ""
    for line in _read("/proc/cpuinfo").splitlines():
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        if k == "physical id":
            phys = v
        elif k == "core id":
            core = v
        elif not k and (phys or core):
            pairs.add((phys, core))
            phys = core = ""
    if phys or core:
        pairs.add((phys, core))
    return len(pairs)


def _linux_disk(path: str) -> tuple[str, float]:
    """(kind, GB/s) of the disk holding path: NVMe SSD, SATA SSD or HDD."""
    try:
        st = os.stat(path)
        dev = os.path.realpath(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
    except OSError:
        return "", 0.0
    for _ in range(4):  # a partition's parent is the disk; dm/md devices: look at what they sit on
        if os.path.exists(os.path.join(dev, "queue", "rotational")) and not os.path.exists(os.path.join(dev, "partition")):
            break
        slaves = os.path.join(dev, "slaves")
        if os.path.isdir(slaves) and os.listdir(slaves):
            dev = os.path.realpath(os.path.join(slaves, os.listdir(slaves)[0]))
        else:
            dev = os.path.dirname(dev)
    name = os.path.basename(dev)
    if _read(os.path.join(dev, "queue", "rotational")) == "1":
        return "HDD", 0.15
    if name.startswith("nvme"):
        return "NVMe SSD", 3.5
    if name.startswith(("sd", "vd", "xvd", "mmcblk")):
        return "SATA SSD", 0.5
    return "", 0.0


# --------------------------------------------------------------------------- public

_lock = threading.Lock()
_base: Hardware | None = None        # the machine itself (PowerShell, nvidia-smi), before llama.cpp's device list
_devs: list[dict] = []               # the newest device list llama.cpp gave ([] = none yet, or it saw no GPU)
_cached: Hardware | None = None      # _base with _devs merged in: what everyone uses
_probing = threading.Event()         # set while the slow machine probe runs
REPROBE_S = 600  # full probe (PowerShell, nvidia-smi) at most every 10 minutes


def probe(force: bool = False, backend_devices: list[dict] | None = None) -> Hardware:
    """Probe the machine (cached). backend_devices comes from `llama-server --list-devices`.

    The slow part (PowerShell and nvidia-smi, a few seconds) runs at most every 10 minutes. A new device list
    from llama.cpp, or new free-memory numbers in it, only re-merges: it never repeats the slow part."""
    global _base, _devs, _cached
    with _lock:
        if backend_devices is not None:
            _devs = list(backend_devices)
        if force or _base is None or time.time() - _base.probed_at >= REPROBE_S:
            _probing.set()
            try:
                _base = _probe_machine()
            finally:
                _probing.clear()
        else:
            _refresh_live(_base)
        _cached = _finish(_base, _devs)
        return _cached


def last() -> Hardware | None:
    """The newest probe without waiting for one that is running (None until the first one finishes)."""
    return _cached


def probing() -> bool:
    return _probing.is_set()


def placeholder() -> Hardware:
    """What Talos knows before the first probe finishes: memory and disk, no GPUs yet."""
    hw = Hardware(os=f"{platform.system()} {platform.release()}", cpu=platform.processor() or "CPU")
    hw.threads = os.cpu_count() or 1
    hw.cores = max(1, hw.threads // 2)
    _refresh_live(hw)
    return hw


def _finish(base: Hardware, devs: list[dict]) -> Hardware:
    """The machine probe with llama.cpp's device names and free memory merged in (cheap: no processes)."""
    import dataclasses
    hw = dataclasses.replace(base, gpus=[dataclasses.replace(g) for g in base.gpus], notes=list(base.notes))
    gpus = _merge_backend(hw.gpus, devs) if devs else hw.gpus
    for g in gpus:
        if g.integrated:
            # A unified-memory GPU: plan against its dedicated carve-out. When the
            # carve-out is tiny the GPU borrows system RAM, so it shares the RAM budget.
            if g.dedicated >= 2 * GB:
                cap = g.dedicated
            elif g.gtt:
                # Linux amdgpu: the GPU maps system RAM through GTT, up to the size the driver allows
                # (raised with the amdgpu.gttsize / ttm.pages_limit kernel options on Ryzen AI Max machines)
                cap, g.shares_ram = min(g.gtt, max(hw.ram_total - 4 * GB, hw.ram_total // 2)), True
            else:
                cap, g.shares_ram = hw.ram_total // 2, True
            g.vram_total = cap
            g.vram_free = min(g.vram_free or cap, cap)
    hw.gpus = gpus
    return hw


def _probe_machine() -> Hardware:
    hw = Hardware(os=f"{platform.system()} {platform.release()}", probed_at=time.time())
    hw.threads = os.cpu_count() or 1
    hw.cores = max(1, hw.threads // 2)
    hw.cpu = platform.processor() or "CPU"
    hw.ram_total, hw.ram_available = memory()
    models_dir = str(config.models_dir())
    try:
        du = shutil.disk_usage(models_dir)
        hw.disk_free, hw.disk_total = du.free, du.total
    except OSError:
        pass

    # nvidia-smi can take a few seconds (a laptop waking its GPU): ask it while PowerShell runs
    nv_box: dict[str, list[GPU]] = {}
    nv_thread = threading.Thread(target=lambda: nv_box.update(gpus=_nvidia_smi()), daemon=True, name="talos-nvsmi")
    nv_thread.start()

    reg_gpus: list[GPU] = []
    if sys.platform == "win32":
        try:
            d = _windows_details(models_dir)
            hw.cpu = (d.get("cpu") or hw.cpu).strip()
            hw.cores = int(d.get("cores") or hw.cores)
            hw.threads = int(d.get("threads") or hw.threads)
            raw = d.get("gpus") or []
            if isinstance(raw, dict):
                raw = [raw]
            for g in raw:
                name = str(g.get("name") or "GPU")
                if re.search(r"Basic Display|Remote Display|Virtual|Parsec|Meta Virtual", name, re.I):
                    continue
                vendor = _vendor(f"{name} {g.get('id') or ''}")
                ded = int(g.get("mem") or 0)
                integ = _is_integrated(name, vendor, ded)
                reg_gpus.append(GPU(name, vendor, ded, ded, ded, integ, "", _gpu_bw(name, integ)))
            media, bus = str(d.get("media") or ""), str(d.get("bus") or "")
            if "NVMe" in bus:
                hw.disk_kind, hw.ssd_gbs = "NVMe SSD", 3.5
            elif media == "HDD" or "HDD" in media:
                hw.disk_kind, hw.ssd_gbs = "HDD", 0.15
            elif media:
                hw.disk_kind, hw.ssd_gbs = "SATA SSD", 0.5
        except Exception as e:  # probe must never crash the app
            hw.notes.append(f"windows probe failed: {e}")
    elif sys.platform.startswith("linux"):
        try:
            info = _read("/proc/cpuinfo")
            hw.cpu = next((l.split(":", 1)[1].strip() for l in info.splitlines()
                           if l.startswith("model name")), hw.cpu)
            hw.avx2 = " avx2" in info or platform.machine().lower() in ("aarch64", "arm64")
            hw.cores = _linux_cores() or hw.cores
        except Exception:
            pass
        try:
            reg_gpus = linux_gpus()
        except Exception as e:  # probe must never crash the app
            hw.notes.append(f"linux GPU probe failed: {e}")
        try:
            kind, gbs = _linux_disk(models_dir)
            if kind:
                hw.disk_kind, hw.ssd_gbs = kind, gbs
        except Exception:
            pass

    nv_thread.join(20)
    nv = nv_box.get("gpus") or []
    for g in nv:  # nvidia-smi names the card; sysfs knows nothing nvidia-smi doesn't
        g.pci = g.pci or next((r.pci for r in reg_gpus if r.vendor == "nvidia" and r.pci and r.pci.endswith(g.pci)), "")
    hw.gpus = nv + [g for g in reg_gpus if g.vendor != "nvidia" or not nv]

    if re.search(r"AI MAX|Strix Halo|M\d (Max|Ultra)", hw.cpu, re.I):
        hw.ram_gbs = 120.0
    elif hw.ram_total >= 192 * GB:
        hw.ram_gbs = 150.0
    return hw


def _refresh_live(hw: Hardware) -> None:
    try:
        hw.ram_total, hw.ram_available = memory()
        du = shutil.disk_usage(str(config.models_dir()))
        hw.disk_free, hw.disk_total = du.free, du.total
    except OSError:
        pass


def _merge_backend(gpus: list[GPU], devs: list[dict]) -> list[GPU]:
    """Attach llama.cpp device names (and their free memory) to probed GPUs."""
    out: list[GPU] = []
    used: set[int] = set()

    def norm(s: str) -> str:
        return re.sub(r"\(tm\)|\(r\)|graphics|\b(amd|nvidia|intel)\b|[^a-z0-9]", "", s.lower())

    for d in devs:
        match = None
        b = norm(re.sub(r"\([^)]*\)\s*$", "", d["desc"]))   # without the driver's note: "(RADV STRIX_HALO)"
        for i, g in enumerate(gpus):
            if i in used:
                continue
            # one PCI id can cover several models: "Radeon Graphics / Radeon 8050S Graphics / Radeon 8060S Graphics"
            names = [n for n in (norm(part) for part in [g.name, *g.name.split("/")]) if n]
            if b and any(a in b or b in a for a in names):
                match = i
                break
        if match is None:
            # the names don't agree, but this is the only GPU of that vendor on both sides: it is the same card
            vendor = _vendor(d["desc"])
            mine = [i for i, g in enumerate(gpus) if i not in used and g.vendor == vendor]
            if vendor != "unknown" and len(mine) == 1 and sum(_vendor(x["desc"]) == vendor for x in devs) == 1:
                match = mine[0]
        total, free = d["total_mib"] * 1024 ** 2, d["free_mib"] * 1024 ** 2
        if match is not None:
            used.add(match)
            g = gpus[match]
            g.device = d["name"]
            if not g.integrated:
                g.vram_total, g.vram_free = total or g.vram_total, free or g.vram_free
            else:
                g.vram_free = min(free, g.vram_total or free)
            out.append(g)
        else:
            vendor = _vendor(d["desc"])
            integ = _is_integrated(d["desc"], vendor, total)
            out.append(GPU(d["desc"], vendor, total, free, total, integ, d["name"], _gpu_bw(d["desc"], integ)))
    return out


def disk_read_bytes() -> int:
    """Bytes read so far by all physical disks together (0 if the system won't say).

    A model loaded memory-mapped is read in by page faults, which neither the process's I/O count nor its
    working set (trimmed as fast as it grows when the model is bigger than RAM) can see; the disks can."""
    try:
        if sys.platform == "win32":
            import ctypes as C
            from ctypes import wintypes as W
            k = C.WinDLL("kernel32", use_last_error=True)
            k.CreateFileW.restype = W.HANDLE
            k.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
            k.DeviceIoControl.argtypes = [W.HANDLE, W.DWORD, C.c_void_p, W.DWORD, C.c_void_p, W.DWORD,
                                          C.POINTER(W.DWORD), C.c_void_p]
            total = 0
            for i in range(16):
                h = k.CreateFileW(f"\\\\.\\PhysicalDrive{i}", 0, 3, None, 3, 0, None)  # no access rights needed
                if not h or h == W.HANDLE(-1).value:
                    continue
                try:
                    buf, got = (C.c_ubyte * 88)(), W.DWORD()
                    if k.DeviceIoControl(h, 0x70020, None, 0, buf, 88, C.byref(got), None):  # IOCTL_DISK_PERFORMANCE
                        total += int.from_bytes(bytes(buf[0:8]), "little")
                finally:
                    k.CloseHandle(h)
            return total
        total = 0
        with open("/proc/diskstats") as f:
            for line in f:
                p = line.split()
                if len(p) > 5 and re.fullmatch(r"(?:sd[a-z]+|nvme\d+n\d+|vd[a-z]+|mmcblk\d+)", p[2]):
                    total += int(p[5]) * 512
        return total
    except Exception:
        return 0


_vk_limit: int | None = None


def vulkan_buffer_limit() -> int:
    """The largest single GPU buffer the Vulkan driver allows, in bytes (smallest over the GPUs); 0 if unknown.

    llama.cpp's Vulkan backend refuses any one buffer above it (ggml-vulkan: "Requested buffer size exceeds
    device buffer size limit"). AMD's Windows driver reports only 2 GiB, which caps the MoE cache: it keeps
    one buffer per expert tensor. Read straight from vulkan-1 (Windows) or libvulkan (Linux), once."""
    global _vk_limit
    if _vk_limit is not None:
        return _vk_limit
    out: list[int] = []

    def query() -> None:
        import ctypes as C
        lib = C.WinDLL("vulkan-1") if sys.platform == "win32" else C.CDLL("libvulkan.so.1")

        class App(C.Structure):
            _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("name", C.c_char_p), ("ver", C.c_uint32),
                        ("engine", C.c_char_p), ("ever", C.c_uint32), ("api", C.c_uint32)]

        class Inst(C.Structure):
            _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("flags", C.c_uint32), ("app", C.POINTER(App)),
                        ("nl", C.c_uint32), ("l", C.c_void_p), ("ne", C.c_uint32), ("e", C.c_void_p)]

        class M4(C.Structure):  # VkPhysicalDeviceMaintenance4Properties
            _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("max_buffer", C.c_uint64)]

        class M3(C.Structure):  # VkPhysicalDeviceMaintenance3Properties
            _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("sets", C.c_uint32), ("max_alloc", C.c_uint64)]

        class Props2(C.Structure):  # VkPhysicalDeviceProperties2, the properties left as raw bytes
            _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("props", C.c_ubyte * 1024)]

        app = App(0, None, b"talos", 1, b"talos", 1, (1 << 22) | (3 << 12))
        info = Inst(1, None, 0, C.pointer(app), 0, None, 0, None)
        inst = C.c_void_p()
        if lib.vkCreateInstance(C.byref(info), None, C.byref(inst)) != 0:
            return
        try:
            n = C.c_uint32(0)
            lib.vkEnumeratePhysicalDevices(inst, C.byref(n), None)
            devs = (C.c_void_p * n.value)()
            lib.vkEnumeratePhysicalDevices(inst, C.byref(n), devs)
            for d in devs:
                m4 = M4(1000413001, None, 0)
                m3 = M3(1000168000, C.cast(C.pointer(m4), C.c_void_p), 0, 0)
                pr = Props2(1000059001, C.cast(C.pointer(m3), C.c_void_p))
                lib.vkGetPhysicalDeviceProperties2(C.c_void_p(d), C.byref(pr))
                dev_type = int.from_bytes(bytes(pr.props[16:20]), "little")
                if dev_type not in (1, 2):  # integrated or discrete GPU, not a software renderer
                    continue
                limits = [x for x in (m4.max_buffer, m3.max_alloc) if x]
                if limits:
                    out.append(min(limits))
        finally:
            lib.vkDestroyInstance(inst, None)

    def run() -> None:
        try:
            query()
        except Exception:
            pass

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(8)  # a broken driver must not hold up a load
    _vk_limit = min(out) if out and not t.is_alive() else 0
    return _vk_limit


@functools.lru_cache(maxsize=1)
def nvidia_cuda_version() -> float:
    """Highest CUDA version the installed NVIDIA driver supports (0 if none)."""
    exe = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe"
                                          if os.path.exists(r"C:\Windows\System32\nvidia-smi.exe") else None)
    if not exe:
        return 0.0
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW).stdout
        m = re.search(r"CUDA Version:\s*([\d.]+)", out)
        return float(m.group(1)) if m else 0.0
    except Exception:
        return 0.0


# AMD GPUs vLLM's ROCm builds support (vLLM 0.35 docs): MI200/MI300/MI350, Radeon RX 7900 and RX 9000,
# Ryzen AI Max / AI 300 (Strix Halo, Strix Point)
VLLM_ROCM_ARCHS = {"gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1101", "gfx1200", "gfx1201", "gfx1150", "gfx1151"}
_VLLM_AMD_NAMES = r"RX\s*7900|RX\s*9\d{3}|R9700|MI\d{3}|W7900|8060S|8050S|890M|880M|Ryzen AI|Strix"


def amd_vllm_ok(g: GPU) -> bool:
    if g.arch.startswith("gfx"):
        return g.arch in VLLM_ROCM_ARCHS
    return bool(re.search(_VLLM_AMD_NAMES, g.name, re.I))


def vendor_report(hw: Hardware) -> list[dict]:
    """Per-GPU check: vendor, memory, and what each engine can do with it."""
    win = sys.platform == "win32"
    cuda = nvidia_cuda_version() if any(g.vendor == "nvidia" for g in hw.gpus) else 0.0
    out = []
    for g in hw.gpus:
        r = {"name": g.name, "vendor": g.vendor, "vram_gb": round(g.vram_total / GB, 1),
             "integrated": g.integrated, "device": g.device, "bandwidth_gbs": g.bandwidth_gbs, "arch": g.arch}
        if g.vendor == "nvidia":
            cc = float(g.arch) if re.match(r"^\d+\.\d+$", g.arch or "") else 0.0
            if win:
                r["llamacpp"] = "cuda-13.5" if cuda >= 13 else "cuda-12.4" if cuda >= 12.4 else "vulkan"
            else:
                r["llamacpp"] = "cuda-13.5" if cuda >= 13 else "cuda-12.8" if cuda >= 12.8 else "vulkan"
            r["llamacpp_alt"] = "vulkan" if r["llamacpp"] != "vulkan" else None
            r["driver"] = f"CUDA {cuda:g} driver" if cuda else "driver not detected (install the NVIDIA driver)"
            if cc and cc < 7.5:
                r["vllm"], r["vllm_ok"] = f"needs compute capability 7.5 or newer (this GPU is {cc:g})", False
            elif cuda >= 13:
                r["vllm"], r["vllm_ok"] = ("supported through WSL2 or Docker" if win else "supported (CUDA 13)"), True
            elif cuda >= 12.9:
                r["vllm"] = ("supported through WSL2 or Docker (vLLM 0.32, the last CUDA 12 release)" if win
                             else "supported with vLLM 0.32, the last CUDA 12 release; a newer driver gets the latest")
                r["vllm_ok"] = True
            else:
                r["vllm"], r["vllm_ok"] = "needs a newer NVIDIA driver (CUDA 12.9 or 13)", False
            r["vllm_cuda"] = 13 if cuda >= 13 else 12 if cuda >= 12.9 else 0
        elif g.vendor == "amd":
            rdna = bool(re.search(r"RX\s*(7\d{3}|9\d{3})|R9700|MI\d{3}|W7\d{3}", g.name, re.I)) or \
                g.arch.startswith(("gfx11", "gfx12", "gfx9"))
            r["llamacpp"] = "vulkan" if (g.integrated or win or not rdna) else "rocm"
            r["llamacpp_alt"] = "rocm" if rdna or (not win and g.arch in VLLM_ROCM_ARCHS) else None
            r["driver"] = "Adrenalin/Vulkan driver" if win else "amdgpu (Mesa Vulkan / ROCm)"
            ok = amd_vllm_ok(g)
            if win:
                r["vllm"] = "Linux only (vLLM's ROCm builds don't run on Windows or WSL2)" if ok \
                    else "not supported on this GPU; use llama.cpp"
            else:
                r["vllm"] = f"supported (ROCm{', ' + g.arch if g.arch else ''})" if ok \
                    else "not supported on this GPU; use llama.cpp"
            r["vllm_ok"] = ok and not win
        elif g.vendor == "intel":
            arc = not g.integrated
            r["llamacpp"] = "sycl" if arc and win else "vulkan"
            r["llamacpp_alt"] = ("vulkan" if win else "sycl") if arc else None
            r["driver"] = "Intel Arc/oneAPI driver" if win else "Intel xe/i915 (Mesa Vulkan)"
            r["vllm"] = ("Linux + Intel XPU only" if win else "supported (XPU)") if arc \
                else "not supported on integrated graphics; use llama.cpp"
            r["vllm_ok"] = arc and not win
        else:
            r["llamacpp"], r["driver"], r["vllm"], r["vllm_ok"] = "vulkan", "unknown", "unknown", False
        out.append(r)
    if not out:
        out.append({"name": "No GPU detected", "vendor": "none", "vram_gb": 0, "integrated": False,
                    "llamacpp": "cpu", "driver": "-", "vllm": "needs a GPU", "vllm_ok": False})
    return out


def summary(hw: Hardware) -> str:
    g = ", ".join(f"{x.name} {x.vram_total / GB:.0f}G" for x in hw.gpus) or "no GPU"
    return f"{hw.cpu} · {hw.ram_total / GB:.0f}G RAM · {g} · {hw.disk_free / GB:.0f}G free ({hw.disk_kind})"
