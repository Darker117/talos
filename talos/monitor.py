"""Monitor: who is using Talos right now, and where the memory, GPU and disk go.

Users      every app and named person that called the API: what they're running right now (live token count and
           speed), their totals, and the engine's queue. Never what they asked or got back.
Resources  for each GPU, RAM and the disk: what Talos put there (model layers and experts, the MoE cache, the KV
           cache, compute buffers, the vision projector), what other programs use, and what's free; live GPU
           load and memory; which layer of the model sits where; each user's share of the KV cache.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any

from . import apilog, config, hardware
from .hardware import GB, NO_WINDOW

MIB = 1024 ** 2
_live: dict[str, Any] = {"at": 0.0, "gpus": [], "disk": (0.0, 0), "disk_rate": 0.0, "asked": 0.0}
_live_lock = threading.Lock()
_sampler: threading.Thread | None = None


# --------------------------------------------------------------------------- live GPU / disk numbers

def _nvidia_live() -> list[dict[str, Any]]:
    exe = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe"
                                          if os.path.exists(r"C:\Windows\System32\nvidia-smi.exe") else None)
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,"
                                   "power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=8, creationflags=NO_WINDOW).stdout
    except Exception:
        return []
    res = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5:
            continue

        def num(x: str) -> float | None:
            try:
                return float(x)
            except ValueError:
                return None
        res.append({"vendor": "nvidia", "name": p[1], "util": num(p[2]), "used": int((num(p[3]) or 0) * MIB),
                    "total": int((num(p[4]) or 0) * MIB), "temp": num(p[5]) if len(p) > 5 else None,
                    "power": num(p[6]) if len(p) > 6 else None})
    return res


def _sysfs_live(root: str = "/sys") -> list[dict[str, Any]]:
    """amdgpu (and Intel) cards on Linux: busy %, VRAM and GTT in use, temperature, power."""
    res = []
    for dev in sorted(glob.glob(os.path.join(root, "class", "drm", "card[0-9]*", "device"))):
        if re.search(r"card\d+-", dev):
            continue
        vendor = hardware.PCI_VENDORS.get(hardware._read(os.path.join(dev, "vendor")).lower())
        if vendor not in ("amd", "intel"):
            continue
        busy = hardware._read(os.path.join(dev, "gpu_busy_percent"))
        temp = power = None
        for hw in glob.glob(os.path.join(dev, "hwmon", "hwmon*")):
            t = hardware._read_int(os.path.join(hw, "temp1_input"))
            temp = t / 1000 if t else temp
            pw = hardware._read_int(os.path.join(hw, "power1_average")) or hardware._read_int(os.path.join(hw, "power1_input"))
            power = pw / 1e6 if pw else power
        res.append({"vendor": vendor, "pci": os.path.basename(os.path.realpath(dev)),
                    "util": float(busy) if busy.isdigit() else None,
                    "used": hardware._read_int(os.path.join(dev, "mem_info_vram_used")),
                    "total": hardware._read_int(os.path.join(dev, "mem_info_vram_total")),
                    "gtt_used": hardware._read_int(os.path.join(dev, "mem_info_gtt_used")),
                    "gtt_total": hardware._read_int(os.path.join(dev, "mem_info_gtt_total")),
                    "temp": temp, "power": power})
    return res


_WIN_PS = r"""
$ErrorActionPreference='SilentlyContinue'
$u = (Get-Counter '\GPU Engine(*engtype_3D)\Utilization Percentage','\GPU Engine(*engtype_Compute*)\Utilization Percentage' -MaxSamples 1).CounterSamples
$m = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage' -MaxSamples 1).CounterSamples
$util = @{}; foreach ($s in $u) { if ($s.InstanceName -match 'luid_(0x[0-9a-f]+_0x[0-9a-f]+)') { $k=$matches[1]; $util[$k] = [math]::Max([double]$util[$k], 0) + $s.CookedValue } }
$mem = @{}; foreach ($s in $m) { if ($s.InstanceName -match 'luid_(0x[0-9a-f]+_0x[0-9a-f]+)') { $k=$matches[1]; if (-not $mem[$k]) { $mem[$k] = @{d=0;s=0} }; if ($s.Path -match 'dedicated') { $mem[$k].d += $s.CookedValue } else { $mem[$k].s += $s.CookedValue } } }
$out = @(); foreach ($k in $mem.Keys) { $out += [pscustomobject]@{ luid=$k; util=[math]::Min(100,[double]$util[$k]); dedicated=[uint64]$mem[$k].d; shared=[uint64]$mem[$k].s } }
$out | ConvertTo-Json -Compress
"""


def _windows_live() -> list[dict[str, Any]]:
    """AMD and Intel GPUs on Windows: the same counters Task Manager shows (slow: run in the background)."""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _WIN_PS],
                             capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW).stdout.strip()
        rows = json.loads(out) if out else []
    except Exception:
        return []
    rows = [rows] if isinstance(rows, dict) else rows
    rows = [r for r in rows if (r.get("dedicated") or 0) + (r.get("shared") or 0) > 0]
    rows.sort(key=lambda r: (-(r.get("dedicated") or 0), -(r.get("shared") or 0)))
    return [{"vendor": "windows", "util": r.get("util"), "used": int(r.get("dedicated") or 0),
             "shared_used": int(r.get("shared") or 0), "temp": None, "power": None} for r in rows]


def _sample() -> None:
    gpus: list[dict[str, Any]] = []
    hw = hardware.last()
    vendors = {g.vendor for g in (hw.gpus if hw else [])}
    if "nvidia" in vendors:
        gpus += _nvidia_live()
    if sys.platform.startswith("linux"):
        gpus += _sysfs_live()
    elif sys.platform == "win32" and vendors - {"nvidia"}:
        gpus += _windows_live()
    now = time.time()
    rd = hardware.disk_read_bytes()
    with _live_lock:
        t0, b0 = _live["disk"]
        if t0 and rd >= b0 and now > t0:
            _live["disk_rate"] = (rd - b0) / (now - t0)
        _live.update(at=now, gpus=gpus, disk=(now, rd))


def _sampler_loop() -> None:
    while time.time() - _live["asked"] < 30:   # only while someone is looking
        try:
            _sample()
        except Exception:
            pass
        time.sleep(2 if sys.platform != "win32" else 3)


def live() -> dict[str, Any]:
    """The newest live sample; starts a background sampler that runs while the Monitor is open."""
    global _sampler
    _live["asked"] = time.time()
    if _sampler is None or not _sampler.is_alive():
        if not _live["at"]:
            try:
                _sample()   # first look: answer with real numbers right away (fast on Linux/NVIDIA)
            except Exception:
                pass
        _sampler = threading.Thread(target=_sampler_loop, daemon=True, name="talos-monitor")
        _sampler.start()
    with _live_lock:
        return {"gpus": list(_live["gpus"]), "disk_read_bps": _live["disk_rate"], "at": _live["at"]}


# --------------------------------------------------------------------------- engine metrics

def _prom(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+\deE.naNIf]+)", line)
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
            except ValueError:
                pass
    return out


def engine_metrics(engine: Any) -> dict[str, Any]:
    """Queue and KV numbers from the engine itself: llama.cpp's /metrics and /slots, vLLM's /metrics."""
    if engine.state != "ready" or not engine.upstream:
        return {}
    host, port = engine.upstream
    hdr = {"Authorization": f"Bearer {engine.backend_key}"} if engine.backend_key else {}

    def get(path: str) -> str | None:
        try:
            req = urllib.request.Request(f"http://{host}:{port}{path}", headers=hdr)
            with urllib.request.urlopen(req, timeout=2) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            return None
    out: dict[str, Any] = {"engine": engine.kind}
    text = get("/metrics")
    m = _prom(text) if text else {}
    if engine.kind == "vllm":
        out["running"] = m.get("vllm:num_requests_running")
        out["waiting"] = m.get("vllm:num_requests_waiting")
        kv = m.get("vllm:kv_cache_usage_perc", m.get("vllm:gpu_cache_usage_perc"))
        out["kv_used_frac"] = kv
        out["prompt_tokens_total"] = m.get("vllm:prompt_tokens_total")
        out["generated_tokens_total"] = m.get("vllm:generation_tokens_total")
        out["prefix_hit_rate"] = None
        q, h = m.get("vllm:prefix_cache_queries_total"), m.get("vllm:prefix_cache_hits_total")
        if q:
            out["prefix_hit_rate"] = (h or 0) / q
        return out
    out["running"] = m.get("llamacpp:requests_processing")
    out["waiting"] = m.get("llamacpp:requests_deferred")
    out["kv_used_frac"] = m.get("llamacpp:kv_cache_usage_ratio")
    out["kv_tokens"] = m.get("llamacpp:kv_cache_tokens")
    out["prompt_tokens_total"] = m.get("llamacpp:prompt_tokens_total")
    out["generated_tokens_total"] = m.get("llamacpp:tokens_predicted_total")
    slots_raw = get("/slots")
    slots = []
    try:
        for s in json.loads(slots_raw) if slots_raw else []:
            # numbers only: a slot also describes its prompt, which Talos never reads out
            nt = s.get("next_token") if isinstance(s.get("next_token"), dict) else {}
            if isinstance(nt, list):
                nt = nt[0] if nt else {}
            slots.append({"id": s.get("id"), "n_ctx": s.get("n_ctx"), "busy": bool(s.get("is_processing")),
                          "decoded": nt.get("n_decoded"), "remaining": nt.get("n_remain")})
    except (ValueError, TypeError, AttributeError):
        slots = []
    out["slots"] = slots
    return out


# --------------------------------------------------------------------------- users

def users(engine: Any) -> dict[str, Any]:
    act = apilog.active()
    people = apilog.clients()
    keys = apilog.list_users()
    now = time.time()
    em = engine_metrics(engine)
    # the engine says how many requests wait for a free slot; the newest ones without tokens yet are those
    queued = int(em.get("waiting") or 0)
    for a in sorted((a for a in act if not a.get("live_tokens")), key=lambda a: -a["t"])[:queued]:
        a["phase"] = "waiting for a free slot"
    by_key: dict[str, list[dict[str, Any]]] = {}
    for a in act:
        k = f"user:{a['user_id']}" if a.get("user_id") else f"{a['client']}|{a['app']}"
        by_key.setdefault(k, []).append(a)
    for p in people:
        p["running"] = by_key.get(p["key"], [])
        p["online"] = bool(p["running"]) or now - p["last"] < apilog.RECENT_S
        p["name"] = p.get("user") or p.get("app")
    # named users who haven't called yet still get a row
    seen = {p.get("user_id") for p in people if p.get("user_id")}
    for k in keys:
        if k["id"] not in seen:
            people.append({"key": f"user:{k['id']}", "name": k["name"], "user": k["name"], "user_id": k["id"],
                           "app": "", "client": "", "requests": 0, "tokens": 0, "prompt_tokens": 0, "errors": 0,
                           "active": 0, "running": [], "online": False, "last": 0, "first": 0, "apps": [],
                           "addresses": [], "enabled": k.get("enabled", True)})
    for p in people:
        if p.get("user_id"):
            hit = next((k for k in keys if k["id"] == p["user_id"]), None)
            p["enabled"] = hit.get("enabled", True) if hit else False
            p["hint"] = hit.get("hint") if hit else None
            p["removed"] = hit is None
    return {"people": people, "active": act, "keys": keys, "totals": dict(apilog.TOTALS),
            "engine": em, "auth": bool(config.get("server_auth")),
            "lan": bool(config.get("server_lan"))}


# --------------------------------------------------------------------------- resources

def _device_of(buffer_key: str) -> str:
    """llama.cpp buffer device name -> "gpu:<name>" or "ram" (CPU, CPU_Mapped, CUDA_Host...)."""
    dev = buffer_key.split(":", 1)[1] if ":" in buffer_key else buffer_key
    if re.match(r"(?i)^(cpu|.*_host|cuda_host|rocm_host)", dev) or "host" in dev.lower() or dev.upper().startswith("CPU"):
        return "ram"
    return "gpu:" + dev


def resources(engine: Any) -> dict[str, Any]:
    hw = hardware.last() or hardware.placeholder()
    st = engine.status()
    plan = st.get("plan") or {}
    lv = live()
    bufs = st.get("buffers") or {}
    gpus_out = []
    # what llama.cpp reported it allocated, per device (MiB), grouped by kind
    by_dev: dict[str, dict[str, float]] = {}
    for k, mib in bufs.items():
        kind = k.split(":", 1)[0]
        by_dev.setdefault(_device_of(k), {}).setdefault(kind, 0.0)
        by_dev[_device_of(k)][kind] += mib * MIB
    moe = st.get("moe_cache") or {}
    for i, g in enumerate(hw.gpus):
        dev_key = f"gpu:{g.device}" if g.device else None
        mine = by_dev.get(dev_key or "", {})
        talos = {"weights": mine.get("model", 0.0), "kv": mine.get("KV", 0.0), "compute": mine.get("compute", 0.0),
                 "recurrent": mine.get("RS", 0.0)}
        if moe and moe.get("device") == g.device:
            talos["moe_cache"] = moe.get("mib", 0) * MIB
        if not any(talos.values()) and plan and i == 0 and st.get("state") in ("ready", "loading"):
            # before llama.cpp reports its buffers (or on vLLM): the plan's numbers
            talos = {"weights": plan.get("tiers", {}).get("vram", 0), "kv": plan.get("kv_bytes", 0),
                     "compute": plan.get("compute_bytes", 0), "estimated": True}
        lvg = None
        for x in lv["gpus"]:
            if g.pci and x.get("pci") == g.pci or (x.get("vendor") == "nvidia" and x.get("name") == g.name):
                lvg = x
                break
        if lvg is None and g.vendor != "nvidia":
            # Windows counters have no names: the busiest adapters go to the biggest non-NVIDIA GPUs, in order
            win = [x for x in lv["gpus"] if x.get("vendor") == "windows"]
            others = sorted([x for x in hw.gpus if x.vendor != "nvidia"], key=lambda x: -x.vram_total)
            if win and g in others and others.index(g) < len(win):
                lvg = win[others.index(g)]
        total = g.vram_total
        used_now = (lvg or {}).get("used")
        if g.integrated and lvg and lvg.get("gtt_used") is not None and g.shares_ram:
            used_now = (lvg.get("used") or 0) + (lvg.get("gtt_used") or 0)
        talos_bytes = sum(v for k, v in talos.items() if isinstance(v, (int, float)) and k != "estimated")
        other = max(0, (used_now or 0) - talos_bytes) if used_now is not None else None
        gpus_out.append({"name": g.name, "vendor": g.vendor, "device": g.device, "integrated": g.integrated,
                         "shares_ram": g.shares_ram, "total": total, "talos": talos, "other": other,
                         "used": used_now, "free": max(0, total - (used_now if used_now is not None else talos_bytes)),
                         "util": (lvg or {}).get("util"), "temp": (lvg or {}).get("temp"),
                         "power": (lvg or {}).get("power"), "arch": g.arch})
    ram_mine = by_dev.get("ram", {})
    alive = st.get("state") in ("ready", "loading")   # a failed or unloaded model holds nothing
    tiers = (plan.get("tiers") or {}) if alive else {}
    ram_total, ram_avail = hardware.memory()
    proc_rss = _engine_rss(engine)
    ram = {"total": ram_total, "available": ram_avail, "used": max(0, ram_total - ram_avail),
           "talos": {"weights": ram_mine.get("model", 0.0) or tiers.get("ram", 0), "kv": ram_mine.get("KV", 0.0),
                     "compute": ram_mine.get("compute", 0.0)},
           "engine_resident": proc_rss}
    disk = {"kind": hw.disk_kind, "free": hw.disk_free, "total": hw.disk_total, "read_bps": lv["disk_read_bps"],
            "streamed": tiers.get("ssd", 0), "model_bytes": plan.get("model_bytes", 0)}
    layers = []
    for L in (plan.get("layers") or []) if alive else []:
        ex = L.get("experts") or {}
        places = set(ex.values())
        layers.append({"i": L.get("layer"), "core": L.get("core"),
                       "experts": (places.pop() if len(places) == 1 else "mixed") if places else None,
                       "expert_bytes": L.get("expert_bytes", 0), "core_bytes": L.get("core_bytes", 0)})
    # each user's share of the KV cache: from the engine's slots when it says, else from the request sizes
    kv_tok = 0.0
    if plan and plan.get("ctx"):
        kv_tok = (plan.get("kv_bytes") or 0) / max(1, plan["ctx"])
    shares = []
    for a in apilog.active():
        toks = (a.get("prompt_tokens") or a.get("est_prompt_tokens") or 0) + (a.get("live_tokens") or 0)
        shares.append({"who": a.get("user") or a.get("app"), "client": a.get("client"), "tokens": toks,
                       "bytes": int(toks * kv_tok), "estimated": not a.get("prompt_tokens")})
    em = engine_metrics(engine) if st.get("state") == "ready" else {}
    vp = st.get("vllm_plan") or {}
    return {"state": st.get("state"), "engine": st.get("kind"), "model": (st.get("model") or {}).get("name"),
            "gpus": gpus_out, "ram": ram, "disk": disk, "layers": layers, "kv_per_token": kv_tok,
            "kv_total": plan.get("kv_bytes") or 0, "ctx": plan.get("ctx") or vp.get("ctx"),
            "users_slots": plan.get("users") or vp.get("users"), "kv_shares": shares, "metrics": em,
            "moe_cache": moe, "mode": plan.get("mode"), "strategy": plan.get("strategy"),
            "vllm": {k: vp.get(k) for k in ("weights", "tp", "cpu_offload_gb", "max_full_seqs", "vram")} if vp else None}


def _engine_rss(engine: Any) -> int:
    p = getattr(engine, "proc", None)
    if not p or p.poll() is not None:
        return 0
    try:
        if sys.platform.startswith("linux"):
            for line in open(f"/proc/{p.pid}/status"):
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        elif sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + \
                           [(n, ctypes.c_size_t) for n in ("pws", "ws", "a", "b", "c", "d", "pf", "ppf")]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            if ctypes.windll.psapi.GetProcessMemoryInfo(int(p._handle), ctypes.byref(pmc), pmc.cb):  # noqa: SLF001
                return int(pmc.ws)
    except Exception:
        pass
    return 0


def waybar(engine: Any) -> dict[str, Any]:
    """One line for a Waybar custom module (return-type json): text, tooltip, class."""
    st = engine.status()
    s = apilog.summary()
    act = apilog.active()
    state = st.get("state") or "idle"
    model = (st.get("model") or {}).get("name") or ""
    tok_s = (st.get("stats") or {}).get("tok_s")
    if state == "ready":
        text = f"✦ {model[:24]}"
        if act:
            live_tok = [a["live_tok_s"] for a in act if a.get("live_tok_s")]
            text += f" · {len(act)} running" + (f" · {sum(live_tok):.0f} tok/s" if live_tok else "")
        elif tok_s:
            text += f" · {tok_s:g} tok/s"
    elif state == "loading":
        text = f"✦ loading {int((st.get('progress') or 0) * 100)}%"
    elif state == "error":
        text = "✦ error"
    else:
        text = "✧ idle"
    if s.get("apps"):
        text += f" · ⇄ {s['apps']}"
    tip = [f"Talos · {state}" + (f" · {model}" if model else "")]
    if st.get("phase") and state == "loading":
        tip.append(st["phase"])
    for a in act[:8]:
        tip.append(f"{a.get('user') or a.get('app')}: {a.get('live_tokens') or 0} tokens"
                   + (f" at {a['live_tok_s']} tok/s" if a.get("live_tok_s") else ""))
    if s.get("names"):
        tip.append("connected: " + ", ".join(s["names"]))
    return {"text": text, "tooltip": "\n".join(tip), "class": state, "alt": state,
            "percentage": int((st.get("progress") or 0) * 100)}
