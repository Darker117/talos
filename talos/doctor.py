"""Talos doctor: checks everything a model needs to run, and fixes what it can by itself.

Each check returns {name, ok, detail, fixed}. `fixed` says what Talos did about a failed check; a check
with ok False and no `fixed` needs the user, and its detail says what to do.
"""

from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from . import backend, config, hardware, models, net, paths
from .hardware import GB


def run(fix: bool = True, engine: Any = None, downloads: Any = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, fixed: str | None = None) -> None:
        out.append({"name": name, "ok": ok, "detail": detail, "fixed": fixed})

    hw = hardware.probe()
    rec = backend.recommended_variant(hw)

    # 1. the engine is installed and starts
    b = backend.active()
    if not b:
        fixed = None
        ist = backend.install_status()
        if ist["active"]:
            fixed = f"downloading llama.cpp ({ist['variant']}) now; it takes a minute"
        elif fix:
            backend.install(rec)
            fixed = f"downloading llama.cpp ({rec}) now; it takes a minute"
        add("Engine", False, "llama.cpp is not installed", fixed)
    else:
        ver = ""
        try:
            ver = backend.version(b["exe"])
        except Exception:
            pass
        missing = backend.missing_libs(b["exe"])
        if missing:
            hint = backend.install_hint(missing)
            add("Engine", False, f"llama.cpp {b['variant']} needs {', '.join(missing)}, which this PC doesn't have"
                + (f": {hint}" if hint else ""))
        elif ver:
            add("Engine", True, f"llama.cpp {b['variant']} {ver}")
        elif b["source"] == "custom":
            fixed = None
            if fix:
                config.update({"backend_path": ""})
                nb = backend.active()
                fixed = "stopped using it" + (f"; Talos uses llama.cpp {nb['variant']} {nb['version']} instead" if nb else "")
            add("Engine", False, f"the custom engine at {b['exe']} won't start", fixed)
        else:
            fixed = None
            if fix and not backend.install_status()["active"]:
                backend.install(b["variant"] if b["variant"] in backend.VARIANTS else rec)
                fixed = "the engine would not start, so Talos is reinstalling it"
            add("Engine", False, f"llama.cpp {b['variant']} would not start", fixed)

    # 2. the engine can see the GPU (the engine Talos uses now, after any fix above)
    b = backend.active()
    gpus = [g for g in hw.gpus if g.vram_total > 0]
    if not gpus:
        add("GPU", True, "no GPU found: models run on the CPU, which is slower but works")
    elif backend.install_status()["active"]:
        add("GPU", True, "checked again once the engine download above finishes")
    elif b and backend.sees_gpu(b["exe"]):
        names = ", ".join(d["desc"] for d in backend.devices(b["exe"]) if not d["name"].upper().startswith("CPU"))
        add("GPU", True, f"{names} ({gpus[0].vendor.upper()}, {b['variant']} build)")
    else:
        fixed = None
        if fix and not backend.install_status()["active"] and rec != (b or {}).get("variant"):
            backend.install(rec)
            fixed = f"installing the {rec} build, which works with your {gpus[0].vendor.upper()} GPU"
        add("GPU", False, "the engine can't see your GPU. Updating the graphics driver usually fixes this.", fixed)
    want = config.get("backend_variant") or "auto"
    if b and want not in ("auto", b["variant"]) and backend.NOTES:  # Talos is overriding the chosen build
        add("Engine choice", True, backend.NOTES[-1]["text"], None)

    # 3. room for models
    try:
        free = shutil.disk_usage(config.models_dir()).free
        add("Disk space", free > 20 * GB, f"{free / GB:.0f} GB free on the models drive"
            + ("" if free > 20 * GB else ". Free some space or choose another models folder in Settings."))
    except OSError as e:
        add("Disk space", False, f"the models folder is not reachable: {e}. Pick another one in Settings.")

    # 4. downloads that stopped
    if downloads is not None:
        stuck = [j for j in downloads.jobs.values() if j.state in ("error", "paused")]
        if stuck:
            if fix:
                for j in stuck:
                    downloads.resume(j.id)
            add("Downloads", not fix, f"{len(stuck)} download(s) had stopped",
                "resumed them" if fix else None)
        else:
            add("Downloads", True, "nothing stuck")

    # 5. model files still present
    dead = [e for e in models.externals() if not Path(e).exists()]
    if dead:
        fixed = None
        if fix:
            keep = [e for e in models.externals() if Path(e).exists()]
            models._external_file().write_text(__import__("json").dumps(keep, indent=1), encoding="utf-8")
            fixed = f"removed {len(dead)} model file(s) from the list that no longer exist"
        add("Model files", False, f"{len(dead)} added model file(s) were moved or deleted", fixed)
    else:
        broken = [m for m in models.scan() if not m["complete"] and not m.get("downloading")]
        add("Model files", not broken, "all present" if not broken else
            f"{len(broken)} model(s) are missing parts: " + ", ".join(m["name"] for m in broken[:3]))

    # 6. Hugging Face reachable (for downloads and search)
    try:
        net.get_json(f"{net.HF}/api/models?limit=1", ttl=0)
        add("Hugging Face", True, "reachable")
    except Exception as e:
        add("Hugging Face", False, f"not reachable ({net.http_error_text(e)}). Downloads and search need the internet; "
                                   "installed models still work.")

    # 7. the engine itself
    if engine is not None:
        st = engine.status()
        if st["state"] == "error":
            fixed = None
            last = config.get("last_model")
            if fix and last and models.find(last):
                try:
                    engine.load(last)
                    fixed = "loading the model again; Talos repairs what it can while it loads"
                except Exception:
                    pass
            add("Model", False, (st.get("error") or "the last load failed").splitlines()[0], fixed)
        elif st["state"] == "ready":
            add("Model", True, f"{st['model']['name']} is running")
        else:
            add("Model", True, "no model loaded" if st["state"] == "idle" else st["state"])

    # 7b. Linux: what the GPU engines need from the system
    if sys.platform.startswith("linux"):
        vk = bool(glob.glob("/usr/lib*/libvulkan.so.1") + glob.glob("/usr/lib/*/libvulkan.so.1"))
        add("Vulkan", vk, "Vulkan loader found" if vk else
            "no Vulkan loader: AMD and Intel GPUs need it (Debian/Ubuntu: libvulkan1 mesa-vulkan-drivers · "
            "Fedora: vulkan-loader · Arch: vulkan-icd-loader)")
        if os.path.exists("/dev/kfd"):
            ok_kfd = os.access("/dev/kfd", os.R_OK | os.W_OK)
            add("ROCm access", ok_kfd, "this user can use the AMD compute driver" if ok_kfd else
                "this user can't open /dev/kfd (ROCm and vLLM need it): sudo usermod -aG render,video $USER, then log out and in")
        dri = [d for d in glob.glob("/dev/dri/renderD*")   # real GPUs only (not WSL's or a VM's virtual device)
               if os.path.exists(f"/sys/class/drm/{os.path.basename(d)}/device/vendor")]
        if dri and not any(os.access(d, os.R_OK | os.W_OK) for d in dri):
            add("GPU access", False, "this user can't open the GPU (/dev/dri): sudo usermod -aG render,video $USER, "
                                     "then log out and in")

    # 8. Talos itself is current (never installs here: /update does that when you say so)
    from . import update
    b = update.build_info()
    if not paths.installed():
        add("Talos", True, f"{b['version']} running from source (git pull updates it)")
    else:
        try:
            u = update.check()
            if u["available"]:
                add("Talos", True, f"{b['version']} · {u['latest']['version']} is out on the {u['channel']} channel: "
                                   "/update now installs it")
            else:
                add("Talos", True, f"{b['version']} is the newest on the {u['channel']} channel")
        except update.UpdateError as e:
            add("Talos", False, f"{b['version']} · couldn't check for updates: {e}")
    return out
