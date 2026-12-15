"""vLLM serving engine for multi-user deployments.

llama.cpp is Talos's default: it runs anything on anything by tiering weights
across VRAM, RAM and SSD. vLLM is the choice when several people share one
GPU server: continuous batching and paged attention serve many concurrent
requests far more efficiently.

vLLM has no official native Windows build, so Talos launches it one of four ways:
  native   `vllm` on PATH (Linux, or a community Windows build)
  wsl      inside WSL2 on Windows (NVIDIA GPUs are passed through)
  docker   the official container (vllm/vllm-openai for NVIDIA, rocm/vllm for AMD on Linux)
  external an existing vLLM server, by URL
"""

from __future__ import annotations

import json
import math
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any

from . import config, hardware, hub, net
from .hardware import GB, NO_WINDOW

DOCKER_IMAGES = {"nvidia": "vllm/vllm-openai:latest", "amd": "rocm/vllm:latest"}
CONTAINER = "talos-vllm"


def _run(cmd: list[str], timeout: float = 20) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)
    raw = (r.stdout or b"") + (r.stderr or b"")
    text = raw.decode("utf-16-le", "ignore") if raw[:2] in (b"\xff\xfe",) or b"\x00" in raw[:40] else \
        raw.decode("utf-8", "replace")
    return r.returncode, text.replace("\x00", "")


def detect() -> dict[str, Any]:
    """Which vLLM launchers work here, and which GPUs vLLM can use."""
    hw = hardware.probe()
    report = hardware.vendor_report(hw)
    out: dict[str, Any] = {"gpus": report, "native": None, "wsl": None, "docker": None,
                           "external": config.get("vllm_url") or None, "platform": sys.platform}
    exe = shutil.which("vllm")
    if exe:
        code, text = _run([exe, "--version"], 60)
        out["native"] = {"exe": exe, "version": text.strip().splitlines()[-1] if code == 0 and text.strip() else ""}
    if sys.platform == "win32" and shutil.which("wsl"):
        code, text = _run(["wsl", "-l", "-q"])
        distros = [d.strip() for d in text.splitlines() if d.strip() and "docker-desktop" not in d.lower()]
        if code == 0 and distros:
            distro = config.get("vllm_wsl_distro") or distros[0]
            c2, t2 = _run(["wsl", "-d", distro, "--", "bash", "-lc",
                           "command -v vllm >/dev/null && vllm --version 2>/dev/null | tail -1"], 90)
            out["wsl"] = {"distros": distros, "distro": distro, "vllm": t2.strip() if c2 == 0 and t2.strip() else None}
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
    if d.get("native"):
        return "native"
    if (d.get("wsl") or {}).get("vllm"):
        return "wsl"
    if (d.get("docker") or {}).get("running"):
        return "docker"
    return None


# --------------------------------------------------------------------------- planning

def _repo_config(repo: str) -> dict[str, Any]:
    try:
        with net.open_url(hub.resolve_url(repo, "config.json"), timeout=30) as r:
            cfg = json.loads(r.read().decode("utf-8"))
        return cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg
    except Exception:
        return {}


def plan(repo: str, ctx: int, users: int) -> dict[str, Any]:
    """Will this model serve `users` concurrent requests of `ctx` tokens on this machine?"""
    hw = hardware.probe()
    files = hub.repo_tree(repo)
    weights = sum(f["size"] for f in files if f["path"].endswith(".safetensors"))
    if not weights:
        weights = sum(f["size"] for f in files if f["path"].endswith((".bin", ".pt")))
    cfg = _repo_config(repo)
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

    report = hardware.vendor_report(hw)
    usable = [g for g, r in zip(hw.gpus, report) if r.get("vllm_ok")]
    n_gpu = len(usable)
    tp = 1 << int(math.log2(n_gpu)) if n_gpu else 0       # tensor parallel must divide heads: use a power of two
    vram = sum(g.vram_total for g in usable[:tp]) if tp else 0
    util = float(config.get("vllm_gpu_util") or 0.9)
    act = int(1.5 * GB) * max(1, tp)
    usable_vram = vram * util - act
    kv_need_one = per_tok * ctx
    offload = max(0, weights + kv_need_one - usable_vram)
    offload_gb = math.ceil(offload / GB) if offload > 0 else 0
    kv_budget = max(0, usable_vram - (weights - offload_gb * GB))
    max_seqs = int(kv_budget // kv_need_one) if kv_need_one else 0
    problems = []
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
        "problems": problems, "gpu_vendor": usable[0].vendor if usable else None,
    }


def build_command(launcher: str, model: str, port: int, p: dict[str, Any]) -> list[str]:
    args = ["--host", "0.0.0.0" if launcher in ("wsl", "docker") else "127.0.0.1",
            "--port", "8000" if launcher == "docker" else str(port),
            "--max-model-len", str(p["ctx"]), "--max-num-seqs", str(max(1, p["users"])),
            "--gpu-memory-utilization", str(config.get("vllm_gpu_util") or 0.9),
            "--enable-prefix-caching", "--served-model-name", model]
    if p.get("tp", 1) > 1:
        args += ["--tensor-parallel-size", str(p["tp"])]
        if p.get("experts"):
            args += ["--enable-expert-parallel"]
    if p.get("cpu_offload_gb"):
        args += ["--cpu-offload-gb", str(p["cpu_offload_gb"])]
    if config.get("vllm_kv_fp8"):
        args += ["--kv-cache-dtype", "fp8"]
    if config.get("vllm_trust_remote_code"):
        args += ["--trust-remote-code"]
    token = config.get("hf_token")
    if launcher == "native":
        return ["vllm", "serve", model, *args]
    if launcher == "wsl":
        # HF_TOKEN reaches WSL through WSLENV (set by the runtime), never on the command line.
        cmd = f"exec vllm serve {shlex.quote(model)} " + " ".join(shlex.quote(a) for a in args)
        distro = config.get("vllm_wsl_distro")
        return ["wsl", *(["-d", distro] if distro else []), "--", "bash", "-lc", cmd]
    if launcher == "docker":
        vendor = p.get("gpu_vendor") or "nvidia"
        image = config.get("vllm_image") or DOCKER_IMAGES.get(vendor, DOCKER_IMAGES["nvidia"])
        dev = ["--gpus", "all"] if vendor == "nvidia" else ["--device", "/dev/kfd", "--device", "/dev/dri",
                                                            "--group-add", "video"]
        envs = ["-e", "HF_TOKEN"] if token else []
        return ["docker", "run", "--rm", "--name", CONTAINER, *dev, "--ipc=host", "-p", f"127.0.0.1:{port}:8000",
                "-v", "talos-hf-cache:/root/.cache/huggingface", *envs, image, "--model", model, *args]
    raise ValueError(f"unknown launcher {launcher}")


def stop(launcher: str, port: int) -> None:
    if launcher == "docker":
        _run(["docker", "stop", "-t", "5", CONTAINER], 30)
    elif launcher == "wsl":
        distro = config.get("vllm_wsl_distro")
        _run(["wsl", *(["-d", distro] if distro else []), "--", "pkill", "-f", f"vllm serve.*--port {port}"], 20)


def is_repo_id(s: str) -> bool:
    return bool(re.match(r"^[\w.-]+/[\w.-]+$", s))
