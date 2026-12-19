"""User settings, stored as JSON in the app folder."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from . import paths

DEFAULTS: dict[str, Any] = {
    # storage
    "models_dir": "",            # empty = <app dir>/models
    "hf_token": "",              # for gated repos; only ever sent to huggingface.co
    # server
    "host": "127.0.0.1",
    "port": 8420,
    "api_key": "",               # required for /v1 when host is not loopback
    # local inference server (LM Studio style): its own port, inference endpoints only
    "server_autostart": True,    # start it with Talos
    "server_port": 1234,
    "server_lan": False,         # listen on the local network instead of this PC only
    "server_auth": False,        # require server_key
    "server_key": "",            # its own key: never unlocks the management API
    "server_users": [],          # people with their own key: {id, name, hash, hint, created, enabled}
    "server_cors": False,        # let browser / Electron apps on other origins call it
    "server_jit": True,          # a request naming an installed model loads it
    "server_idle_ttl": 60,       # minutes before an idle just-in-time model is unloaded (0 = never)
    # backend
    "backend_path": "",          # explicit llama-server executable (advanced)
    "backend_variant": "auto",   # auto | vulkan | cuda-13.5 | cuda-12.4 | rocm | cpu
    # engine defaults
    "ctx": 16384,
    "kv_type": "auto",           # auto | f16 | q8_0 | q4_0
    "gpu_reserve_gb": 0.75,      # VRAM left free per GPU
    "ram_reserve_gb": 0,         # 0 = auto (max(4 GB, 12 % of RAM))
    "threads": 0,                # 0 = physical cores
    "mlock": "auto",             # auto | on | off
    "find_other_apps": True,
    "update_channel": "",        # "" = the channel this build came from; "main" or "dev"
    "update_check": True,        # look for a new Talos every few hours (never installs by itself)
    "github_token": "",          # dev channel access for testers (classic token, repo scope); else the gh sign-in is borrowed     # list GGUFs from LM Studio, Ollama, HF cache, Jan, GPT4All, Downloads
    "vision": True,              # load the vision projector (mmproj) next to a model so it can see images
    "speculative": True,         # use a drafter model when one sits next to the weights
    "warm_ram": True,            # pre-read the RAM tier into the page cache after load
    "max_retries": 3,            # automatic re-plans after an out-of-memory start
    "moe_cache": "auto",         # auto | on | off: llama.cpp VRAM cache of hot experts (Strata host tier)
    "resume_downloads": True,    # carry on interrupted downloads when Talos starts
    "download_connections": 8,   # parallel connections per download (1-16); 8 is fastest on HF's CDN
    "self_repair": True,
    "model_settings": {},        # per-model load settings chosen in the window (LM Studio style), by model id         # read the log after a failed load, fix what it says and retry
    # serving
    "engine": "llamacpp",        # llamacpp (tiered, any hardware) | vllm (multi-user, GPU servers)
    "users": 1,                  # concurrent requests to serve (llama.cpp slots / vLLM max-num-seqs)
    "vllm_launcher": "auto",     # auto | managed | native | wsl | docker | external
    "vllm_channel": "release",   # release | nightly: which vLLM "Set up vLLM" installs (nightly: CUDA 13 and ROCm)
    "vllm_url": "",              # external vLLM server, e.g. http://gpu-box:8000
    "vllm_wsl_distro": "",       # empty = default WSL distro
    "vllm_image": "",            # empty = vendor default (vllm/vllm-openai, rocm/vllm)
    "vllm_gpu_util": 0.90,
    "vllm_kv_fp8": False,
    "vllm_trust_remote_code": False,
    "vllm_extra_args": "",       # more `vllm serve` flags, e.g. --tool-call-parser hermes --enable-auto-tool-choice
    "vllm_cpu_kv_gb": 4,         # KV cache size for vLLM's CPU build
    "vllm_max_seqs": 0,          # most requests vLLM runs at once; 0 = vLLM decides from the memory it has
    "notify": True,              # desktop notifications (Linux: notify-send -> mako/dunst/swaync)
    # generation defaults
    "temperature": None,         # None = model card default
    "system_prompt": "",
    # ui
    "skin": "twilight",          # twilight (violet/blue, ASCII galaxy) | bronze | ember | aegean | graphite | parchment
    "check_updates": True,
    "auto_backend": True,        # first run: fetch the llama.cpp build that suits this GPU
    "catalog_url": "",           # optional remote catalog JSON to merge
    "last_model": "",
    "autoload_last": False,
}

_lock = threading.RLock()
_cache: dict[str, Any] | None = None


def _file() -> Path:
    return paths.app_dir() / "config.json"


def load() -> dict[str, Any]:
    global _cache
    with _lock:
        if _cache is None:
            data: dict[str, Any] = {}
            try:
                data = json.loads(_file().read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            merged = dict(DEFAULTS)
            merged.update({k: v for k, v in data.items() if k in DEFAULTS})
            _cache = merged
        return dict(_cache)


def get(key: str) -> Any:
    return load().get(key, DEFAULTS.get(key))


def update(changes: dict[str, Any]) -> dict[str, Any]:
    global _cache
    with _lock:
        cur = load()
        for k, v in changes.items():
            if k in DEFAULTS:
                cur[k] = v
        _cache = cur
        tmp = _file().with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        tmp.replace(_file())
        return dict(cur)


def models_dir() -> Path:
    d = get("models_dir")
    p = Path(d) if d else paths.app_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def public_view() -> dict[str, Any]:
    """Settings for the UI, with the token masked."""
    cfg = load()
    tok = cfg.get("hf_token") or ""
    cfg["hf_token"] = ("hf_…" + tok[-4:]) if tok else ""
    cfg["hf_token_set"] = bool(tok)
    gt = str(cfg.get("github_token") or "")
    cfg["github_token"] = ("…" + gt[-4:]) if gt else ""
    cfg["github_token_set"] = bool(gt)
    cfg["models_dir_resolved"] = str(models_dir())
    cfg.pop("server_users", None)  # people's keys (hashed) live behind /api/users only
    return cfg
