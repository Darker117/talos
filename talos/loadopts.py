"""Model load settings, LM Studio style: every llama.cpp load option, remembered per model.

A setting the user leaves alone is not stored: Talos keeps planning it (and the global default in
Settings still applies). A stored setting always wins over the plan, except where a load fails and the
self-repair has to change it to get the model running; the repair says so.
"""

from __future__ import annotations

from typing import Any

from . import config, gguf

KV_TYPES = ["f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl"]

# key, label, group, kind, extra. kind: int | float | select | bool. "auto" (or empty) = Talos decides.
SCHEMA: list[dict[str, Any]] = [
    # ---- context
    {"key": "ctx", "label": "Context length", "group": "Context", "kind": "int", "min": 512,
     "help": "Tokens the model can see at once. More context needs more memory for the KV cache."},
    {"key": "users", "label": "Max concurrent predictions", "group": "Context", "kind": "int", "min": 1, "max": 64,
     "help": "Requests answered at the same time (llama.cpp slots). Each one gets the full context."},
    {"key": "kv_unified", "label": "Unified KV cache", "group": "Context", "kind": "select",
     "choices": ["auto", "on", "off"],
     "help": "One KV cache shared by all concurrent predictions instead of one each."},
    # ---- GPU
    {"key": "use_gpu", "label": "Use the GPU", "group": "GPU offload", "kind": "bool", "default": True,
     "help": "Off runs the whole model on the processor."},
    {"key": "gpu_layers", "label": "GPU offload (layers)", "group": "GPU offload", "kind": "int", "min": 0,
     "max_fact": "n_layer",
     "help": "How many layers go on the GPU (the last ones first, as llama.cpp does). Auto: Talos fits as many "
             "as it can and places experts by itself."},
    {"key": "cpu_moe_layers", "label": "Force expert weights onto CPU (first N layers)", "group": "GPU offload",
     "kind": "int", "min": 0, "max_fact": "n_layer", "moe": True,
     "help": "Keeps the experts of the first N layers in RAM and the rest on the GPU, like --n-cpu-moe. "
             "Auto: Talos picks which experts stay on the GPU."},
    {"key": "moe_cache", "label": "MoE expert cache in VRAM", "group": "GPU offload", "kind": "select",
     "choices": ["auto", "on", "off"], "moe": True,
     "help": "Strata-style: all experts stay in RAM and a VRAM cache keeps the ones in use. Auto compares it with "
             "a fixed split and picks the faster. With your own GPU layers, auto means off."},
    {"key": "kv_offload", "label": "Offload KV cache to GPU memory", "group": "GPU offload", "kind": "bool",
     "default": True, "help": "Off keeps the KV cache in RAM: more room for weights on the GPU, slower answers."},
    {"key": "flash_attn", "label": "Flash attention", "group": "GPU offload", "kind": "select",
     "choices": ["auto", "on", "off"], "help": "Faster and leaner attention. A quantised V cache needs it on."},
    {"key": "split_mode", "label": "Multi-GPU split", "group": "GPU offload", "kind": "select",
     "choices": ["auto", "layer", "row", "none"], "multi_gpu": True,
     "help": "How several GPUs share the model: whole layers each, rows of each layer, or one GPU only."},
    {"key": "main_gpu", "label": "Main GPU", "group": "GPU offload", "kind": "int", "min": 0, "multi_gpu": True,
     "help": "The GPU for the scratch buffers, or the only one with split none."},
    # ---- KV cache
    {"key": "kv_type", "label": "K cache quantization", "group": "KV cache", "kind": "select",
     "choices": ["auto"] + KV_TYPES,
     "help": "Smaller types fit longer contexts in less memory at a small cost in quality. Auto: f16, or q8_0 "
             "when that is what makes the model fit."},
    {"key": "kv_type_v", "label": "V cache quantization", "group": "KV cache", "kind": "select",
     "choices": ["auto"] + KV_TYPES, "help": "Auto: the same as the K cache."},
    # ---- CPU & batching
    {"key": "threads", "label": "CPU thread pool size", "group": "CPU & batching", "kind": "int", "min": 1,
     "help": "Threads for generating. Auto: one per physical core."},
    {"key": "threads_batch", "label": "Prompt processing threads", "group": "CPU & batching", "kind": "int",
     "min": 1, "help": "Threads for reading the prompt. Auto: same as above."},
    {"key": "batch", "label": "Evaluation batch size", "group": "CPU & batching", "kind": "int", "min": 32,
     "help": "Prompt tokens handed to the engine at once (-b)."},
    {"key": "ubatch", "label": "Physical batch size", "group": "CPU & batching", "kind": "int", "min": 32,
     "help": "Prompt tokens computed in one pass (-ub). Bigger is faster for prompts over RAM experts and "
             "uses more GPU memory."},
    # ---- memory
    {"key": "mlock", "label": "Keep model in memory", "group": "Memory", "kind": "select",
     "choices": ["auto", "on", "off"], "help": "Locks the weights in RAM so Windows can't page them out."},
    {"key": "mmap", "label": "Try mmap()", "group": "Memory", "kind": "select", "choices": ["auto", "on", "off"],
     "help": "Memory-maps the model file. Off copies the weights into RAM, which a model bigger than RAM can't do."},
    {"key": "gpu_reserve_gb", "label": "Keep free per GPU (GB)", "group": "Memory", "kind": "float", "min": 0,
     "help": "Room Talos leaves for other apps and the screen."},
    {"key": "ram_reserve_gb", "label": "Keep free RAM (GB)", "group": "Memory", "kind": "float", "min": 0,
     "help": "Auto: the larger of 4 GB and 12% of RAM."},
    # ---- model
    {"key": "experts_used", "label": "Number of experts", "group": "Model", "kind": "int", "min": 1,
     "max_fact": "n_expert", "moe": True,
     "help": "Experts each token uses. Fewer is faster and less accurate. Auto: what the model was trained with."},
    {"key": "rope_freq_base", "label": "RoPE frequency base", "group": "Model", "kind": "float", "min": 0,
     "help": "Auto: from the model. Change it only to stretch a model past its trained context."},
    {"key": "rope_freq_scale", "label": "RoPE frequency scale", "group": "Model", "kind": "float", "min": 0,
     "help": "Auto: from the model. 0.5 doubles the usable context, at some loss in quality."},
    {"key": "rope_scaling", "label": "RoPE scaling", "group": "Model", "kind": "select",
     "choices": ["auto", "none", "linear", "yarn"], "help": "Auto: from the model."},
    {"key": "seed", "label": "Seed", "group": "Model", "kind": "int", "min": -1,
     "help": "Same seed and settings give the same answers. Auto (-1): random."},
    {"key": "reasoning", "label": "Thinking", "group": "Model", "kind": "select", "choices": ["auto", "on", "off"],
     "help": "Whether a reasoning model thinks before answering, where its chat template supports it."},
    {"key": "swa_full", "label": "Full-size sliding-window cache", "group": "Model", "kind": "bool",
     "default": False, "help": "For sliding-window models (Gemma and others): better reuse of long prompts, more memory."},
    {"key": "vision", "label": "Vision (mmproj)", "group": "Model", "kind": "bool", "default_setting": "vision",
     "help": "Load the vision projector next to the model so it can see images."},
    {"key": "speculative", "label": "Speculative decoding (drafter)", "group": "Model", "kind": "bool",
     "default_setting": "speculative", "help": "Use a drafter model next to the weights to answer faster."},
]
KEYS = {o["key"]: o for o in SCHEMA}
# global defaults in Settings that a model's own setting replaces
GLOBAL = ("ctx", "users", "kv_type", "threads", "mlock", "moe_cache", "gpu_reserve_gb", "ram_reserve_gb",
          "vision", "speculative")


def clean(values: dict[str, Any]) -> dict[str, Any]:
    """Only the settings the user chose, as the right types. "auto" / empty drops a setting. Raises ValueError."""
    out: dict[str, Any] = {}
    for k, v in (values or {}).items():
        o = KEYS.get(k)
        if o is None or v is None or (isinstance(v, str) and v.strip().lower() in ("", "auto", "default")):
            continue
        kind = o["kind"]
        try:
            if kind == "int":
                v = int(float(v))
            elif kind == "float":
                v = float(v)
            elif kind == "bool":
                v = v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "on", "yes")
            else:
                v = str(v).strip().lower()
                if v not in o["choices"]:
                    raise ValueError(f"{o['label']}: pick one of {', '.join(o['choices'])}")
        except (TypeError, ValueError) as e:
            if isinstance(e, ValueError) and str(e).startswith(o["label"]):
                raise
            raise ValueError(f"{o['label']}: {v!r} is not a {'number' if kind in ('int', 'float') else kind}") from None
        if kind in ("int", "float"):
            if "min" in o and v < o["min"]:
                raise ValueError(f"{o['label']} must be at least {o['min']}")
            if "max" in o and v > o["max"]:
                raise ValueError(f"{o['label']} can be at most {o['max']}")
        out[k] = v
    return out


def saved(model_id: str) -> dict[str, Any]:
    """The settings stored for this model (empty when the user never changed any)."""
    try:
        return clean((config.get("model_settings") or {}).get(model_id) or {})
    except ValueError:
        return {}


def save(model_id: str, values: dict[str, Any]) -> dict[str, Any]:
    vals = clean(values)
    allm = dict(config.get("model_settings") or {})
    if vals:
        allm[model_id] = vals
    else:
        allm.pop(model_id, None)
    config.update({"model_settings": allm})
    return vals


def merged(model_id: str, overrides: dict[str, Any] | None) -> dict[str, Any]:
    """What a load uses: the model's stored settings, then this one load's settings on top."""
    try:
        extra = clean(overrides or {})
    except ValueError:
        extra = {}
    # repairs and internal keys (gpu_max_buffer, load_mode...) pass through untouched
    rest = {k: v for k, v in (overrides or {}).items() if k not in KEYS}
    return {**saved(model_id), **extra, **rest}


def facts(path: str) -> dict[str, Any]:
    """What the form needs to know about the model: layers, experts, trained context."""
    try:
        mi = gguf.read_local(path)
    except Exception:
        return {}
    return {"arch": mi.arch, "n_layer": mi.n_layer, "n_expert": mi.n_expert, "n_expert_used": mi.n_expert_used,
            "n_ctx_train": mi.n_ctx_train, "moe": bool(mi.n_expert)}


def defaults() -> dict[str, Any]:
    """The global Settings values a model falls back to (shown as the placeholder of an empty field)."""
    cfg = config.load()
    d = {k: cfg.get(k) for k in GLOBAL}
    for o in SCHEMA:
        if "default" in o:
            d.setdefault(o["key"], o["default"])
        if "default_setting" in o:
            d[o["key"]] = cfg.get(o["default_setting"])
    return d


def describe(model: dict[str, Any], gpus: int = 1) -> dict[str, Any]:
    f = facts(model["path"])
    schema = [o for o in SCHEMA if (not o.get("moe") or f.get("moe")) and (not o.get("multi_gpu") or gpus > 1)]
    return {"model": model["id"], "name": model.get("name") or model["id"], "schema": schema,
            "saved": saved(model["id"]), "defaults": defaults(), "facts": f}
