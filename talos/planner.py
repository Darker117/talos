"""Tier planner: decides where every tensor of a model lives.

Three tiers, fastest first:

  VRAM  attention, norms, routers, shared experts and the output head always
        come first (they are read for every token); then routed experts,
        layer by layer, until the GPU budget is used.
  RAM   the remaining routed experts, kept resident (and pre-read by the
        warm-up pass so the first tokens do not stall).
  SSD   what still does not fit is memory-mapped straight from NVMe. The OS
        page cache keeps the experts a conversation actually uses in RAM and
        evicts cold ones, so only cache misses touch the disk. Huge sparse
        lookup tables (DeepSeek Engram / per-layer embeddings) always live here:
        a token reads a few rows of them, never the whole table.

When the dense core fits on the GPU but the routed experts do not, a second placement is costed:
llama.cpp's MoE cache (`--moe-cache-mib`), where every routed expert stays in host memory (RAM, spilling
to memory-mapped / direct-I/O reads from the SSD) and a VRAM cache keeps the experts the conversation
actually uses. This is the "fits with a host tier" admission of Strata (github.com/ro99/strata). The
faster of the two estimates wins; on CUDA and ROCm the cache lookup runs inside the GPU graph.

The plan is turned into llama.cpp arguments (`-ngl`, `-ot` buffer overrides, MoE cache,
KV-cache type, mmap/repack flags) by `build_args`.
"""

from __future__ import annotations

import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

from .gguf import ModelInfo
from .hardware import GB, Hardware

MB = 1024 ** 2
_EXP = re.compile(r"^blk\.(\d+)\.(ffn_[a-z_]+_exps)\b")
_BLK = re.compile(r"^blk\.(\d+)\.")

KV_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32,
            "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}


# Hit rate of llama.cpp's MoE cache (LRFU/MQ eviction, #31233) against the share of the experts it holds,
# from the measurements in llama.cpp #30966 (Qwen3.8-Flash-Next: 10% -> 73%, 30% -> 93.5%).
_HIT = [(0.0, 0.0), (0.05, 0.55), (0.1, 0.73), (0.2, 0.86), (0.3, 0.935), (0.5, 0.975), (0.75, 0.995), (1.0, 1.0)]

# Per-MoE-layer synchronisation cost in seconds: (static CPU-expert split, MoE cache).
# "cuda" covers the CUDA and ROCm/HIP builds: the cache lookup runs inside the GPU graph (#33963) and host experts
# are pinned (#33612). "host" is Vulkan/SYCL, where each MoE layer round-trips to the host. Calibrated on a
# Radeon 8060S with Vulkan b13304 (granite-3.1-1b-a400m, half the expert bytes on the GPU): static 70 tok/s,
# MoE cache 100 tok/s (14.3 and 10 ms per token; the bandwidth terms explain about 3 ms of each).
SYNC = {"cuda": (0.00015, 0.00003), "host": (0.0011, 0.00036)}


def backend_family(variant: str) -> str:
    v = (variant or "").lower()
    return "cuda" if v.startswith(("cuda", "rocm", "hip")) else "host"


def cache_hit_rate(f: float) -> float:
    f = max(0.0, min(1.0, f))
    for (x0, y0), (x1, y1) in zip(_HIT, _HIT[1:]):
        if f <= x1:
            return y0 + (y1 - y0) * (f - x0) / (x1 - x0)
    return 1.0


def classify(name: str) -> tuple[str, int, str]:
    m = _EXP.match(name)
    if m:
        return "expert", int(m.group(1)), m.group(2)
    if name.startswith("per_layer_token_embd"):
        return "sparse", -1, "engram"
    if name.startswith("token_embd"):
        return "embed", -1, "token_embd"
    m = _BLK.match(name)
    if m:
        return "core", int(m.group(1)), "core"
    if name.startswith("output"):
        return "output", -1, "output"
    return "core", -1, "misc"


@dataclass
class PlanOptions:
    ctx: int = 16384
    kv_type: str = "auto"
    gpu_reserve_gb: float = 0.75
    ram_reserve_gb: float = 0.0
    threads: int = 0
    mlock: str = "auto"
    use_gpu: bool = True
    gpu_scale: float = 1.0               # < 1 after an out-of-memory retry
    kv_bytes_per_token: float = 0.0      # calibrated from a previous load (0 = estimate)
    compute_bytes: int = 0               # calibrated GPU compute buffer (0 = estimate)
    users: int = 1                       # parallel slots; each gets the full context
    backend: str = ""                    # llama.cpp build variant: cuda-13.5, vulkan, rocm, sycl, cpu...
    moe_cache: str = "auto"              # auto | on | off: llama.cpp's VRAM cache of hot experts
    moe_cache_ok: bool = False           # the backend has --moe-cache-mib and can see a GPU
    gpu_max_buffer: int = 0              # largest single GPU buffer the driver allows (Vulkan); 0 = no limit
    load_mode: str = ""                  # force llama.cpp's --load-mode (a self-repair sets "mmap")
    # LM Studio-style load settings. -1 / 0 / "" / "auto" = Talos decides.
    gpu_layers: int = -1                 # layers on the GPU (llama.cpp -ngl, last layers first)
    cpu_moe_layers: int = -1             # keep the experts of the first N layers on the CPU (like --n-cpu-moe)
    kv_type_v: str = ""                  # V cache type ("" = same as the K cache)
    kv_offload: bool = True              # KV cache on the GPU; False keeps it in RAM (-nkvo)
    flash_attn: str = "auto"             # auto | on | off
    batch: int = 0                       # logical batch size (-b)
    ubatch: int = 0                      # physical batch size (-ub)
    threads_batch: int = 0               # prompt-processing threads (-tb)
    rope_freq_base: float = 0.0          # 0 = from the model
    rope_freq_scale: float = 0.0         # 0 = from the model
    rope_scaling: str = ""               # none | linear | yarn, "" = from the model
    experts_used: int = 0                # active experts per token, 0 = from the model
    seed: int = -1                       # -1 = random
    kv_unified: str = "auto"             # auto | on | off: one KV cache shared by all parallel slots
    split_mode: str = ""                 # layer | row | none across several GPUs, "" = llama.cpp's default
    main_gpu: int = -1
    mmap: str = "auto"                   # auto | on | off ("Try mmap()"; off copies the weights into RAM)
    swa_full: bool = False               # full-size sliding-window cache
    reasoning: str = "auto"              # auto | on | off (thinking)


@dataclass
class Plan:
    model: str
    arch: str
    mode: str                            # gpu | hybrid | stream | cpu
    ctx: int
    kv_type: str
    ngl: int
    overrides: list[str]
    mmap: bool
    no_repack: bool
    mlock: bool
    threads: int
    ubatch: int
    tiers: dict[str, int]                # vram / ram / ssd / sparse bytes
    budgets: dict[str, int]
    kv_bytes: int
    compute_bytes: int
    estimate: dict[str, Any]
    layers: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)
    warm_ranges: list[tuple[str, int, int]] = field(default_factory=list)
    users: int = 1
    model_bytes: int = 0
    experts: int = 0
    experts_used: int = 0
    verdict: str = ""                    # fits | fits with a host tier | I/O dependent | cpu only (as in Strata)
    strategy: str = "static"             # static: whole layers' experts on the GPU · cache: MoE cache
    moe_cache_mib: int = 0
    moe_cache_share: float = 0.0
    backend: str = ""
    alternatives: dict[str, Any] = field(default_factory=dict)
    load_mode: str = ""                  # forced --load-mode, "" = Talos decides in build_args
    kv_type_v: str = ""                  # V cache type when it differs from kv_type
    batch: int = 0                       # logical batch size, 0 = Talos decides
    extra: dict[str, Any] = field(default_factory=dict)   # load settings that only become llama.cpp flags
    manual: bool = False                 # the user placed the layers (GPU layers / experts on CPU)

    def to_dict(self, with_ranges: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not with_ranges:
            d.pop("warm_ranges", None)
            d["warm_bytes"] = sum(r[2] for r in self.warm_ranges)
        return d


def kv_bytes_per_token(mi: ModelInfo, kv_type: str) -> float:
    bpe = KV_BYTES.get(kv_type, 2.0)
    n_layer = max(1, mi.n_layer)
    rank = mi.a("attention.kv_lora_rank")
    if rank:  # multi-head latent attention caches one compressed latent per token
        rope = int(mi.a("rope.dimension_count", 64) or 64)
        return n_layer * (int(rank) + rope) * bpe
    n_head = mi.a("attention.head_count", 32) or 32
    hkv = mi.a("attention.head_count_kv", n_head)
    head0 = n_head[0] if isinstance(n_head, list) and n_head else n_head
    hd = (mi.n_embd // max(1, int(head0 or 1))) if mi.n_embd else 128
    kl = int(mi.a("attention.key_length", hd) or hd)
    vl = int(mi.a("attention.value_length", hd) or hd)
    heads = sum(int(x) for x in hkv) if isinstance(hkv, list) else int(hkv or 8) * n_layer
    return heads * (kl + vl) * bpe


def _num(v: float) -> str:
    """A number as llama.cpp reads it: 1000000, not 1e+06."""
    v = float(v)
    return str(int(v)) if v.is_integer() else repr(v)


def _regex_layers(layers: list[int], all_layers: set[int]) -> str:
    if set(layers) >= all_layers:
        return r"\d+"
    return "(?:" + "|".join(str(x) for x in sorted(layers)) + ")"


def plan(mi: ModelInfo, hw: Hardware, opts: PlanOptions, model_id: str = "") -> Plan:
    warnings: list[str] = []
    n_layer = mi.n_layer or (1 + max((classify(t.name)[1] for t in mi.tensors), default=0))

    core = [0] * max(1, n_layer + 1)
    experts: dict[int, dict[str, int]] = {}
    expert_tensors: dict[tuple[int, str], list] = {}
    embed = output = sparse = misc = 0
    core_tensors: dict[int, list] = {}
    other_cpu_tensors: list = []
    for t in mi.tensors:
        kind, layer, sub = classify(t.name)
        if kind == "expert":
            experts.setdefault(layer, {}).setdefault(sub, 0)
            experts[layer][sub] += t.nbytes
            expert_tensors.setdefault((layer, sub), []).append(t)
        elif kind == "core" and layer >= 0:
            if layer >= len(core):
                core.extend([0] * (layer + 1 - len(core)))
            core[layer] += t.nbytes
            core_tensors.setdefault(layer, []).append(t)
        elif kind == "core":
            misc += t.nbytes
        elif kind == "embed":
            embed += t.nbytes
            other_cpu_tensors.append(t)
        elif kind == "output":
            output += t.nbytes
        elif kind == "sparse":
            sparse += t.nbytes
    if output == 0:  # tied embeddings: llama.cpp keeps an output copy next to the last layer
        output = embed
    core_total = sum(core) + misc
    expert_total = sum(sum(k.values()) for k in experts.values())
    expert_layers = set(experts)
    is_moe = expert_total > 0

    ctx = max(512, int(opts.ctx))
    if mi.n_ctx_train and ctx > mi.n_ctx_train:
        ctx = mi.n_ctx_train
        warnings.append(f"context capped at the model's trained length ({ctx})")

    gpus = [g for g in hw.gpus if opts.use_gpu and g.vram_total > 0]
    reserve = int(opts.gpu_reserve_gb * GB)
    raw_gpu = sum(max(0, int(min(g.vram_free or g.vram_total, g.vram_total) * opts.gpu_scale) - reserve)
                  for g in gpus)
    ubatch = 512
    if gpus and is_moe and expert_total > raw_gpu * 0.5:
        ubatch = 1024  # bigger micro-batches make prompt processing over CPU experts cheaper
    if opts.ubatch > 0:
        ubatch = int(opts.ubatch)

    def compute_est() -> int:
        if opts.compute_bytes:
            return opts.compute_bytes
        return int(0.45 * GB + mi.n_embd * ubatch * 4 * 16 + min(mi.n_vocab, 300_000) * 4 * 8)

    kv_type = opts.kv_type if opts.kv_type not in ("auto", "") else "f16"
    kv_v_fixed = opts.kv_type_v not in ("", "auto")

    users = max(1, int(opts.users or 1))

    def kv_total(kt: str, vt: str | None = None) -> int:
        vt = vt or (opts.kv_type_v if kv_v_fixed else kt)

        def per(t: str) -> float:
            return opts.kv_bytes_per_token * KV_BYTES.get(t, 2) / 2 if opts.kv_bytes_per_token else kv_bytes_per_token(mi, t)
        return int((per(kt) + per(vt)) / 2 * ctx * users)

    compute = compute_est() if gpus else int(0.4 * GB)
    kvb = kv_total(kv_type)
    kv_gpu = (lambda b: b) if opts.kv_offload else (lambda b: 0)   # -nkvo keeps the KV cache in RAM
    if gpus and opts.kv_type in ("auto", "") and opts.kv_offload:
        if raw_gpu - kvb - compute < core_total + output and raw_gpu - kv_total("q8_0") - compute > (raw_gpu - kvb - compute):
            kv_type = "q8_0"
            kvb = kv_total(kv_type)
            if raw_gpu - kvb - compute < core_total + output:
                warnings.append("KV cache quantised to q8_0 to make room for the model")
    kv_type_v = opts.kv_type_v if kv_v_fixed else kv_type
    if kv_type_v not in ("f16", "bf16", "f32") and opts.flash_attn == "off":
        warnings.append(f"a {kv_type_v} V cache needs flash attention, which is off: llama.cpp may refuse to load")

    layer_core_gpu = [False] * n_layer
    expert_place: dict[tuple[int, str], str] = {}
    gpu_used = 0
    output_on_gpu = False

    budget = raw_gpu - kv_gpu(kvb) - compute if gpus else 0
    if not gpus or budget <= 0:
        mode, ngl = "cpu", 0
        if gpus:
            warnings.append("GPU memory too small for the context; running on CPU. Lower the context to use the GPU.")
    elif budget >= core_total + output:
        mode, ngl = "gpu", 999
        layer_core_gpu = [True] * n_layer
        output_on_gpu = True
        gpu_used = core_total + output
        remaining = budget - gpu_used
        for layer in sorted(experts):
            for sub in sorted(experts[layer], key=lambda s: experts[layer][s]):
                size = experts[layer][sub]
                if size <= remaining:
                    expert_place[(layer, sub)] = "vram"
                    remaining -= size
                    gpu_used += size
                else:
                    expert_place[(layer, sub)] = "cpu"
        if any(v == "cpu" for v in expert_place.values()):
            mode = "hybrid"
    else:
        # Not even the dense parts fit: offload the last K layers' dense weights.
        per_layer = max(1, core_total // max(1, n_layer))
        k = max(0, min(n_layer, int(budget // per_layer)))
        mode, ngl = ("hybrid" if k else "cpu"), k
        for i in range(n_layer - k, n_layer):
            layer_core_gpu[i] = True
        gpu_used = sum(core[i] for i in range(n_layer - k, n_layer))
        for key in expert_tensors:
            expert_place[key] = "cpu"
        warnings.append(f"only {k}/{n_layer} layers' attention fits on the GPU; expect slower prompt processing")
    for key in expert_tensors:
        expert_place.setdefault(key, "cpu")

    manual = bool(gpus) and (opts.gpu_layers >= 0 or opts.cpu_moe_layers >= 0)
    if manual:
        # The user's layout, as LM Studio does it: the last k layers on the GPU (llama.cpp -ngl), and the
        # experts of the first n layers kept on the CPU (--n-cpu-moe). Talos only estimates and warns.
        k = n_layer if opts.gpu_layers < 0 else max(0, min(n_layer, int(opts.gpu_layers)))
        layer_core_gpu = [i >= n_layer - k for i in range(n_layer)]
        output_on_gpu = k >= n_layer
        ngl = 999 if k >= n_layer else k
        gpu_used = sum(core[i] for i in range(n_layer) if layer_core_gpu[i]) + \
            ((output + misc) if output_on_gpu else 0)
        remaining = budget - gpu_used
        expert_place = {}
        for layer in sorted(experts):
            on_gpu = layer < n_layer and layer_core_gpu[layer]
            for sub in sorted(experts[layer], key=lambda s: experts[layer][s]):
                size = experts[layer][sub]
                if opts.cpu_moe_layers >= 0:
                    where = "vram" if on_gpu and layer >= opts.cpu_moe_layers else "cpu"
                else:
                    where = "vram" if on_gpu and size <= remaining else "cpu"
                if where == "vram":
                    remaining -= size
                    gpu_used += size
                expert_place[(layer, sub)] = where
        for key in expert_tensors:
            expert_place.setdefault(key, "cpu")
        mode = "cpu" if not k else "gpu" if k >= n_layer and all(v == "vram" for v in expert_place.values()) \
            else "hybrid"
        what = f"{k} of {n_layer} layers on the GPU"
        if opts.cpu_moe_layers >= 0 and is_moe:
            what += f", the experts of the first {min(n_layer, opts.cpu_moe_layers)} layers on the CPU"
        warnings[:] = [w for w in warnings if not w.startswith("only ")]
        warnings.append(f"your GPU offload settings: {what}")
        if gpu_used > budget:
            warnings.append(f"that puts {gpu_used / GB:.1f} GB on the GPU, more than the {max(0, budget) / GB:.1f} GB "
                            "free after the KV cache: the load may run out of memory")

    def cache_cap(place: dict[tuple[int, str], str]) -> int:
        """Largest MoE cache llama.cpp can allocate when no GPU buffer may exceed opts.gpu_max_buffer.

        llama-moe-cache.cpp caches the layers whose experts are all in host memory, groups them by tensor
        layout, splits the cache between groups by their size, and gives each group one buffer per expert
        tensor: that buffer is the cache size times the tensor's share of all cached experts."""
        if not opts.gpu_max_buffer:
            return expert_total
        groups: dict[tuple, dict[str, int]] = {}
        host = 0
        for layer in experts:
            if any(place[(layer, s)] != "cpu" for s in experts[layer]):
                continue
            ts = sorted((t for s in experts[layer] for t in expert_tensors[(layer, s)]), key=lambda t: t.name)
            g = groups.setdefault(tuple((t.name.split(".", 2)[-1], t.ttype, tuple(t.shape)) for t in ts), {})
            for t in ts:
                key = t.name.split(".", 2)[-1]
                g[key] = g.get(key, 0) + t.nbytes
                host += t.nbytes
        worst = max((v for g in groups.values() for v in g.values()), default=0)
        if not worst:
            return 0
        return int(opts.gpu_max_buffer * 0.9 * host / worst)  # 10% for the padding and spare slots

    family = backend_family(opts.backend)
    dense_gpu = gpu_used - sum(experts[k[0]][k[1]] for k, v in expert_place.items() if v == "vram")
    uma = any(g.integrated or g.shares_ram for g in gpus)

    def finish(place: dict[tuple[int, str], str], cache: int, mode: str) -> Plan:
        """RAM / SSD split, llama.cpp flags and speed estimate for one placement of the experts."""
        warn = list(warnings)
        gpu_bytes = dense_gpu + sum(experts[k[0]][k[1]] for k, v in place.items() if v == "vram") + cache
        ram_total = hw.ram_total
        ram_reserve = int(opts.ram_reserve_gb * GB) if opts.ram_reserve_gb else max(4 * GB, int(ram_total * 0.12))
        ram_budget = ram_total - ram_reserve
        if any(g.shares_ram for g in gpus):
            ram_budget -= gpu_bytes + (kv_gpu(kvb) if ngl else 0) + compute
        if mode == "cpu":
            ram_budget -= kvb + compute
        elif not opts.kv_offload:
            ram_budget -= kvb
        ram_budget = max(int(1 * GB), ram_budget)

        cpu_core = sum(core[i] for i in range(n_layer) if not layer_core_gpu[i]) + (0 if output_on_gpu else output) \
            + (misc if mode in ("cpu",) else 0)
        cpu_dense = cpu_core + embed
        ram_left = ram_budget - cpu_dense
        ram_used = min(cpu_dense, ram_budget)
        ssd = max(0, cpu_dense - ram_budget)
        warm: list[tuple[str, int, int]] = []
        tier_of: dict[tuple[int, str], str] = {}
        # dense CPU tensors first, then experts in layer order
        for layer in range(n_layer):
            if not layer_core_gpu[layer]:
                for t in core_tensors.get(layer, []):
                    warm.append((mi.files[t.file_index].location, t.offset, t.nbytes))
        for key in sorted(expert_tensors):
            if place[key] != "cpu":
                tier_of[key] = "vram"
                continue
            size = experts[key[0]][key[1]]
            if size <= ram_left:
                tier_of[key] = "ram"
                ram_left -= size
                ram_used += size
                for t in expert_tensors[key]:
                    warm.append((mi.files[t.file_index].location, t.offset, t.nbytes))
            else:
                tier_of[key] = "ssd"
                ssd += size

        cpu_bytes = ram_used + ssd
        streaming = ssd > 0
        if streaming:
            mode = "stream"

        # ---- flags
        # The MoE cache pins the memory-mapped host experts in place, so they must stay mapped (no repack).
        no_repack = bool(cache) or streaming or cpu_bytes > 0.4 * ram_total
        if cache and opts.mlock != "on":
            mlock = False
        elif opts.mlock == "on":
            mlock = not streaming
        elif opts.mlock == "off":
            mlock = False
        else:
            # Linux: pin the layers that run from RAM. With the whole model on the GPU only the token embeddings
            # stay there, and asking then would make llama.cpp read and lock a second copy of the weights in RAM
            mlock = (not streaming) and sys.platform.startswith("linux") and embed < cpu_bytes < 0.8 * ram_budget
        threads = opts.threads or max(1, hw.cores)

        overrides: list[str] = []
        cpu_sig: dict[frozenset, list[int]] = {}
        for layer in sorted(experts):
            subs = frozenset(s for s in experts[layer] if place[(layer, s)] == "cpu")
            if subs and ngl:
                cpu_sig.setdefault(subs, []).append(layer)
        all_subs = frozenset(s for layer in experts for s in experts[layer])
        for subs, layers_ in sorted(cpu_sig.items(), key=lambda kv: min(kv[1])):
            sub_re = r"ffn_[a-z_]+_exps" if subs >= all_subs else "(?:" + "|".join(sorted(subs)) + ")"
            overrides.append(rf"blk\.{_regex_layers(layers_, expert_layers)}\.{sub_re}\.=CPU")
        if sparse and ngl:
            overrides.append(r"per_layer_token_embd\.=CPU")

        # ---- speed estimate (decode, single stream): tau = sum over resources of bytes / bandwidth,
        # plus the per-layer synchronisation the chosen expert path costs on this backend.
        used = opts.experts_used if opts.experts_used > 0 else mi.n_expert_used
        frac = min(1.0, used / mi.n_expert) if (mi.n_expert and used) else 1.0
        exp_v = sum(experts[k[0]][k[1]] for k, v in tier_of.items() if v == "vram")
        exp_r = sum(experts[k[0]][k[1]] for k, v in tier_of.items() if v == "ram")
        exp_s = sum(experts[k[0]][k[1]] for k, v in tier_of.items() if v == "ssd")
        core_gpu = sum(core[i] for i in range(n_layer) if layer_core_gpu[i]) + (output if output_on_gpu else 0) \
            + (misc if ngl else 0)
        gbw = (sum(g.bandwidth_gbs for g in gpus) / len(gpus)) if gpus else 1.0
        split_s, cache_s = SYNC[family]
        share = hit = 0.0
        if cache:
            host_exp = max(1, expert_total - exp_v)
            f = cache / host_exp
            hit = cache_hit_rate(f)
            if not uma and f < 0.25:  # small cache on a PCIe card: the CPU computes most misses (llama.cpp #30966)
                share = round(min(0.9, max(0.0, 0.95 - 2.5 * f)), 2)
                hit *= 1 - 0.25 * share   # misses run on the CPU do not enter the cache
            hit = (exp_v + hit * host_exp) / max(1, expert_total)  # experts kept on the GPU always hit
            active = expert_total * frac
            miss = active * (1 - hit)
            link = (min(hw.ram_gbs, gbw) * 0.5e9) if uma else ((20e9 if family == "cuda" else 12e9))
            from_disk = miss * min(1.0, exp_s / max(1, expert_total) * 1.3)  # misses skew towards cold experts
            t_gpu = (core_gpu + active - miss * share) / (gbw * 0.7e9)
            t_ram = miss * (1 - share) / link + miss * share / (hw.ram_gbs * 0.6e9) + n_moe * cache_s
            t_ssd_lo, t_ssd_hi = from_disk * 0.6 / (hw.ssd_gbs * 0.8e9), from_disk * 1.4 / (hw.ssd_gbs * 0.8e9)
            note = ((f"decode estimate: {exp_v / max(1, expert_total):.0%} of the experts stay on the GPU and the MoE "
                     f"cache holds {f:.0%} of the rest" if exp_v else f"decode estimate: the MoE cache holds {f:.0%} of "
                     f"the experts") + f" (~{hit:.0%} expected hit rate); misses come from RAM"
                    + (", and from the SSD for cold experts" if exp_s else ""))
        else:
            n_split = sum(1 for layer in experts if any(place[(layer, s)] == "cpu" for s in experts[layer])) if ngl else 0
            t_gpu = (core_gpu + exp_v * frac) / (gbw * 0.7e9) if gpus else 0.0
            t_ram = (cpu_core + exp_r * frac) / (hw.ram_gbs * 0.6e9) + n_split * split_s
            ssd_read = exp_s * frac + (min(ssd, cpu_core) if ssd and cpu_core else 0)
            t_ssd_hi = ssd_read * 1.0 / (hw.ssd_gbs * 0.8e9)
            t_ssd_lo = ssd_read * 0.35 / (hw.ssd_gbs * 0.8e9)
            note = "decode estimate from memory bandwidth; SSD range assumes 35-100% expert cache misses"
        t_best = max(1e-4, t_gpu + t_ram + t_ssd_lo)
        t_worst = max(1e-4, t_gpu + t_ram + t_ssd_hi)
        times = {"gpu": t_gpu, "ram": t_ram, "ssd": (t_ssd_lo + t_ssd_hi) / 2}
        estimate = {
            "tok_s": round(2 / (t_best + t_worst), 2),
            "tok_s_high": round(1 / t_best, 2),
            "tok_s_low": round(1 / t_worst, 2),
            "bottleneck": max(times, key=times.get),
            "active_bytes": int(core_total + output + expert_total * frac),
            "note": note,
        }
        if cache:
            estimate["hit_rate"] = round(hit, 3)

        load_mode = opts.load_mode
        if opts.mmap == "off" and not load_mode:
            load_mode = "mlock" if mlock else "none"
            if cpu_bytes > ram_budget:
                warn.append("mmap is off, so llama.cpp copies the weights into RAM, and they don't fit there: "
                            "the load will fail. Turn mmap back on (auto) for a model this big")
        elif opts.mmap == "on" and not load_mode:
            load_mode = "mmap+mlock" if mlock else "mmap"
        if hw.disk_kind == "HDD" and streaming:
            warn.append("model streams from a hard disk; expect well under 1 token/s. Move models to an NVMe SSD.")
        if cache and exp_v:
            warn.append(f"{exp_v / GB:.1f} GB of experts stay on the GPU and a {cache / GB:.1f} GB MoE cache keeps the "
                        f"most-used of the rest; those stay in host memory"
                        f"{' and the cold ones stream from ' + hw.disk_kind if streaming else ''}")
        elif cache:
            warn.append(f"{cache / GB:.1f} GB MoE cache on the GPU keeps the most-used experts; all experts stay in "
                        f"host memory{' and the cold ones stream from ' + hw.disk_kind if streaming else ''}")
        elif streaming:
            warn.append(f"{ssd / GB:.1f} GB streams from {hw.disk_kind} on demand; hot experts stay cached in RAM")

        if mode == "cpu":
            verdict = "cpu only"
        elif streaming:
            verdict = "I/O dependent"
        elif cpu_bytes > embed:
            verdict = "fits with a host tier"
        else:
            verdict = "fits"

        dense_tier = "ram" if cpu_dense <= ram_budget else "ssd"
        layers = []
        for i in range(n_layer):
            layers.append({
                "layer": i,
                "core": "vram" if layer_core_gpu[i] else dense_tier,
                "experts": {s: tier_of.get((i, s), "ram") for s in sorted(experts.get(i, {}))},
                "expert_bytes": sum(experts.get(i, {}).values()),
                "core_bytes": core[i],
            })

        return Plan(
            model=model_id or mi.name, arch=mi.arch, mode=mode, ctx=ctx, kv_type=kv_type, ngl=ngl,
            overrides=overrides, mmap=True, no_repack=no_repack, mlock=mlock, threads=threads,
            ubatch=ubatch,
            tiers={"vram": int(gpu_bytes), "ram": int(ram_used), "ssd": int(ssd), "sparse": int(sparse)},
            budgets={"vram": int(max(0, budget)), "ram": int(ram_budget), "disk_free": hw.disk_free},
            kv_bytes=int(kvb), compute_bytes=int(compute), estimate=estimate, layers=layers,
            warnings=warn, warm_ranges=warm, users=users, model_bytes=mi.total_bytes,
            experts=mi.n_expert, experts_used=opts.experts_used if opts.experts_used > 0 else mi.n_expert_used,
            verdict=verdict, strategy="cache" if cache else "static",
            moe_cache_mib=int(cache // MB), moe_cache_share=share, backend=opts.backend, load_mode=load_mode,
            kv_type_v=kv_type_v if kv_type_v != kv_type else "", batch=max(0, int(opts.batch)),
            extra=extra, manual=manual,
        )

    extra = {k: v for k, v in (
        ("flash_attn", opts.flash_attn if opts.flash_attn in ("on", "off") else ""),
        ("kv_offload", None if opts.kv_offload else False),
        ("threads_batch", opts.threads_batch if opts.threads_batch > 0 else None),
        ("rope_freq_base", opts.rope_freq_base or None), ("rope_freq_scale", opts.rope_freq_scale or None),
        ("rope_scaling", opts.rope_scaling if opts.rope_scaling in ("none", "linear", "yarn") else ""),
        ("experts_used", opts.experts_used if opts.experts_used > 0 and is_moe else None),
        ("seed", opts.seed if opts.seed >= 0 else None),
        ("kv_unified", opts.kv_unified if opts.kv_unified in ("on", "off") else ""),
        ("split_mode", opts.split_mode if opts.split_mode in ("layer", "row", "none") else ""),
        ("main_gpu", opts.main_gpu if opts.main_gpu >= 0 else None),
        ("swa_full", True if opts.swa_full else None),
        ("reasoning", opts.reasoning if opts.reasoning in ("on", "off") else ""),
    ) if v not in (None, "")}

    n_moe = len(experts)
    static = finish(expert_place, 0, mode)
    # llama.cpp's MoE cache (Strata's "host tier"): every routed expert stays in host memory and a VRAM
    # cache keeps the ones the conversation uses, instead of pinning whole layers to the GPU.
    full_dense = gpus and ngl and all(layer_core_gpu) and output_on_gpu
    if is_moe and full_dense and opts.moe_cache_ok and opts.moe_cache != "off" \
            and (not manual or opts.moe_cache == "on") and any(v == "cpu" for v in expert_place.values()):
        room = budget - (core_total + output)
        usable = max(0, room * 0.96 - 128 * MB)
        cache = int(min(expert_total, usable))
        place = {k: "cpu" for k in expert_tensors}
        capped = ""
        if opts.gpu_max_buffer and cache > cache_cap(place):
            # The driver caps each GPU buffer (AMD's Windows Vulkan driver: 2 GiB) and the cache keeps one buffer
            # per expert tensor, so it can't fill the GPU: whole layers' experts go to VRAM first, like the static
            # plan, and the cache covers the layers left in host memory with what the driver can allocate.
            left = usable - cache_cap(place)
            for layer in sorted(experts):
                for sub in sorted(experts[layer], key=lambda s: experts[layer][s]):
                    size = experts[layer][sub]
                    if size <= left:
                        place[(layer, sub)] = "vram"
                        left -= size
            on_gpu = sum(experts[k[0]][k[1]] for k, v in place.items() if v == "vram")
            cache = int(min(cache_cap(place), usable - on_gpu))
            capped = (f"the GPU driver allows at most {opts.gpu_max_buffer / GB:.0f} GB in one buffer, so the MoE "
                      f"cache is {cache / GB:.1f} GB and {on_gpu / GB:.1f} GB of experts stay on the GPU instead")
        if cache >= max(64 * MB, min(256 * MB, expert_total // 20)) or (capped and cache > 0):
            cached = finish(place, cache, "hybrid")
            if capped:
                cached.warnings.append(capped)
            if opts.moe_cache == "on" or cached.estimate["tok_s"] >= static.estimate["tok_s"]:
                cached.alternatives = {"static": static.estimate["tok_s"]}
                return cached
            static.alternatives = {"cache": cached.estimate["tok_s"]}
    return static


def quick_fit(total_bytes: int, hw: Hardware, active_ratio: float | None = None) -> dict[str, Any]:
    """Size-only verdict for a download candidate (no header needed)."""
    vram = sum(g.vram_total for g in hw.gpus)
    ram_budget = max(GB, hw.ram_total - max(4 * GB, int(hw.ram_total * 0.12)))
    if any(g.shares_ram for g in hw.gpus):
        vram = 0
    need = total_bytes * 1.05 + 1.5 * GB
    if total_bytes > hw.disk_free:
        verdict, label = "nodisk", "not enough disk"
    elif need <= vram:
        verdict, label = "vram", "fits in VRAM"
    elif total_bytes <= vram + ram_budget:
        verdict, label = "ram", "VRAM + RAM"
    else:
        verdict, label = "stream", "streams from SSD"
    est = None
    if active_ratio:
        active = total_bytes * active_ratio
        spill = max(0, total_bytes - vram - ram_budget)
        gbw = max((g.bandwidth_gbs for g in hw.gpus), default=0)
        on_gpu = min(total_bytes, vram) / total_bytes if total_bytes else 0
        t = active * on_gpu / (max(gbw, 1) * 0.7e9) + active * (1 - on_gpu) / (hw.ram_gbs * 0.6e9)
        if spill:
            t += active * (spill / total_bytes) * 0.6 / (hw.ssd_gbs * 0.8e9)
        est = round(1 / max(t, 1e-4), 1)
    return {"verdict": verdict, "label": label, "tok_s": est}


def _caps_has(caps: set[str], *flags: str) -> bool:
    return any(f in caps for f in flags)


def build_args(p: Plan, model_path: str, caps: set[str], port: int, help_text: str = "",
               drafter: str | None = None, drafter_arch: str | None = None,
               ple: str | None = None, mmproj: str | None = None) -> list[str]:
    a = ["-m", model_path, "--host", "127.0.0.1", "--port", str(port), "-c", str(p.ctx * max(1, p.users)),
         "-ngl", str(p.ngl), "-t", str(p.threads)]
    if len(p.overrides) > 1 and "=<buffer type>," in help_text and not any("," in o for o in p.overrides):
        a += ["-ot", ",".join(p.overrides)]  # newer builds keep only the last of repeated -ot flags
    else:
        for ot in p.overrides:
            a += ["-ot", ot]
    x = p.extra or {}
    kk = p.kv_type if p.kv_type not in ("auto", "") else "f16"
    kv = p.kv_type_v or kk
    if kk != "f16" or kv != "f16":
        a += ["-ctk", kk, "-ctv", kv]
    new_fa = bool(re.search(r"flash-attn\s+\[?on\|off\|auto", help_text))
    if _caps_has(caps, "-fa", "--flash-attn"):
        if x.get("flash_attn") in ("on", "off"):
            a += ["-fa", x["flash_attn"]] if new_fa else (["-fa"] if x["flash_attn"] == "on" else [])
        elif kv not in ("f16", "bf16", "f32") and not new_fa:
            a += ["-fa"]   # older builds: a quantised V cache needs flash attention switched on
    if x.get("kv_offload") is False and _caps_has(caps, "-nkvo", "--no-kv-offload"):
        a += ["-nkvo"]
    if x.get("threads_batch") and _caps_has(caps, "-tb", "--threads-batch"):
        a += ["-tb", str(x["threads_batch"])]
    if p.no_repack and _caps_has(caps, "--no-repack", "-nr"):
        a += ["--no-repack"]
    # Newer llama.cpp picks --load-mode itself and, with experts kept on the CPU, copies them all into RAM
    # ("none") instead of memory-mapping them: a model bigger than RAM then can't load. Talos memory-maps
    # whenever the host experts are large, are streamed from the SSD, or the MoE cache reads them in place.
    has_lm = _caps_has(caps, "--load-mode", "-lm")
    needs_mmap = p.mmap and (p.no_repack or p.strategy == "cache" or p.tiers.get("ssd"))
    mode = p.load_mode or (("mmap+mlock" if needs_mmap else "mlock") if p.mlock else "mmap" if needs_mmap else "")
    if mode and has_lm:
        a += ["--load-mode", mode]
    else:  # older builds: separate switches
        if "mlock" in mode and "--mlock" in caps:
            a += ["--mlock"]
        if mode in ("none", "mlock") and "--no-mmap" in caps:
            a += ["--no-mmap"]
    if p.moe_cache_mib and "--moe-cache-mib" in caps:
        a += ["--moe-cache-mib", str(p.moe_cache_mib)]
        if p.moe_cache_share > 0 and "--moe-cache-cpu-share" in caps:
            a += ["--moe-cache-cpu-share", f"{p.moe_cache_share:g}"]
    if (p.ubatch != 512 or p.batch) and _caps_has(caps, "-ub", "--ubatch-size"):
        if p.ubatch != 512:
            a += ["-ub", str(p.ubatch)]
        a += ["-b", str(p.batch or max(2048, p.ubatch * 2))]
    if x.get("rope_freq_base") and "--rope-freq-base" in caps:
        a += ["--rope-freq-base", _num(x["rope_freq_base"])]
    if x.get("rope_freq_scale") and "--rope-freq-scale" in caps:
        a += ["--rope-freq-scale", _num(x["rope_freq_scale"])]
    if x.get("rope_scaling") and "--rope-scaling" in caps:
        a += ["--rope-scaling", x["rope_scaling"]]
    if x.get("experts_used") and p.arch and "--override-kv" in caps:
        a += ["--override-kv", f"{p.arch}.expert_used_count=int:{int(x['experts_used'])}"]
    if x.get("seed") is not None and _caps_has(caps, "-s", "--seed"):
        a += ["-s", str(int(x["seed"]))]
    if x.get("kv_unified") == "on" and _caps_has(caps, "-kvu", "--kv-unified"):
        a += ["-kvu"]
    elif x.get("kv_unified") == "off" and _caps_has(caps, "-no-kvu", "--no-kv-unified"):
        a += ["-no-kvu"]
    if x.get("split_mode") and _caps_has(caps, "-sm", "--split-mode"):
        a += ["-sm", x["split_mode"]]
    if x.get("main_gpu") is not None and _caps_has(caps, "-mg", "--main-gpu"):
        a += ["-mg", str(int(x["main_gpu"]))]
    if x.get("swa_full") and "--swa-full" in caps:
        a += ["--swa-full"]
    if x.get("reasoning") in ("on", "off") and _caps_has(caps, "-rea", "--reasoning"):
        a += ["--reasoning", x["reasoning"]]
    if "--jinja" in caps:
        a += ["--jinja"]
    if _caps_has(caps, "-np", "--parallel"):
        a += ["-np", str(max(1, p.users))]
        if p.users > 1 and "--cont-batching" in caps:
            a += ["--cont-batching"]
    if "--metrics" in caps:
        a += ["--metrics"]
    if ple and "--ple" in caps:
        a += ["--ple", ple]
    if mmproj and "--mmproj" in caps:
        a += ["--mmproj", mmproj]
    if drafter and _caps_has(caps, "-md", "--model-draft"):
        spec = None
        if drafter_arch == "dflash" and "draft-dflash" in help_text:
            spec = "draft-dflash"
        if spec or drafter_arch not in ("dflash",):
            a += ["-md", drafter]
            if spec and "--spec-type" in caps:
                a += ["--spec-type", spec, "--spec-draft-n-max", "3"]
            if _caps_has(caps, "-ngld", "--gpu-layers-draft"):
                a += ["-ngld", "99" if p.ngl else "0"]
    return a
