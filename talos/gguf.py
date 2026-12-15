"""Pure-Python GGUF reader.

Reads the header (metadata + tensor table) of local files or of files still on
Hugging Face (through HTTP range requests, so a plan can be made before a
single weight is downloaded). Tensor byte sizes come from the offsets in the
tensor table, so new quantisation types are handled without a type table.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import net

SPLIT_RE = re.compile(r"^(?P<base>.*)-(?P<idx>\d{5})-of-(?P<cnt>\d{5})\.gguf$", re.I)

_SCALAR = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
    6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}
_STRING, _ARRAY = 8, 9

# ggml type id -> (name, block elements, block bytes). Used for display, and as a
# size fallback only when a file's total size is unknown.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}


class GGUFError(Exception):
    pass


# --------------------------------------------------------------------------- sources

class _LocalSource:
    def __init__(self, path: Path):
        self.f = open(path, "rb", buffering=1 << 20)
        self.size = os.path.getsize(path)

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) < n:
            raise GGUFError("unexpected end of file")
        return b

    def skip(self, n: int) -> None:
        self.f.seek(n, 1)

    def tell(self) -> int:
        return self.f.tell()

    def close(self) -> None:
        self.f.close()


class _HTTPSource:
    """Lazily fetched, block-cached view of a remote file."""

    BLOCK = 1 << 21

    def __init__(self, url: str, size: int | None):
        self.url, self.size, self.pos = url, size, 0
        self.blocks: dict[int, bytes] = {}

    def _block(self, i: int) -> bytes:
        if i not in self.blocks:
            start = i * self.BLOCK
            end = start + self.BLOCK - 1
            with net.open_url(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60) as r:
                if r.status == 200 and start > 0:
                    raise GGUFError("server ignored the range request")
                self.blocks[i] = r.read(self.BLOCK)
                if self.size is None:
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                        self.size = int(cr.rsplit("/", 1)[1])
        return self.blocks[i]

    def read(self, n: int) -> bytes:
        out = bytearray()
        while n > 0:
            bi, off = divmod(self.pos, self.BLOCK)
            chunk = self._block(bi)[off:off + n]
            if not chunk:
                raise GGUFError("unexpected end of remote file")
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def skip(self, n: int) -> None:
        self.pos += n

    def tell(self) -> int:
        return self.pos

    def close(self) -> None:
        self.blocks.clear()


# --------------------------------------------------------------------------- parsing

def _u32(s) -> int:
    return struct.unpack("<I", s.read(4))[0]


def _u64(s) -> int:
    return struct.unpack("<Q", s.read(8))[0]


def _str(s) -> str:
    return s.read(_u64(s)).decode("utf-8", "replace")


def _value(s, t: int) -> Any:
    if t in _SCALAR:
        fmt, size = _SCALAR[t]
        return struct.unpack("<" + fmt, s.read(size))[0]
    if t == _STRING:
        return _str(s)
    if t == _ARRAY:
        it, n = _u32(s), _u64(s)
        if it in _SCALAR:
            fmt, size = _SCALAR[it]
            if n <= 8192:
                return list(struct.unpack("<" + fmt * n, s.read(size * n)))
            s.skip(size * n)
            return {"array_of": it, "len": n}
        if it == _STRING:
            if n <= 64:
                return [_str(s) for _ in range(n)]
            for _ in range(n):
                s.skip(_u64(s))
            return {"array_of": it, "len": n}
        if it == _ARRAY:
            for _ in range(n):
                _value(s, _ARRAY)
            return {"array_of": it, "len": n}
        raise GGUFError(f"unknown array element type {it}")
    raise GGUFError(f"unknown metadata type {t}")


# llama.cpp "general.file_type" (LLAMA_FTYPE_*): the quant a whole file was made with
FILE_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
    12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
    26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
    36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE",
}


def is_gguf(path: str | Path) -> bool:
    """True when the file starts with the GGUF magic (Ollama's blobs have no .gguf extension)."""
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


@dataclass
class Tensor:
    name: str
    shape: tuple[int, ...]
    ttype: int
    offset: int          # absolute offset in its file
    nbytes: int
    file_index: int

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.ttype, (f"T{self.ttype}",))[0]


@dataclass
class GGUFFile:
    location: str
    size: int
    version: int
    kv: dict[str, Any]
    tensors: list[Tensor]
    data_offset: int


def _parse(src, location: str, file_index: int) -> GGUFFile:
    try:
        if src.read(4) != b"GGUF":
            raise GGUFError(f"{location} is not a GGUF file")
        version = _u32(src)
        if version < 2:
            raise GGUFError(f"GGUF v{version} is too old")
        n_tensors, n_kv = _u64(src), _u64(src)
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _str(src)
            kv[key] = _value(src, _u32(src))
        raw = []
        for _ in range(n_tensors):
            name = _str(src)
            nd = _u32(src)
            shape = tuple(_u64(src) for _ in range(nd))
            ttype = _u32(src)
            raw.append((name, shape, ttype, _u64(src)))
        align = int(kv.get("general.alignment", 32) or 32)
        pos = src.tell()
        data_offset = (pos + align - 1) // align * align
        size = src.size
    finally:
        src.close()

    order = sorted(range(len(raw)), key=lambda i: raw[i][3])
    sizes = [0] * len(raw)
    for j, i in enumerate(order):
        if j + 1 < len(order):
            sizes[i] = raw[order[j + 1]][3] - raw[i][3]
        elif size:
            sizes[i] = size - data_offset - raw[i][3]
        else:
            sizes[i] = _fallback_size(raw[i][1], raw[i][2])
    tensors = [Tensor(n, sh, tt, data_offset + off, max(0, sizes[k]), file_index)
               for k, (n, sh, tt, off) in enumerate(raw)]
    return GGUFFile(location, size or 0, version, kv, tensors, data_offset)


def _fallback_size(shape: tuple[int, ...], ttype: int) -> int:
    n = 1
    for d in shape:
        n *= d
    _, blk, nb = GGML_TYPES.get(ttype, ("?", 1, 2))
    return (n + blk - 1) // blk * nb


# --------------------------------------------------------------------------- model view

@dataclass
class ModelInfo:
    files: list[GGUFFile]
    tensors: list[Tensor] = field(default_factory=list)
    kv: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for f in self.files:
            self.tensors.extend(f.tensors)
            for k, v in f.kv.items():
                self.kv.setdefault(k, v)

    @property
    def arch(self) -> str:
        return str(self.kv.get("general.architecture", "unknown"))

    def a(self, key: str, default: Any = None) -> Any:
        return self.kv.get(f"{self.arch}.{key}", default)

    @property
    def name(self) -> str:
        return str(self.kv.get("general.name") or self.kv.get("general.basename") or "model")

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    @property
    def n_layer(self) -> int:
        return int(self.a("block_count", 0) or 0)

    @property
    def n_expert(self) -> int:
        return int(self.a("expert_count", 0) or 0)

    @property
    def n_expert_used(self) -> int:
        return int(self.a("expert_used_count", 0) or 0)

    @property
    def n_ctx_train(self) -> int:
        return int(self.a("context_length", 0) or 0)

    @property
    def n_embd(self) -> int:
        return int(self.a("embedding_length", 0) or 0)

    @property
    def n_vocab(self) -> int:
        toks = self.kv.get("tokenizer.ggml.tokens")
        if isinstance(toks, dict):
            return int(toks.get("len", 0))
        if isinstance(toks, list):
            return len(toks)
        return int(self.a("vocab_size", 0) or 0)

    @property
    def n_params(self) -> int:
        n = 0
        for t in self.tensors:
            k = 1
            for d in t.shape:
                k *= d
            n += k
        return n

    @property
    def file_type_name(self) -> str | None:
        ft = self.kv.get("general.file_type")
        if isinstance(ft, int) and ft in FILE_TYPES:
            return FILE_TYPES[ft]
        mix = self.type_mix()
        return mix[0]["type"] if mix else None

    def type_mix(self) -> list[dict[str, Any]]:
        """Which ggml types the weights use, biggest share first."""
        by: dict[str, int] = {}
        for t in self.tensors:
            by[t.type_name] = by.get(t.type_name, 0) + t.nbytes
        total = sum(by.values()) or 1
        return [{"type": k, "bytes": v, "share": v / total} for k, v in sorted(by.items(), key=lambda kv: -kv[1])]

    def _count(self, pred) -> int:
        n = 0
        for t in self.tensors:
            if pred(t.name):
                k = 1
                for d in t.shape:
                    k *= d
                n += k
        return n

    @property
    def n_lookup_params(self) -> int:
        """Per-layer embedding tables (Gemma-3n / Engram style): huge, but each token reads a few rows."""
        return self._count(lambda n: n.startswith("per_layer_token_embd"))

    @property
    def n_active_params(self) -> int:
        """Weights a token actually computes with: not the experts it skips, not lookup-table rows it
        doesn't read (token and per-layer embeddings)."""
        total, used = self.n_expert, self.n_expert_used
        exp = self._count(lambda n: "_exps" in n) if total and used else 0
        lookup = self._count(lambda n: n.startswith(("token_embd", "per_layer_token_embd")))
        return self.n_params - lookup - exp + (exp * used // total if exp else 0)

    def summary(self) -> dict[str, Any]:
        params = self.n_params
        return {
            "name": self.name, "arch": self.arch, "layers": self.n_layer,
            "experts": self.n_expert, "experts_used": self.n_expert_used,
            "ctx_train": self.n_ctx_train, "embd": self.n_embd, "vocab": self.n_vocab,
            "bytes": self.total_bytes, "tensors": len(self.tensors), "files": len(self.files),
            "size_label": self.kv.get("general.size_label"),
            "params": params, "active_params": self.n_active_params, "lookup_params": self.n_lookup_params, "bpw": round(self.total_bytes * 8 / params, 2) if params else None,
            "quant": self.file_type_name, "mix": self.type_mix()[:6],
            "gguf_version": self.files[0].version if self.files else None,
            "chat_template": bool(self.kv.get("tokenizer.chat_template")),
            "basename": self.kv.get("general.basename"), "finetune": self.kv.get("general.finetune"),
            "license": self.kv.get("general.license"), "quantized_by": self.kv.get("general.quantized_by"),
        }


def split_siblings(first: Path) -> list[Path]:
    """All parts of a split model given any one part (or the single file)."""
    m = SPLIT_RE.match(first.name)
    if not m:
        return [first]
    cnt = int(m.group("cnt"))
    base = m.group("base")
    return [first.with_name(f"{base}-{i:05d}-of-{cnt:05d}.gguf") for i in range(1, cnt + 1)]


def read_local(path: str | Path) -> ModelInfo:
    parts = split_siblings(Path(path))
    files = []
    for i, p in enumerate(parts):
        if not p.exists():
            raise GGUFError(f"missing part {p.name}")
        files.append(_parse(_LocalSource(p), str(p), i))
    return ModelInfo(files)


def read_remote(repo: str, parts: list[tuple[str, int]], revision: str = "main") -> ModelInfo:
    """Read headers of a model that is still on Hugging Face. parts = [(path, size)]."""
    files = []
    for i, (p, size) in enumerate(parts):
        url = f"{net.HF}/{repo}/resolve/{revision}/{p}"
        files.append(_parse(_HTTPSource(url, size), url, i))
    return ModelInfo(files)
