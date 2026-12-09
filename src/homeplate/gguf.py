"""Read GGUF headers without loading weights.

Gives stage 2 what it needs to rule models in or out with no inference: architecture, layer and
head counts (for KV-cache cost per token), context length, quantization, exact parameter and
tensor byte counts, and the chat template (which decides whether tool calls can work at all;
a model whose template never mentions tools will not produce tool calls, whatever its card says).
"""
from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any, BinaryIO, Optional

GGUF_MAGIC = b"GGUF"

# ggml tensor types: (block size, bytes per block). Used to count bytes per tensor.
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
    12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
    26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
    36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE",
}

# Architectures that are language models (anything else with tensors is probably diffusion, audio or vision).
EMBED_ARCHS = {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "t5encoder", "neo-bert",
               "modern-bert", "gemma-embedding"}
DIFFUSION_TENSOR_HINTS = ("double_blocks.", "single_blocks.", "transformer_blocks.", "noise_refiner.",
                          "x_embedder", "model.diffusion_model.", "input_blocks.", "joint_blocks.",
                          "cap_embedder", "patch_embedding", "time_embedding", "blocks.0.cross_attn")


class _Reader:
    def __init__(self, f: BinaryIO):
        self.f = f

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 1 << 26:
            raise ValueError("implausible string length in GGUF header")
        return self.read(n).decode("utf-8", errors="replace")

    def skip_string(self) -> None:
        n = self.u64()
        self.f.seek(n, 1)

    _SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def value(self, t: int, keep_arrays: bool) -> Any:
        if t in self._SCALAR:
            fmt = self._SCALAR[t]
            return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
        if t == 8:
            return self.string()
        if t == 9:
            at = self.u32()
            n = self.u64()
            if at in self._SCALAR:
                size = struct.calcsize(self._SCALAR[at])
                if keep_arrays and n <= 4096:
                    raw = self.read(size * n)
                    return list(struct.unpack("<" + self._SCALAR[at][1] * n, raw))
                self.f.seek(size * n, 1)
                return {"array_len": n}
            if at == 8:
                if keep_arrays and n <= 256:
                    return [self.string() for _ in range(n)]
                for _ in range(n):
                    self.skip_string()
                return {"array_len": n}
            vals = [self.value(at, keep_arrays) for _ in range(n)]
            return vals if keep_arrays else {"array_len": n}
        raise ValueError(f"unknown GGUF value type {t}")


def read_gguf(path: str, with_tensors: bool = True) -> dict:
    """Parse a GGUF file's metadata and tensor table. Raises ValueError if it is not GGUF."""
    p = Path(path)
    with open(p, "rb", buffering=1 << 20) as f:
        r = _Reader(f)
        if r.read(4) != GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        meta: dict = {}
        for _ in range(n_kv):
            key = r.string()
            t = r.u32()
            keep = not key.startswith("tokenizer.ggml.")
            meta[key] = r.value(t, keep)
        tensors = []
        if with_tensors:
            for _ in range(n_tensors):
                name = r.string()
                nd = r.u32()
                dims = [r.u64() for _ in range(nd)]
                ttype = r.u32()
                r.u64()  # offset
                n = 1
                for d in dims:
                    n *= d
                blk, bpb = GGML_TYPES.get(ttype, ("?", 1, 2))[1:]
                tensors.append({"name": name, "n": n, "type": ttype, "bytes": (n // blk) * bpb})
    return {"path": str(p), "version": version, "n_tensors": n_tensors, "meta": meta, "tensors": tensors,
            "file_bytes": p.stat().st_size}


def _arch_key(meta: dict, arch: str, key: str) -> Any:
    return meta.get(f"{arch}.{key}")


def summarize(g: dict) -> dict:
    """Turn a parsed GGUF into the facts stage 2 needs."""
    meta, tensors = g["meta"], g["tensors"]
    arch = meta.get("general.architecture") or ""
    names = [t["name"] for t in tensors]
    has_diffusion = any(h in n for n in names[:400] for h in DIFFUSION_TENSOR_HINTS)
    has_llm_layers = _arch_key(meta, arch, "block_count") is not None
    if arch in ("clip", "mmproj"):
        kind = "projector"
    elif arch in _KNOWN_TEXT_ARCH_PREFIXES or (arch and has_llm_layers and not has_diffusion):
        kind = "text"
    elif has_diffusion or not arch:
        kind = "diffusion"
    else:
        kind = "other"
    if kind == "text" and (arch in EMBED_ARCHS or _arch_key(meta, arch, "pooling_type") is not None):
        kind = "embedding"

    n_layer = _arch_key(meta, arch, "block_count")
    n_embd = _arch_key(meta, arch, "embedding_length")
    n_head = _arch_key(meta, arch, "attention.head_count")
    n_head_kv = _arch_key(meta, arch, "attention.head_count_kv")
    key_len = _arch_key(meta, arch, "attention.key_length")
    val_len = _arch_key(meta, arch, "attention.value_length")
    if isinstance(n_head, list):
        n_head = max(n_head) if n_head else None
    head_dim = None
    if n_embd and n_head:
        head_dim = n_embd // n_head
    key_len = key_len or head_dim
    val_len = val_len or head_dim

    # KV bytes per token at f16. Hybrid models list head_count_kv per layer with 0 for
    # recurrent (non-attention) layers; some expose full_attention_interval instead.
    kv_per_token = None
    if n_layer and n_head_kv is not None and key_len and val_len:
        if isinstance(n_head_kv, list):
            per_layer = [h for h in n_head_kv if h]
        else:
            interval = _arch_key(meta, arch, "full_attention_interval")
            n_attn = n_layer // interval if interval else n_layer
            per_layer = [n_head_kv] * n_attn
        swa = _arch_key(meta, arch, "attention.sliding_window")
        kv_per_token = sum(h * (key_len + val_len) * 2 for h in per_layer)
        if swa and isinstance(swa, int) and arch.startswith("gemma"):
            # Gemma 2/3 keep a window-sized cache on most layers; count only the global ones per token.
            pattern = _arch_key(meta, arch, "attention.sliding_window_pattern") or 6
            if isinstance(pattern, int) and pattern > 1:
                kv_per_token = kv_per_token // pattern
        elif arch == "gpt-oss" and swa:
            kv_per_token = kv_per_token // 2

    tensor_bytes = sum(t["bytes"] for t in tensors) or g["file_bytes"]
    params = sum(t["n"] for t in tensors) or None
    embd_bytes = sum(t["bytes"] for t in tensors if t["name"] == "token_embd.weight")
    has_output = any(t["name"] == "output.weight" for t in tensors)
    # llama.cpp keeps the token embedding table in system RAM when a separate output matrix exists.
    gpu_weight_bytes = tensor_bytes - (embd_bytes if has_output else 0)
    expert_count = _arch_key(meta, arch, "expert_count")
    expert_used = _arch_key(meta, arch, "expert_used_count")
    active_bytes = tensor_bytes
    expert_layer_bytes = None
    if expert_count and expert_used:
        exp_bytes = sum(t["bytes"] for t in tensors if "_exps" in t["name"])
        active_bytes = tensor_bytes - exp_bytes + exp_bytes * expert_used / expert_count
        per: dict = {}
        for t in tensors:
            mm = re.match(r"blk\.(\d+)\..*_exps", t["name"])
            if mm:
                per[mm.group(1)] = per.get(mm.group(1), 0) + t["bytes"]
        expert_layer_bytes = max(per.values()) if per else None

    template = meta.get("tokenizer.chat_template")
    if isinstance(template, list):
        template = template[0] if template else None
    tmpl = template or ""
    caps = {
        "tools": ("tools" in tmpl and ("tool_call" in tmpl or "function" in tmpl)) if tmpl else None,
        "thinking": ("<think>" in tmpl or "enable_thinking" in tmpl or "reasoning" in tmpl) if tmpl else None,
        "chat_template": bool(tmpl),
    }
    ft = meta.get("general.file_type")
    return {
        "kind": kind,
        "arch": arch or None,
        "name": meta.get("general.name"),
        "basename": meta.get("general.basename"),
        "size_label": meta.get("general.size_label"),
        "license": meta.get("general.license"),
        "quant": FILE_TYPES.get(ft) if isinstance(ft, int) else None,
        "context_length": _arch_key(meta, arch, "context_length"),
        "n_layer": n_layer, "n_embd": n_embd, "n_head": n_head,
        "n_head_kv": n_head_kv if not isinstance(n_head_kv, list) else max(n_head_kv or [0]),
        "n_vocab": (meta.get("tokenizer.ggml.tokens") or {}).get("array_len") if isinstance(meta.get("tokenizer.ggml.tokens"), dict) else None,
        "kv_bytes_per_token": kv_per_token,
        "params": params,
        "tensor_bytes": tensor_bytes,
        "gpu_weight_bytes": gpu_weight_bytes,
        "active_weight_bytes": int(active_bytes),
        "experts": [expert_count, expert_used] if expert_count else None,
        "expert_layer_bytes": expert_layer_bytes,
        "caps_template": caps,
        "chat_template": template,
        "file_bytes": g["file_bytes"],
    }


_KNOWN_TEXT_ARCH_PREFIXES = {
    "llama", "qwen2", "qwen3", "qwen3moe", "qwen2moe", "qwen3next", "qwen35", "qwen35moe", "qwen2vl", "qwen3vl",
    "qwen3vlmoe", "gemma", "gemma2", "gemma3", "gemma3n", "gemma4", "phi2", "phi3", "phimoe", "mistral3",
    "deepseek2", "glm4", "glm4moe", "gpt-oss", "granite", "granitemoe", "granitehybrid", "olmo2", "olmoe",
    "exaone", "exaone4", "smollm3", "falcon-h1", "command-r", "cohere2", "minicpm", "internlm2", "starcoder2",
    "seed_oss", "ernie4_5", "ernie4_5-moe", "hunyuan-moe", "lfm2", "nemotron_h", "apertus", "arcee",
} | EMBED_ARCHS


def inspect(path: str) -> Optional[dict]:
    """Best-effort: summary for a GGUF path, or None if unreadable."""
    try:
        return summarize(read_gguf(path))
    except (OSError, ValueError, struct.error):
        return None
