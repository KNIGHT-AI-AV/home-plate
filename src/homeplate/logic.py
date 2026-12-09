"""Stage 2: rule models in or out with no inference.

For a text model the memory it needs on the GPU is
    weights on GPU + KV cache (bytes per token x context) + compute buffers + runtime overhead.
The first three come from the GGUF header; overhead is the CUDA/Metal context the runtime
creates, which tools that only report weight sizes leave out (it is why a model that "fits"
by its file size can still spill to the CPU and run ten times slower).

Usable memory is what is free on the GPU right now minus a headroom, not the size on the box.
"""
from __future__ import annotations

import math
import re
from typing import Optional

from . import catalog as catalog_mod
from .hardware import primary_gpu, usable_vram
from .tasks import TASKS
from .util import GB, MB

RUNTIME_OVERHEAD = {"cuda": int(0.45 * GB), "rocm": int(0.45 * GB), "metal": int(0.15 * GB), "cpu": 0}
DEFAULT_HEADROOM = int(1.0 * GB)
SWEEP_CAP = 131072
SPECIAL_PURPOSE = re.compile(r"translat|guard|reward|rerank|embed|ocr-only|tts|whisper", re.I)
CPU_BANDWIDTH_GBS = 35.0


def compute_bytes(g: dict, ctx: int) -> int:
    """Compute buffer estimate: about 96 MB plus a little per token (measured on llama.cpp, flash attention on)."""
    return int(96 * MB + ctx * (g.get("n_embd") or 4096) * 0.4)


def text_memory(g: dict, ctx: int, backend: str, projector_bytes: int = 0) -> dict:
    kv_tok = g.get("kv_bytes_per_token")
    if kv_tok is None:
        # No head counts in the header: assume a typical grouped-query model, conservatively.
        kv_tok = int(65536 + (g.get("params") or 4e9) / 1e9 * 16384)
    weights = (g.get("gpu_weight_bytes") or g.get("file_bytes") or 0) + projector_bytes
    kv = kv_tok * ctx
    comp = compute_bytes(g, ctx)
    over = RUNTIME_OVERHEAD.get(backend, RUNTIME_OVERHEAD["cuda"])
    return {"weights": weights, "kv": kv, "compute": comp, "overhead": over, "total": weights + kv + comp + over,
            "kv_bytes_per_token": kv_tok}


def max_ctx(g: dict, budget: int, backend: str, projector_bytes: int = 0, cap: Optional[int] = None) -> int:
    """Largest context (multiple of 1024) whose total fits the budget; 0 if even 1024 does not."""
    base = text_memory(g, 0, backend, projector_bytes)
    per_tok = base["kv_bytes_per_token"] + (g.get("n_embd") or 4096) * 0.4
    room = budget - base["total"]
    if room <= 0:
        return 0
    n = int(room // per_tok) // 1024 * 1024
    limit = min(x for x in (cap, g.get("context_length") or SWEEP_CAP, SWEEP_CAP) if x)
    return max(0, min(n, limit))


def quality_prior(model: dict, task: str, cat: dict) -> tuple:
    """(score 0-100, source). Catalog benchmark rank when we know the model; otherwise a size heuristic."""
    entry = catalog_mod.match(model, cat)
    if entry and (entry.get("quality") or {}).get("score") is not None:
        q = entry["quality"]
        score = (q.get("per_task") or {}).get(task, q["score"])
        src = "catalog estimate"
        b = entry.get("benchmarks") or {}
        rank = (b.get("rank") or {}).get(task)
        if rank and b.get("of"):
            src += f", Artificial Analysis rank {rank} of {b['of']}"
        return float(score), src, entry
    g = model.get("gguf") or {}
    params = g.get("params") or 0
    if g.get("experts") and g.get("active_weight_bytes") and g.get("tensor_bytes"):
        active = params * g["active_weight_bytes"] / g["tensor_bytes"]
        params = math.sqrt(params * active)  # rough dense-equivalent size for a mixture of experts
    pb = max(params / 1e9, 0.1)
    score = min(95.0, 30 + 12 * math.log2(pb))
    quant = (g.get("quant") or "").upper()
    if quant.startswith(("Q2", "IQ2", "IQ1", "TQ")):
        score -= 12
    elif quant.startswith(("Q3", "IQ3")):
        score -= 6
    return round(max(score, 5.0), 1), "size heuristic (no benchmark match)", entry


def est_tps(active_bytes: int, gpu: Optional[dict], gpu_fraction: float = 1.0) -> Optional[float]:
    """Memory-bandwidth estimate of decode speed. Replaced by a measurement in stage 3."""
    if not active_bytes:
        return None
    gb_active = active_bytes / GB
    if gpu and gpu.get("bandwidth_gbs"):
        eff = 0.6 * gb_active / (gb_active + 1.5)
        t_gpu = gb_active * gpu_fraction / (gpu["bandwidth_gbs"] * eff)
        t_cpu = gb_active * (1 - gpu_fraction) / (CPU_BANDWIDTH_GBS * 0.6)
        return round(1 / (t_gpu + t_cpu), 1)
    return round(CPU_BANDWIDTH_GBS * 0.6 / gb_active, 1)


def plan_text(model: dict, task: str, hw: dict, cat: dict, headroom: int = DEFAULT_HEADROOM) -> dict:
    t = TASKS[task]
    g = model.get("gguf") or {}
    gpu = primary_gpu(hw)
    backend = (gpu or {}).get("backend", "cpu")
    budget, budget_why = usable_vram(hw, headroom)
    plan: dict = {"model": model["id"], "name": model.get("name"), "runtime": model["runtime"], "task": task,
                  "stage": 2, "verdict": None, "reasons": [], "estimated": {}, "measured": {}}
    reasons = plan["reasons"]

    if model.get("status") == "broken":
        plan["verdict"] = "ruled_out"
        reasons += model.get("problems", [])
        return plan
    if model.get("kind") not in t["kinds"]:
        plan["verdict"] = "ruled_out"
        reasons.append(f"a {model.get('kind')} model, not suited to {task}")
        return plan
    if task in ("chat", "code", "agent") and SPECIAL_PURPOSE.search(model.get("name", "") + " " + (g.get("name") or "")):
        plan["verdict"] = "ruled_out"
        reasons.append("special-purpose model (translation, guard, embedding or similar), not a general assistant")
        return plan
    caps = model.get("caps_declared") or {}
    needs = t.get("needs", [])
    if "tools" in needs and caps.get("tools") is False:
        plan["verdict"] = "ruled_out"
        reasons.append("its chat template has no tool-calling section, so tool calls cannot come back")
        return plan
    if "vision" in needs and not (model.get("projector") or (model.get("api_only") and caps.get("vision"))):
        plan["verdict"] = "ruled_out"
        reasons.append("no vision projector (mmproj) next to the weights")
        return plan
    if not g:
        plan["verdict"] = "unknown"
        reasons.append("no GGUF header to read; memory cannot be planned without loading")
        return plan

    proj = 0
    if task == "vision" and model.get("projector"):
        import os
        proj = os.path.getsize(model["projector"]) if os.path.exists(model["projector"]) else 0
    q, qsrc, entry = quality_prior(model, task, cat)
    if task == "code" and not entry and re.search(r"coder|code", (model.get("name", "") + (g.get("name") or "")), re.I):
        q = min(100.0, q + 8)
    plan["quality"] = {"score": q, "source": qsrc, "catalog_id": entry.get("id") if entry else None}
    plan["caps_declared"] = caps
    cap_ctx = (model.get("params_override") or {}).get("num_ctx")
    mctx = max_ctx(g, budget, backend, proj)
    plan["estimated"]["max_ctx"] = mctx
    plan["estimated"]["budget_bytes"] = budget
    plan["budget_why"] = budget_why
    target = t.get("target_ctx", 8192)
    if g.get("context_length"):
        target = min(target, g["context_length"])
    mem_target = text_memory(g, target, backend, proj)
    plan["estimated"]["memory_at_target"] = {k: v for k, v in mem_target.items() if k != "kv_bytes_per_token"}
    plan["estimated"]["kv_bytes_per_token"] = mem_target["kv_bytes_per_token"]
    plan["target_ctx"] = target
    active = g.get("active_weight_bytes") or g.get("gpu_weight_bytes")

    if gpu and mctx >= t.get("min_ctx", 4096):
        plan["placement"] = {"mode": "gpu", "gpu_layers": 999}
        plan["ctx_probe"] = mctx
        tps = est_tps(active, gpu)
        plan["verdict"] = "fits"
        reasons.append(f"fits fully on the GPU: needs {mem_target['total'] / GB:.1f} GB at {target // 1024}K context; "
                       f"you have {budget / GB:.1f} GB usable")
        reasons.append(f"largest context that fits: about {mctx // 1024}K tokens (estimate)")
    elif gpu and g.get("experts") and g.get("n_layer"):
        # Mixture of experts: keep attention on the GPU and move some layers' experts to system RAM.
        per_layer = g.get("expert_layer_bytes") or 0
        over = mem_target["total"] - budget
        k = max(1, math.ceil(over / per_layer) + 1) if per_layer else g["n_layer"]
        if k >= g["n_layer"]:
            plan["verdict"] = "ruled_out"
            reasons.append("does not fit even with every expert layer in system RAM")
            return plan
        ex, used = g["experts"]
        cpu_active = k * per_layer * used / ex
        frac = 1 - cpu_active / max(active or 1, 1)
        plan["placement"] = {"mode": "moe-offload", "n_cpu_moe": k, "gpu_layers": 999}
        plan["ctx_probe"] = target
        tps = est_tps(active, gpu, gpu_fraction=max(0.05, frac))
        plan["verdict"] = "fits_offload"
        reasons.append(f"too big for the GPU alone ({mem_target['total'] / GB:.1f} GB needed, {budget / GB:.1f} GB usable); "
                       f"runs with the experts of {k} of {g['n_layer']} layers in system RAM")
    elif gpu and budget > 0:
        per_layer = (g.get("gpu_weight_bytes") or 0) / max(g.get("n_layer") or 1, 1)
        room = budget - (mem_target["total"] - mem_target["weights"])
        layers = int(room // per_layer) if per_layer else 0
        if layers <= 0:
            plan["verdict"] = "ruled_out"
            reasons.append(f"needs {mem_target['total'] / GB:.1f} GB; only {budget / GB:.1f} GB usable, too little even for a partial split")
            return plan
        n_layer = g.get("n_layer") or 1
        plan["placement"] = {"mode": "partial", "gpu_layers": min(layers, n_layer)}
        plan["ctx_probe"] = target
        tps = est_tps(active, gpu, gpu_fraction=min(layers, n_layer) / n_layer)
        plan["verdict"] = "fits_partial"
        reasons.append(f"only {min(layers, n_layer)} of {n_layer} layers fit on the GPU; the rest run on the CPU (slow)")
    else:
        plan["placement"] = {"mode": "cpu", "gpu_layers": 0}
        plan["ctx_probe"] = target
        tps = est_tps(active, None)
        plan["verdict"] = "cpu_only"
        reasons.append("runs on the CPU only")
    plan["estimated"]["tps"] = tps
    if tps is not None and tps < t.get("min_tps", 0) * 0.5:
        plan["verdict"] = "ruled_out"
        reasons.append(f"estimated {tps} tokens/s is far below the {t['min_tps']} tokens/s this task needs")
        return plan
    if cap_ctx:
        reasons.append(f"note: this Ollama model is pinned to num_ctx {cap_ctx} in its Modelfile")
    if "tools" in needs:
        reasons.append("chat template declares tool calling (to be confirmed with a real call)"
                       if caps.get("tools") else "tool calling not declared; a real call will decide")
    plan["score"] = score_plan(plan, task)
    return plan


def score_plan(plan: dict, task: str) -> float:
    t = TASKS[task]
    q = (plan.get("quality") or {}).get("score") or 0
    tps = plan["measured"].get("tps") or plan["estimated"].get("tps") or 0
    ctx = plan["measured"].get("max_ctx") or plan["estimated"].get("max_ctx") or 0
    s = q
    if t.get("min_tps"):
        s += max(-30.0, min(10.0, 10 * math.log2(max(tps, 0.1) / t["min_tps"])))
        if plan["measured"].get("tps") and tps < t["min_tps"]:
            s -= 20  # measured too slow for this task: usable, but never the default pick
    if ctx and t.get("target_ctx") and ctx >= t["target_ctx"]:
        s += 5
    if plan.get("verdict") == "fits_offload":
        s -= 4
    if plan.get("verdict") == "fits_partial":
        s -= 10
    for k, ok in (plan.get("probes") or {}).items():
        if ok is False:
            s -= 40 if k in ("tool_call", "vision") else 15
    return round(s, 1)


def plan_diffusion(model: dict, task: str, hw: dict, headroom: int = DEFAULT_HEADROOM) -> dict:
    from .runtimes.media import RECIPES
    plan: dict = {"model": model["id"], "name": model.get("name"), "runtime": model["runtime"], "task": task, "stage": 2,
                  "reasons": [], "estimated": {}, "measured": {}}
    if model.get("task") != task:
        plan["verdict"] = "ruled_out"
        plan["reasons"].append(f"a {model.get('task') or 'unknown'} model, not {task}")
        return plan
    if model.get("status") not in ("ok",):
        plan["verdict"] = "ruled_out"
        plan["reasons"] += model.get("problems", [])
        return plan
    recipe = next((r for r in RECIPES if r["id"] == model.get("recipe")), None)
    budget, why = usable_vram(hw, headroom)
    weights = (model.get("size_bytes") or 0) + (model.get("companion_bytes") or 0)
    d = recipe["defaults"] if recipe else {"width": 1024, "height": 1024, "steps": 20}
    tokens = (d["width"] // (recipe or {}).get("latent_down", 16)) * (d["height"] // (recipe or {}).get("latent_down", 16)) * d.get("frames", 1)
    act = int(0.8 * GB + tokens * 0.25 * MB)  # activation peak guess; stage 3 measures it
    need = weights + act + RUNTIME_OVERHEAD["cuda"]
    plan["estimated"].update({"weights_bytes": weights, "peak_bytes": need, "budget_bytes": budget, "defaults": d})
    plan["budget_why"] = why
    plan["quality"] = {"score": 70.0, "source": "recipe default"}
    if need <= budget:
        plan["verdict"] = "fits"
        plan["reasons"].append(f"pipeline needs about {need / GB:.1f} GB at {d['width']}x{d['height']}; {budget / GB:.1f} GB usable")
    elif weights <= budget + 4 * GB:
        plan["verdict"] = "fits_offload"
        plan["reasons"].append(f"needs about {need / GB:.1f} GB; runs with the text encoder on the CPU or with --offload-to-cpu")
    else:
        plan["verdict"] = "ruled_out"
        plan["reasons"].append(f"needs about {need / GB:.1f} GB; {budget / GB:.1f} GB usable")
    plan["score"] = 70.0 if plan["verdict"] == "fits" else 55.0
    return plan


def plan_stt(model: dict, task: str, hw: dict) -> dict:
    plan: dict = {"model": model["id"], "name": model.get("name"), "runtime": model["runtime"], "task": task, "stage": 2,
                  "reasons": [], "estimated": {}, "measured": {}}
    gpu = primary_gpu(hw)
    if model.get("kind") != "stt":
        plan["verdict"] = "ruled_out"
        return plan
    low = model["name"].lower()
    plan["verdict"] = "fits"
    if model.get("problems"):
        plan["reasons"] += model["problems"]
    size = model.get("size_bytes") or 0
    if model["runtime"] == "onnx-asr":
        q, dev = 80.0, "CPU (ONNX Runtime)"
        if "parakeet" in low:
            q = 86.0
        if "canary" in low:
            q, plan["verdict"] = 60.0, "experimental"
    else:
        label = model.get("size_label", "")
        q = {"large": 88, "large-v3-turbo": 87, "turbo": 87, "medium": 80, "small": 72, "base": 62, "tiny": 50}.get(label, 65)
        dev = "GPU (CUDA)" if gpu and gpu.get("backend") == "cuda" else "CPU"
    if model.get("english_only"):
        plan["reasons"].append("English only")
    plan["reasons"].append(f"{size / GB:.1f} GB model, runs on {dev} (speed to be measured)")
    plan["quality"] = {"score": float(q), "source": "published WER tier (approximate)"}
    plan["score"] = float(q)
    return plan


def plan_model(model: dict, task: str, hw: dict, cat: dict, headroom: int = DEFAULT_HEADROOM) -> dict:
    kinds = TASKS[task]["kinds"]
    if "stt" in kinds:
        plan = plan_stt(model, task, hw)
    elif "diffusion" in kinds:
        plan = plan_diffusion(model, task, hw, headroom)
    else:
        return plan_text(model, task, hw, cat, headroom)
    # Link speech and image models to their catalog entry too, so an installed model is never
    # suggested again as a download.
    q = plan.setdefault("quality", {})
    if not q.get("catalog_id"):
        q["catalog_id"] = (catalog_mod.match(model, cat) or {}).get("id")
    return plan


def suggest_downloads(task: str, hw: dict, cat: dict, installed_ids: set, headroom: int = DEFAULT_HEADROOM, limit: int = 5,
                      runtimes: Optional[list] = None) -> list:
    """Catalog models not installed yet, filtered by what this machine can hold. Estimates only."""
    budget, _ = usable_vram(hw, headroom)
    ram = hw.get("ram", {}).get("total_bytes") or 0
    out = []
    for e in catalog_mod.for_task(task, cat):
        if e.get("id") in installed_ids:
            continue
        arts = [a for a in e.get("artifacts", []) if a.get("size_bytes") and a.get("runtime") != "manual"
                and (runtimes is None or a.get("runtime") in runtimes)]
        if not arts:
            continue
        a = min(arts, key=lambda x: abs((x["size_bytes"] or 0) - budget * 0.7))
        fit_arts = [x for x in arts if x["size_bytes"] * 1.15 + 0.8 * GB <= budget]
        if fit_arts:
            a = max(fit_arts, key=lambda x: x["size_bytes"])
            verdict = "fits"
        elif min(x["size_bytes"] for x in arts) <= budget + ram * 0.5:
            a = min(arts, key=lambda x: x["size_bytes"])
            verdict = "fits_offload"
        else:
            continue
        qd = e.get("quality") or {}
        q = (qd.get("per_task") or {}).get(task, qd.get("score"))
        out.append({"id": e["id"], "name": e.get("name"), "verdict": verdict, "artifact": a,
                    "license": e.get("license"), "quality": q, "estimated": True,
                    "why": f"{(a['size_bytes'] / GB):.1f} GB file; {budget / GB:.1f} GB usable on this GPU"})
    out.sort(key=lambda x: (x["verdict"] != "fits", -(x["quality"] or 0), -(x["artifact"]["size_bytes"])))
    return out[:limit]
