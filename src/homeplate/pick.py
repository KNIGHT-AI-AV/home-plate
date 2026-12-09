"""The default pipeline: scan, then non-test logic, then the lightweight evaluation (then install, see install.py)."""
from __future__ import annotations

import os
import time
from typing import Optional

from . import catalog as catalog_mod
from .evaluate import DEFAULT_BUDGET_S, evaluate
from .hardware import primary_gpu, scan_hardware, usable_vram
from .logic import DEFAULT_HEADROOM, plan_model, suggest_downloads
from .runtimes import all_models, scan_runtimes
from .runtimes.text import llama_server_binary, ollama_base
from .tasks import TASKS, resolve
from .util import GB, http_ok, now_iso

VIABLE = ("fits", "fits_offload", "fits_partial", "cpu_only", "experimental")


def scan(quick: bool = False) -> dict:
    t0 = time.time()
    hw = scan_hardware()
    rt = scan_runtimes()
    return {"schema": "homeplate.scan/1", "generated_at": now_iso(), "hardware": hw, **rt,
            "seconds": round(time.time() - t0, 1)}


def _dedupe(models: list) -> list:
    """One entry per set of weights. Ollama-store models are offered through Ollama when it runs,
    otherwise through llama.cpp. Several tags sharing one blob collapse to the plainest tag."""
    ollama_up = http_ok(ollama_base() + "/api/version")
    have_llama = bool(llama_server_binary())
    by_key: dict = {}
    for m in models:
        if m["runtime"] == "ollama" and not ollama_up and have_llama and m.get("status") == "ok":
            continue  # the llama.cpp copy of the same blob will represent it
        if m.get("via") == "ollama-store" and ollama_up:
            continue
        key = os.path.normcase(m.get("path") or m["id"])
        prev = by_key.get(key)
        rank = (bool((m.get("params_override") or {}).get("num_ctx")), len(m.get("name", "")))
        if prev is None or rank < prev[0]:
            by_key[key] = (rank, m)
    return [v[1] for v in by_key.values()]


def launch_hint(model: dict, plan: dict) -> Optional[dict]:
    if model["runtime"] == "ollama" and (http_ok(ollama_base() + "/api/version") or not (model.get("path") and llama_server_binary())):
        return {"base_url": ollama_base() + "/v1", "model": model["name"], "how": "Ollama's OpenAI-compatible API"}
    # Ollama is not answering: its weight file is a plain GGUF, so llama.cpp can serve it directly.
    if model.get("path") and llama_server_binary() and model.get("kind") in ("text", "embedding"):
        ctx = (plan.get("measured") or {}).get("max_ctx") or plan.get("target_ctx") or 8192
        ctx = min(ctx, max((plan.get("target_ctx") or 8192), 8192) * 4)
        cmd = [llama_server_binary(), "-m", model["path"], "-c", str(ctx), "-ngl", str((plan.get("placement") or {}).get("gpu_layers", 999)),
               "--host", "127.0.0.1", "--port", "8080", "-np", "1"]
        if (plan.get("placement") or {}).get("mode") == "moe-offload":
            cmd += ["--n-cpu-moe", str(plan["placement"]["n_cpu_moe"])]
        if plan.get("task") == "embeddings":
            cmd += ["--embedding"]
        if plan.get("task") == "vision" and model.get("projector"):
            cmd += ["--mmproj", model["projector"]]
        return {"base_url": "http://127.0.0.1:8080/v1", "model": model.get("name"), "command": cmd,
                "how": "llama.cpp server (OpenAI-compatible); or run: homeplate serve " + model["id"]}
    return None


def pick(task: str, stop_after: int = 3, top_n: int = 2, budget_s: float = DEFAULT_BUDGET_S,
         headroom_gb: float = DEFAULT_HEADROOM / GB, scan_result: Optional[dict] = None, downloads: bool = True,
         progress=None) -> dict:
    task = resolve(task)
    t0 = time.time()
    s = scan_result or scan()
    hw = s["hardware"]
    cat = catalog_mod.load_auto()
    headroom = int(headroom_gb * GB)
    out: dict = {"schema": "homeplate.pick/1", "task": task, "task_label": TASKS[task]["label"], "generated_at": now_iso(),
                 "stages_run": [1], "hardware": _hw_summary(hw, headroom), "catalog": {"origin": cat.get("_origin"),
                 "generated_at": cat.get("generated_at"), "models": len(cat.get("models", []))}}
    if stop_after == 1:
        out["scan"] = s
        return out
    models = _dedupe(all_models(s))
    plans = []
    for m in models:
        if m.get("kind") not in TASKS[task]["kinds"] and not (task == "vision" and m.get("kind") == "text"):
            continue
        plans.append((m, plan_model(m, task, hw, cat, headroom)))
    viable = sorted([p for p in plans if p[1].get("verdict") in VIABLE], key=lambda p: -(p[1].get("score") or 0))
    ruled = [p[1] for p in plans if p[1].get("verdict") not in VIABLE]
    out["stages_run"].append(2)
    out["seconds_scan_and_logic"] = round(time.time() - t0, 1)
    if stop_after >= 3:
        # Check from the top until top_n pass. A candidate that fails does not end the search, so one
        # broken or unlucky model cannot hand the pick to a slow one; at most top_n + 2 loads.
        evaluated, ok = [], []
        for cand in viable:
            if len(ok) >= top_n or len(evaluated) >= top_n + 2:
                break
            m, p = cand
            if progress:
                progress(f"evaluating {m['id']} ...")
            evaluate(m, p, hw, budget_s=budget_s)
            evaluated.append(cand)
            if p.get("verdict") == "verified":
                ok.append(cand)
        out["stages_run"].append(3)
        out["checked"] = len(evaluated)
        rest = [x for x in viable if not any(x is e for e in evaluated)]
        ranked = sorted(ok, key=lambda p: -(p[1].get("score") or 0)) + \
            [p for p in evaluated if not any(p is o for o in ok)] + rest
    else:
        ranked = viable
    out["ranked"] = [p[1] for p in ranked]
    out["ruled_out"] = ruled
    win = next((p for p in ranked if p[1].get("verdict") in ("verified",) + (VIABLE if stop_after < 3 else ())), None)
    if win:
        out["winner"] = {**win[1], "launch": launch_hint(win[0], win[1])}
    else:
        out["winner"] = None
    if downloads:
        installed = {(p[1].get("quality") or {}).get("catalog_id") for p in plans}
        out["downloads"] = suggest_downloads(task, hw, cat, installed, headroom)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _hw_summary(hw: dict, headroom: int) -> dict:
    g = primary_gpu(hw)
    usable, why = usable_vram(hw, headroom)
    return {"os": f"{hw['os']['system']} {hw['os']['release']}", "cpu": hw["cpu"]["name"],
            "ram_gb": round((hw["ram"].get("total_bytes") or 0) / GB, 1),
            "gpu": g["name"] if g else None, "vram_total_gb": round((g or {}).get("vram_total_bytes", 0) / GB, 1) if g else 0,
            "vram_usable_gb": round(usable / GB, 1), "vram_why": why}


def find_model(s: dict, query: str) -> Optional[dict]:
    """A model from the scan by id, name, Ollama tag or file path (exact first, then substring)."""
    q = query.lower()
    models = _dedupe(all_models(s)) + all_models(s)
    for m in models:
        if q in (m["id"].lower(), (m.get("name") or "").lower(), os.path.normcase(m.get("path") or "").lower()):
            return m
    for m in models:
        if q in m["id"].lower() or q in (m.get("name") or "").lower():
            return m
    return None


def default_task(m: dict) -> str:
    return {"embedding": "embeddings", "stt": "speech-to-text", "diffusion": m.get("task") or "text-to-image"}.get(m.get("kind"), "chat")


def check(query: str, task: Optional[str] = None, budget_s: float = DEFAULT_BUDGET_S,
          headroom_gb: float = DEFAULT_HEADROOM / GB) -> dict:
    """Stages 2 and 3 for one model (homeplate measure)."""
    s = scan()
    m = find_model(s, query)
    if not m:
        return {"verdict": "not_found", "query": query, "reasons": [f"no installed model matches '{query}'"]}
    task = resolve(task) if task else default_task(m)
    p = plan_model(m, task, s["hardware"], catalog_mod.load(), int(headroom_gb * GB))
    if p.get("verdict") in VIABLE:
        evaluate(m, p, s["hardware"], budget_s=budget_s)
    p["launch"] = launch_hint(m, p)
    return p
