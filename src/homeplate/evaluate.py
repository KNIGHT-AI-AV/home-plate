"""Stage 3: the lightweight evaluation. One load per candidate, then a few short probes inside a
time budget:

- warm-up generation, discarded (the first run includes kernel setup and is always slow)
- one burst of tokens for decode speed
- one real tool call when the task needs tools (the reply must come back as a tool call)
- one tiny quality probe for the task
- the memory the runtime actually allocated, read from its own load log, which also gives
  the exact KV cost per token, so the largest safe context is solved from a single load

Image models get two tiny low-step samples and an extrapolation to their default settings.
Speech models get a short synthetic clip, transcribed twice (first run discarded).
"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Optional

from .engines import LlamaServer, OllamaEngine, VramSampler, run_sd_cli
from .hardware import nvidia_used_bytes, primary_gpu
from .logic import RUNTIME_OVERHEAD, SWEEP_CAP, score_plan
from .runtimes.media import RECIPES, sd_cli_binary
from .runtimes.text import llama_server_binary, ollama_base
from .util import GB, MB, check_argv, home_dir, http_ok, is_mac, is_windows, run

DEFAULT_BUDGET_S = 45.0
WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                   "required": ["city"]}}}
TIME_TOOL = {"type": "function", "function": {
    "name": "get_time", "description": "Get the current local time in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
FX_TOOL = {"type": "function", "function": {
    "name": "convert_currency", "description": "Convert an amount between two currencies.",
    "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from_currency": {"type": "string"},
                                                    "to_currency": {"type": "string"}},
                   "required": ["amount", "from_currency", "to_currency"]}}}


def _content(resp: dict) -> str:
    try:
        return (resp["choices"][0]["message"].get("content") or "").strip()
    except (KeyError, IndexError, TypeError):
        return ""


def _tool_calls(resp: dict) -> list:
    try:
        calls = resp["choices"][0]["message"].get("tool_calls") or []
    except (KeyError, IndexError, TypeError):
        return []
    out = []
    for c in calls:
        fn = c.get("function", {})
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"_unparsed": args}
        out.append({"name": fn.get("name"), "arguments": args or {}})
    return out


def chat_answer(engine, prompt: str, max_tokens: int = 96) -> str:
    """Ask without thinking; if a reasoning model spends the budget thinking, give it more room once.
    An empty string means no answer arrived within the budget, which is not the same as a wrong answer."""
    r = engine.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens)
    text = _content(r)
    if not text:
        r = engine.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens * 24, think=True)
        text = _content(r)
    return text


def probe_tool(engine, prompt: str, tools: list, expect_name: str, expect_args: dict) -> dict:
    t0 = time.time()
    try:
        r = engine.chat([{"role": "user", "content": prompt}], tools=tools, max_tokens=512)
        calls = _tool_calls(r)
        if not calls and not _content(r):
            r = engine.chat([{"role": "user", "content": prompt}], tools=tools, max_tokens=2048, think=True)
            calls = _tool_calls(r)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)[:200], "seconds": round(time.time() - t0, 2)}
    ok = bool(calls) and calls[0]["name"] == expect_name
    if ok:
        for k, v in expect_args.items():
            got = str(calls[0]["arguments"].get(k, "")).lower()
            if str(v).lower() not in got:
                ok = False
    return {"ok": ok, "calls": calls[:2], "seconds": round(time.time() - t0, 2),
            "content": None if calls else _content(r)[:160]}


QUALITY_PROBES = {
    "chat": ("Reply with only the number: what is 17 multiplied by 23?", lambda s: "391" in s),
    "code": ("Reply with only a single Python expression that reverses the string s.",
             lambda s: "[::-1]" in s or "reversed(" in s),
    "agent": ("Reply with only the number: what is 17 multiplied by 23?", lambda s: "391" in s),
    "vision": None,
}

# Asked only when the first answer is wrong: one slip on one question should not rule a model out.
QUALITY_SECOND = {
    "chat": ("What is the capital of Japan? Reply with one word.", lambda s: "tokyo" in s.lower()),
    "code": ("Reply with only a single Python expression that gives the number of items in the list xs.",
             lambda s: "len(xs)" in s.replace(" ", "")),
    "agent": ("What is the capital of Japan? Reply with one word.", lambda s: "tokyo" in s.lower()),
}


def quality_check(ask, task: str) -> tuple:
    """(passed, answers, note). passed is None when no answer arrived (inconclusive), False only after
    two wrong answers to two different questions."""
    first = QUALITY_PROBES.get(task)
    if not first:
        return None, [], "no quality question for this task"
    a1 = ask(first[0])
    if not a1:
        return None, [a1], "no answer within the token budget (the model kept thinking), so quality was not checked"
    if first[1](a1):
        return True, [a1], None
    second = QUALITY_SECOND.get(task)
    if not second:
        return False, [a1], None
    a2 = ask(second[0])
    if not a2:
        return None, [a1, a2], "one wrong answer, then no answer within the token budget; quality not decided"
    if second[1](a2):
        return True, [a1, a2], "missed the first quality question, answered a second one correctly"
    return False, [a1, a2], None

FULL_QUALITY = [
    ("Reply with only the number: what is 17 multiplied by 23?", lambda s: "391" in s),
    ("Reply with only a single Python expression that reverses the string s.", lambda s: "[::-1]" in s or "reversed(" in s),
    ("What is the capital of Japan? Reply with one word.", lambda s: "tokyo" in s.lower()),
    ('Reply with only this JSON object filled in, nothing else: {"animal": "<a farm animal>", "legs": <its leg count>}',
     lambda s: _json_ok(s)),
    ("Reply with exactly three words describing the sea.", lambda s: len(s.strip().strip(".").split()) == 3),
]


def _json_ok(s: str) -> bool:
    s = s.strip().strip("`")
    if s.startswith("json"):
        s = s[4:]
    try:
        d = json.loads(s.strip())
        return isinstance(d, dict) and isinstance(d.get("legs"), (int, float)) and bool(d.get("animal"))
    except ValueError:
        return False


def _png(w: int = 64, h: int = 64) -> bytes:
    """A white image with a red square in the middle, built without any imaging library."""
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            inside = w // 4 <= x < 3 * w // 4 and h // 4 <= y < 3 * h // 4
            row += bytes((220, 20, 20) if inside else (255, 255, 255))
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", raw) + chunk(b"IEND", b""))


def probe_vision(engine) -> dict:
    import base64
    url = "data:image/png;base64," + base64.b64encode(_png()).decode()
    msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": "What color is the square in this image? Answer with one word."}]}]
    try:
        r = engine.chat(msg, max_tokens=64)
        text = _content(r)
        return {"ok": "red" in text.lower(), "answer": text[:60]}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)[:200]}


def _cos(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def probe_embeddings(engine, n: int = 32) -> dict:
    a, b, c = ("The cat sat on the mat.", "A cat was sitting on a rug.", "Quarterly revenue rose by eight percent.")
    try:
        engine.embeddings(["warm up"])
        e = engine.embeddings([a, b, c])
        t0 = time.time()
        engine.embeddings([f"Sentence number {i} about a different everyday topic." for i in range(n)])
        dt = time.time() - t0
    except Exception as ex:  # noqa: BLE001
        return {"ok": False, "error": str(ex)[:200]}
    sim_ab, sim_ac = _cos(e[0], e[1]), _cos(e[0], e[2])
    return {"ok": sim_ab > sim_ac + 0.05, "similar": round(sim_ab, 3), "unrelated": round(sim_ac, 3),
            "dims": len(e[0]), "items_per_second": round(n / dt, 1) if dt else None}


def _engine_for(model: dict, ctx: int, placement: dict, embedding: bool = False, vision: bool = False):
    """Pick how to load this model. Ollama models load through Ollama when it is running,
    otherwise through llama.cpp straight from Ollama's store (read-only)."""
    if model["runtime"] == "ollama" and http_ok(ollama_base() + "/api/version"):
        return OllamaEngine(ollama_base(), model["name"], ctx), "ollama"
    binary = llama_server_binary()
    if not binary or not model.get("path"):
        return None, "no runtime that can load this model was found"
    extra = []
    if placement.get("mode") == "moe-offload":
        extra += ["--n-cpu-moe", str(placement["n_cpu_moe"])]
    eng = LlamaServer(binary, model["path"], ctx, gpu_layers=placement.get("gpu_layers", 999),
                      mmproj=model.get("projector") if vision else None, embedding=embedding, extra=extra)
    return eng, "llama.cpp"


def solve_max_ctx(facts: dict, ctx: int, budget: int, backend: str, g: dict) -> Optional[int]:
    """From one load: KV bytes per token are exact (KV buffer / context). Compute buffers grow a little
    with context; we use the same small slope as stage 2. Returns the largest safe multiple of 1024."""
    b = facts.get("buffers", {})
    kv = b.get("kv_gpu") or 0
    if not kv or not ctx:
        return None
    kv_tok = kv / ctx
    slope = (g.get("n_embd") or 4096) * 0.4
    fixed = (b.get("model_gpu") or 0) + (b.get("rs_gpu") or 0) + (b.get("compute_gpu") or 0) - slope * ctx \
        + RUNTIME_OVERHEAD.get(backend, 0)
    n = int((budget - fixed) // (kv_tok + slope)) // 1024 * 1024
    limit = min(x for x in (g.get("context_length") or SWEEP_CAP, SWEEP_CAP) if x)
    return max(0, min(n, limit))


def gpu_total(facts: dict, backend: str) -> int:
    b = facts.get("buffers", {})
    return sum(v for k, v in b.items() if k.endswith("_gpu")) + RUNTIME_OVERHEAD.get(backend, 0)


def fast_text(model: dict, plan: dict, hw: dict, budget_s: float = DEFAULT_BUDGET_S, load_timeout: float = 300.0) -> dict:
    task = plan["task"]
    g = model.get("gguf") or {}
    gpu = primary_gpu(hw)
    backend = (gpu or {}).get("backend", "cpu")
    placement = plan.get("placement") or {"mode": "gpu", "gpu_layers": 999}
    ctx = plan.get("ctx_probe") or plan.get("target_ctx") or 8192
    if placement.get("mode") == "gpu":
        ctx = max(ctx, 1024)
    m = plan["measured"]
    budget = plan["estimated"].get("budget_bytes") or 0
    t_start = time.time()
    eng = None
    facts: dict = {}
    # At most two loads: the planned one, and one corrected from what the runtime really allocated.
    for attempt in range(2):
        eng, how = _engine_for(model, ctx, placement, embedding=(task == "embeddings"), vision=(task == "vision"))
        if eng is None:
            plan["stage"] = 3
            plan["verdict"] = "not_runnable"
            plan["reasons"].append(how)
            return plan
        m["engine"] = how
        m["ctx_loaded"] = ctx
        m["placement"] = dict(placement)
        if not eng.start(load_timeout):
            m["load_error"] = eng.error
            if attempt == 0 and placement.get("mode") == "gpu" and ctx > plan.get("target_ctx", 8192):
                ctx = plan.get("target_ctx", 8192)
                continue
            plan["verdict"] = "failed_to_load"
            plan["stage"] = 3
            plan["reasons"].append(f"failed to load: {eng.error}")
            return plan
        facts = eng.log_facts()
        used = gpu_total(facts, backend) if facts.get("buffers", {}).get("model_gpu") is not None else None
        if attempt == 0 and used and budget and used > budget and task != "embeddings":
            over = used - budget
            if placement.get("mode") == "moe-offload" and g.get("expert_layer_bytes"):
                extra = math.ceil(over / g["expert_layer_bytes"]) + 1
                placement = {**placement, "n_cpu_moe": placement["n_cpu_moe"] + extra}
                plan["reasons"].append(f"first load used {used / GB:.1f} GB, over the {budget / GB:.1f} GB budget; "
                                       f"reloading with {extra} more expert layers in system RAM")
            elif placement.get("mode") == "gpu":
                safe = solve_max_ctx(facts, ctx, budget, backend, g)
                if not safe or safe >= ctx:
                    break
                plan["reasons"].append(f"{ctx // 1024}K context used {used / GB:.1f} GB, over budget; reloading at {safe // 1024}K")
                ctx = safe
            else:
                break
            eng.stop()
            continue
        break
    plan["placement"] = placement
    try:
        m["load_seconds"] = round(eng.load_seconds or 0, 1)
        m["runtime_facts"] = facts
        if facts.get("buffers", {}).get("model_gpu") is not None:
            m["gpu_bytes_at_ctx"] = gpu_total(facts, backend)
            if m["gpu_bytes_at_ctx"] > budget > 0:
                plan["reasons"].append(f"uses {m['gpu_bytes_at_ctx'] / GB:.1f} GB on the GPU, more than the "
                                       f"{budget / GB:.1f} GB budget: expect slowdowns when other apps need memory")
            if facts.get("layers_total") is not None:
                m["layers_on_gpu"] = f"{facts.get('layers_on_gpu')}/{facts.get('layers_total')}"
                if placement.get("mode") == "gpu" and facts.get("layers_on_gpu", 0) < facts.get("layers_total", 0):
                    plan["reasons"].append("runtime put some layers on the CPU: this model spills at this context")
            if placement.get("mode") == "gpu" and task != "embeddings":
                m["max_ctx"] = solve_max_ctx(facts, ctx, budget, backend, g)
                m["kv_bytes_per_token"] = int(facts["buffers"].get("kv_gpu", 0) / ctx) if ctx else None
        t_probe = time.time()
        deadline = t_probe + budget_s
        probes: dict = {}
        if task == "embeddings":
            pe = probe_embeddings(eng)
            probes["embedding_sanity"] = pe.get("ok")
            m["items_per_second"] = pe.get("items_per_second")
            m["embedding"] = pe
        else:
            eng.completion("Count from one upward: one, two,", 8)  # warm-up, discarded
            r = eng.completion("Write a long list of fruit names, one per line:\n", 128)
            tps = (r.get("timings") or {}).get("predicted_per_second")
            m["tps"] = round(tps, 1) if tps else None
            m["tps_tokens"] = (r.get("timings") or {}).get("predicted_n")
            est = plan["estimated"].get("tps")
            if tps and est and placement.get("mode") == "gpu" and tps < 0.3 * est:
                plan["reasons"].append(f"measured {tps:.0f} tokens/s is far below the {est:.0f} expected: "
                                       "likely spilling into shared system memory (Windows) or a busy GPU")
            if task in ("agent",) and time.time() < deadline:
                tp = probe_tool(eng, "What's the weather in Lagos right now? Use the tool.", [WEATHER_TOOL],
                                "get_weather", {"city": "lagos"})
                probes["tool_call"] = tp["ok"]
                m["tool_call"] = tp
            if task == "vision" and time.time() < deadline:
                pv = probe_vision(eng)
                probes["vision"] = pv["ok"]
                m["vision_probe"] = pv
            qp = QUALITY_PROBES.get(task)
            if qp and time.time() < deadline:
                ok, answers, note = quality_check(lambda q: chat_answer(eng, q), task)
                probes["quality"] = ok
                m["quality_answer"] = " | ".join(a[:80] for a in answers)
                if note:
                    plan["reasons"].append(note)
            elif qp:
                probes["quality"] = None
                plan["reasons"].append("quality probe skipped: time budget used up")
        plan["probes"] = probes
        m["probe_seconds"] = round(time.time() - t_probe, 1)
        m["total_seconds"] = round(time.time() - t_start, 1)
    finally:
        eng.stop()
    plan["stage"] = 3
    if plan.get("verdict") in ("fits", "fits_offload", "fits_partial", "cpu_only"):
        failed = [k for k, v in (plan.get("probes") or {}).items() if v is False]
        if failed:
            plan["verdict"] = "failed_probe"
            plan["reasons"].append("failed: " + ", ".join(failed))
        else:
            plan["verdict"] = "verified"
    if m.get("tps"):
        plan["reasons"].append(f"measured {m['tps']} tokens/s (warm, run 1 discarded)")
    if m.get("max_ctx"):
        plan["reasons"].append(f"largest safe context: {m['max_ctx'] // 1024}K tokens (solved from the real KV size)")
    plan["score"] = score_plan(plan, task)
    return plan


# --------------------------------------------------------------------------------- images

def _fit_power(x1: float, y1: float, x2: float, y2: float) -> tuple:
    if x1 <= 0 or x2 <= 0 or y1 <= 0 or y2 <= 0 or x1 == x2:
        return y2, 1.0
    a = math.log(y2 / y1) / math.log(x2 / x1)
    a = min(max(a, 0.5), 2.0)
    return y2 / (x2 ** a), a


IMAGE_PROBES = ((512, 512, 3), (768, 768, 3))
CUDA_CONTEXT_BYTES = int(0.45 * GB)


def fast_image(model: dict, plan: dict, hw: dict, budget_s: float = 90.0) -> dict:
    """Two small runs with few steps. Steps after the first show the steady speed (the first step also
    moves weights onto the GPU); the runtime's own log gives weight and work-buffer sizes. Then
    scale to the model's default resolution and step count."""
    binary = sd_cli_binary()
    recipe = next((r for r in RECIPES if r["id"] == model.get("recipe")), None)
    plan["stage"] = 3
    if not binary or not recipe:
        plan["verdict"] = "not_runnable"
        plan["reasons"].append("stable-diffusion.cpp not found" if not binary else "no recipe for this model")
        return plan
    d = recipe["defaults"]
    down = recipe.get("latent_down", 16)
    runs = []
    t0 = time.time()
    # Loading the weights dominates a short run, so when the default size fits, one 3-step run at that
    # size is both faster and more accurate than two small ones. Otherwise sample small and scale up.
    est = plan.get("estimated") or {}
    at_target = d.get("frames", 1) == 1 and plan.get("verdict") == "fits" and         (est.get("peak_bytes") or 0) <= (est.get("budget_bytes") or 0)
    probes = [(d["width"], d["height"], 3)] if at_target else list(IMAGE_PROBES)
    plan["measured"]["probe_plan"] = "one 3-step run at the default size" if at_target else "two small runs, scaled up"
    for w, h, s in probes:
        r = run_sd_cli(binary, model, recipe, w, h, s, frames=1, timeout=max(120.0, budget_s * 2))
        runs.append({k: v for k, v in r.items() if k != "output"})
        if not r["ok"]:
            plan["verdict"] = "failed_to_load"
            plan["reasons"].append(f"sample failed: {r.get('error')}")
            plan["measured"]["runs"] = runs
            return plan
    m = plan["measured"]
    m["runs"] = runs
    m["probe_seconds"] = round(time.time() - t0, 1)
    est = extrapolate_image(runs, d, down)
    m.update(est)
    plan["verdict"] = "verified"
    how = (f"measured with a short 3-step run at {d['width']}x{d['height']}" if at_target else
           f"measured with two small samples ({IMAGE_PROBES[0][0]}px and {IMAGE_PROBES[1][0]}px)")
    plan["reasons"].append(f"{how}; at {d['width']}x{d['height']} with {d['steps']} steps: about {est['est_seconds_first_image']} s for the first image (includes loading "
                           f"{est['est_load_seconds']} s), {est['est_seconds_per_image']} s for each one after, "
                           f"{est['est_peak_vram_gb']} GB peak GPU memory")
    if est.get("est_peak_vram_gb") and plan["estimated"].get("budget_bytes") and est["est_peak_vram_gb"] * GB > plan["estimated"]["budget_bytes"]:
        plan["reasons"].append("peak memory at default settings is above what is free now: use a smaller size or close other apps")
    return plan


def _pow_fit_eval(x1: float, y1: float, x2: float, y2: float, x: float) -> tuple:
    c, a = _fit_power(x1, y1, x2, y2)
    return c * x ** a, a


def extrapolate_image(runs: list, d: dict, down: int) -> dict:
    """Steady seconds per step follow tokens^alpha (alpha from the two samples). Work buffers grow in
    proportion to latent tokens (diffusion) and pixels (VAE decode). Weights stay the same size."""
    r1, r2 = runs[0], runs[-1]
    frames = d.get("frames", 1)

    def toks(r):
        return (r["width"] // down) * (r["height"] // down) * max(r.get("frames", 1), 1)

    T1, T2 = toks(r1), toks(r2)
    T = (d["width"] // down) * (d["height"] // down) * frames
    P2 = r2["width"] * r2["height"] * max(r2.get("frames", 1), 1)
    P = d["width"] * d["height"] * frames
    if len(runs) == 1 or T1 == T2:
        per_step, alpha = (r2["step_seconds"] or 0.01) * (T / T2) ** 1.1, None  # same size: exact; else assume a little over linear
    else:
        per_step, alpha = _pow_fit_eval(T1, r1["step_seconds"] or 0.01, T2, r2["step_seconds"] or 0.01, T)
    decode = (r2.get("decode_seconds") or 0) * P / max(P2, 1)
    encode = max((r2.get("encode_seconds") or 0) - ((r2.get("load_parts") or [0])[0] if r2.get("load_parts") else 0), 0.05)
    load = r2.get("load_seconds") or 0
    next_image = encode + per_step * d["steps"] + decode
    first_image = load + next_image
    comp = r2.get("compute_mb") or {}
    vae_c = max((v for k, v in comp.items() if "vae" in k.lower()), default=0.0) * P / max(P2, 1)
    dit_c = max((v for k, v in comp.items() if "vae" not in k.lower()), default=0.0) * T / max(T2, 1)
    params = r2.get("params_vram_mb") or r2.get("params_mb") or 0
    peak = (params + max(vae_c, dit_c)) * MB + CUDA_CONTEXT_BYTES
    return {"est_seconds_per_step": round(per_step, 3), "alpha": round(alpha, 2) if alpha else None, "est_load_seconds": round(load, 1),
            "est_seconds_per_image": round(next_image, 1), "est_seconds_first_image": round(first_image, 1),
            "est_peak_vram_gb": round(peak / GB, 2), "est_work_buffers_gb": round(max(vae_c, dit_c) / 1024, 2), "target": d}


# --------------------------------------------------------------------------------- speech

PROBE_TEXT = "Local models keep your words on your own computer, and a quick check finds the one that runs best."
LONG_TEXT = ("The quick brown fox jumps over the lazy dog. Local models keep your words on your own machine. "
             "A fast check now saves a slow surprise later. Measure first, then choose the model that fits. "
             "Seven bright kites drifted over the quiet harbor at noon. Please send the report by Friday afternoon.")


def make_speech(text: str, name: str) -> Optional[str]:
    """Synthesize a probe clip with the OS voice (Windows SAPI, macOS say, or espeak-ng). Nothing is downloaded."""
    import hashlib
    out = home_dir() / "cache" / f"{name}-{hashlib.sha256(text.encode()).hexdigest()[:10]}.wav"
    if out.exists():
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if is_windows():
        ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); "
              f"$s.SetOutputToWaveFile('{out}', $f); $s.Rate = 0; $s.Speak('{text}'); $s.Dispose()")
        run(["powershell", "-NoProfile", "-Command", ps], timeout=60)
    elif is_mac():
        run(["say", "-o", str(out), "--data-format=LEI16@16000", text], timeout=60)
    else:
        run(["espeak-ng", "-w", str(out), text], timeout=60)
    return str(out) if out.exists() and out.stat().st_size > 1000 else None


def wav_seconds(path: str) -> float:
    import wave
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def wer(ref: str, hyp: str) -> float:
    import re
    r = re.findall(r"[a-z0-9']+", ref.lower())
    h = re.findall(r"[a-z0-9']+", hyp.lower())
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return round(d[len(h)] / max(len(r), 1), 3)


STT_CHILD = r'''
import json, sys, time
cfg = json.loads(sys.argv[1])
res = {"runs": []}
def go():
    if cfg["runtime"] == "faster-whisper":
        from faster_whisper import WhisperModel
        tried = []
        for dev, ct in (("cuda", "float16"), ("cpu", "int8")):
            if cfg.get("cpu_only") and dev == "cuda":
                continue
            try:
                m = WhisperModel(cfg["path"], device=dev, compute_type=ct)
                def tr(p):
                    segs, info = m.transcribe(p, beam_size=1, language="en", vad_filter=False)
                    return " ".join(s.text.strip() for s in segs)
                tr(cfg["audio"])  # first inference: proves the device really works; also the discarded warm run
                res["device"] = dev
                return tr
            except Exception as e:
                tried.append(f"{dev}: {str(e)[:160]}")
                res["device_failures"] = tried
        raise RuntimeError("; ".join(tried))
    else:
        import onnx_asr, onnxruntime as ort
        prov = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        m = onnx_asr.load_model(cfg["model_name"], cfg["path"], quantization=cfg.get("quant"), providers=prov)
        res["device"] = prov[0]
        def tr(p):
            return m.recognize(p)
        tr(cfg["audio"])
        return tr
t0 = time.time()
fn = go()
res["load_seconds"] = round(time.time() - t0, 2)
for i in range(cfg["runs"]):
    t = time.time(); text = fn(cfg["audio"]); dt = time.time() - t
    res["runs"].append({"seconds": round(dt, 3), "text": text})
print("@@RESULT@@" + json.dumps(res))
'''


def _onnx_asr_name(repo: str) -> tuple:
    low = repo.lower()
    if "parakeet-tdt-0.6b-v3" in low:
        return "nemo-parakeet-tdt-0.6b-v3", None
    if "parakeet-tdt-0.6b-v2" in low:
        return "nemo-parakeet-tdt-0.6b-v2", None
    if "canary-1b-v2" in low:
        return "nemo-canary-1b-v2", None
    return repo, None


def run_stt(model: dict, audio: str, runs: int, python: str, timeout: float = 300) -> dict:
    cfg = {"runtime": model["runtime"], "path": model["path"], "audio": audio, "runs": runs}
    if model["runtime"] == "onnx-asr":
        name, quant = _onnx_asr_name(model["name"])
        files = os.listdir(model["path"])
        if any("int8" in f for f in files):
            quant = "int8"
        cfg.update({"model_name": name, "quant": quant})
    flags = 0x08000000 if is_windows() else 0
    try:
        check_argv([python])
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    with VramSampler() as vs:
        before = nvidia_used_bytes()
        try:
            p = subprocess.run([python, "-c", STT_CHILD, json.dumps(cfg)], capture_output=True, text=True,
                               timeout=timeout, creationflags=flags, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "timed out"}
    out = p.stdout or ""
    if "@@RESULT@@" not in out:
        err = (p.stderr or out).strip().splitlines()
        return {"ok": False, "error": (err[-1] if err else f"exit {p.returncode}")[:300]}
    res = json.loads(out.split("@@RESULT@@", 1)[1].strip())
    res["ok"] = True
    res["vram_peak_delta"] = (vs.peak - before) if (vs.peak and before) else None
    return res


def fast_stt(model: dict, plan: dict, hw: dict) -> dict:
    from .files import python_with
    plan["stage"] = 3
    pkg = "faster_whisper" if model["runtime"] == "faster-whisper" else "onnx_asr"
    py = python_with(pkg)
    audio = make_speech(PROBE_TEXT, "probe-short")
    if not py or not audio:
        plan["verdict"] = "not_runnable"
        plan["reasons"].append("no Python with the speech package" if not py else "could not synthesize a probe clip")
        return plan
    r = run_stt(model, audio, runs=1, python=py)
    m = plan["measured"]
    if not r.get("ok"):
        plan["verdict"] = "failed_to_load"
        plan["reasons"].append(f"failed: {r.get('error')}")
        return plan
    secs = wav_seconds(audio)
    run1 = r["runs"][-1]
    m.update({"device": r.get("device"), "device_failures": r.get("device_failures"), "load_seconds": r.get("load_seconds"),
              "audio_seconds": round(secs, 2), "seconds": run1["seconds"],
              "x_realtime": round(secs / run1["seconds"], 1) if run1["seconds"] else None,
              "wer": wer(PROBE_TEXT, run1["text"]), "transcript": run1["text"][:200],
              "vram_peak_delta_gb": round(r["vram_peak_delta"] / GB, 2) if r.get("vram_peak_delta") else None})
    if r.get("device_failures"):
        plan["reasons"].append("GPU attempt failed at the first real transcription, fell back to CPU: " + r["device_failures"][0][:120])
    plan["verdict"] = "verified" if m["wer"] <= 0.25 else "failed_probe"
    plan["reasons"].append(f"{m['x_realtime']}x real time on {m['device']}, word error {m['wer']:.0%} on a synthetic clip")
    q = plan.get("quality", {}).get("score", 70)
    plan["score"] = stt_score(q, m["wer"], m["x_realtime"])
    if (m["x_realtime"] or 0) < 1:
        plan["reasons"].append("slower than real time on this machine, so it ranks below faster models")
    return plan


def stt_score(quality: float, wer_: float, x_realtime: Optional[float]) -> float:
    """Ranking score for a speech-to-text model.

    The quality prior (published word-error tiers) carries most of the weight. The measured word error
    counts a little: it comes from one short synthetic clip, where one word is already about 2%, so it
    works as a sanity check, not a ranking. Speed adds up to 10 points, and a model slower than real
    time loses 25, because it cannot keep up with live speech on this machine.
    """
    x = x_realtime or 0
    score = quality - 20 * wer_ + min(10, math.log2(max(x, 1)))
    if x < 1:
        score -= 25
    return round(score, 1)


def evaluate(model: dict, plan: dict, hw: dict, budget_s: float = DEFAULT_BUDGET_S) -> dict:
    kind = model.get("kind")
    if kind == "stt":
        return fast_stt(model, plan, hw)
    if kind == "diffusion":
        return fast_image(model, plan, hw, budget_s=max(budget_s, 90.0))
    return fast_text(model, plan, hw, budget_s=budget_s)
