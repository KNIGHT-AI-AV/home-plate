"""`homeplate validate`: is the fast check accurate? Compare it with a full measurement on this machine.

Full measurement, per text model:
- context sweep: binary search over loads for the largest context that keeps every layer on the
  GPU and stays inside the same memory budget the fast check used (to 1024 tokens)
- for mixture-of-experts models that need offload: the fewest expert layers in system RAM that fit
- decode speed: run 1 discarded, then 5 runs of 512 tokens, median
- capabilities: 3 tool-call probes and 5 quality probes instead of 1 each
Image models: the full default settings, twice, against the two-sample extrapolation.
Speech models: a longer clip, 3 timed runs after a discarded one, against the short-clip check.
Then the pick made from fast numbers is compared with the pick made from full numbers.
"""
from __future__ import annotations

import copy
import json
import math
import statistics
import time
from pathlib import Path
from typing import Optional

from . import catalog as catalog_mod
from .engines import LlamaServer, run_sd_cli
from .evaluate import (FULL_QUALITY, stt_score, FX_TOOL, LONG_TEXT, PROBE_TEXT, TIME_TOOL, WEATHER_TOOL, chat_answer, fast_image,
                       fast_stt, fast_text, gpu_total, make_speech, probe_tool, run_stt, wav_seconds, wer)
from .hardware import primary_gpu, scan_hardware
from .logic import DEFAULT_HEADROOM, SWEEP_CAP, plan_model, score_plan
from .pick import VIABLE, _dedupe, scan
from .runtimes import all_models
from .runtimes.media import RECIPES, sd_cli_binary
from .runtimes.text import llama_server_binary
from .tasks import TASKS
from .util import GB, home_dir, now_iso


def _load_facts(model: dict, ctx: int, placement: dict) -> dict:
    extra = ["--n-cpu-moe", str(placement["n_cpu_moe"])] if placement.get("mode") == "moe-offload" else []
    s = LlamaServer(llama_server_binary(), model["path"], ctx, gpu_layers=placement.get("gpu_layers", 999), extra=extra)
    ok = s.start(400)
    facts = s.log_facts() if ok else {}
    s.stop()
    return {"ok": ok, "facts": facts, "error": s.error, "load_seconds": s.load_seconds}


def _fits(res: dict, budget: int, backend: str) -> bool:
    f = res["facts"]
    if not res["ok"] or f.get("buffers", {}).get("model_gpu") is None:
        return False
    if f.get("layers_total") and f.get("layers_on_gpu", 0) < f["layers_total"]:
        return False
    return gpu_total(f, backend) <= budget


def sweep_ctx(model: dict, budget: int, backend: str, log=print) -> dict:
    g = model["gguf"]
    hi_cap = min(g.get("context_length") or SWEEP_CAP, SWEEP_CAP)
    lo, hi = 0, hi_cap // 4096  # in units of 4096
    loads = 0
    # Coarse binary search on a 4096 grid, then refine to 1024.
    while lo < hi:
        mid = (lo + hi + 1) // 2
        res = _load_facts(model, mid * 4096, {"mode": "gpu", "gpu_layers": 999})
        loads += 1
        ok = _fits(res, budget, backend)
        log(f"    sweep ctx {mid * 4096}: {'fits' if ok else 'over'}"
            f" ({gpu_total(res['facts'], backend) / GB:.2f} GB)" if res["facts"].get("buffers") else f"    sweep ctx {mid * 4096}: failed")
        if ok:
            lo = mid
        else:
            hi = mid - 1
    best = lo * 4096
    if best and best < hi_cap:
        for extra in (3072, 2048, 1024):
            c = best + extra
            if c > hi_cap:
                continue
            res = _load_facts(model, c, {"mode": "gpu", "gpu_layers": 999})
            loads += 1
            if _fits(res, budget, backend):
                best = c
                break
    return {"max_ctx": best, "loads": loads}


def sweep_moe(model: dict, ctx: int, budget: int, backend: str, start_k: int, log=print) -> dict:
    n = model["gguf"]["n_layer"]
    lo, hi = 0, n  # find minimal k that fits
    loads = 0
    k_try = max(0, start_k - 2)
    # Bracket around the fast answer first: cheaper than a blind search when the fast answer is close.
    while lo < hi:
        mid = (lo + hi) // 2 if loads else min(k_try, n - 1)
        res = _load_facts(model, ctx, {"mode": "moe-offload", "n_cpu_moe": mid, "gpu_layers": 999})
        loads += 1
        ok = _fits(res, budget, backend)
        log(f"    sweep n_cpu_moe {mid}: {'fits' if ok else 'over'}")
        if ok:
            hi = mid
        else:
            lo = mid + 1
    return {"n_cpu_moe": lo, "loads": loads}


def full_text(model: dict, plan: dict, budget: int, backend: str, log=print) -> dict:
    t0 = time.time()
    out: dict = {}
    placement = copy.deepcopy(plan.get("placement") or {"mode": "gpu", "gpu_layers": 999})
    if placement.get("mode") == "gpu":
        sw = sweep_ctx(model, budget, backend, log)
        out["max_ctx"], out["sweep_loads"] = sw["max_ctx"], sw["loads"]
        ctx = plan["measured"].get("ctx_loaded") or plan.get("target_ctx")
    else:
        ctx = plan.get("target_ctx") or 32768
        sw = sweep_moe(model, ctx, budget, backend, placement.get("n_cpu_moe", 0), log)
        placement["n_cpu_moe"] = sw["n_cpu_moe"]
        out["n_cpu_moe"], out["sweep_loads"] = sw["n_cpu_moe"], sw["loads"]
    extra = ["--n-cpu-moe", str(placement["n_cpu_moe"])] if placement.get("mode") == "moe-offload" else []
    eng = LlamaServer(llama_server_binary(), model["path"], ctx, gpu_layers=placement.get("gpu_layers", 999), extra=extra)
    if not eng.start(400):
        out["error"] = eng.error
        return out
    try:
        eng.completion("Count from one upward: one, two,", 32)  # discarded
        runs = []
        for _ in range(5):
            r = eng.completion("Write a long list of fruit names, one per line:\n", 512)
            runs.append((r.get("timings") or {}).get("predicted_per_second") or 0)
        out["tps_runs"] = [round(x, 1) for x in runs]
        out["tps"] = round(statistics.median(runs), 1)
        out["tps_spread_pct"] = round((max(runs) - min(runs)) / statistics.median(runs) * 100, 1) if runs else None
        tools = [
            probe_tool(eng, "What's the weather in Lagos right now? Use the tool.", [WEATHER_TOOL], "get_weather", {"city": "lagos"}),
            probe_tool(eng, "What time is it in Tokyo? Use a tool.", [WEATHER_TOOL, TIME_TOOL, FX_TOOL], "get_time", {"city": "tokyo"}),
            probe_tool(eng, "Convert 100 US dollars to euros using the tool.", [WEATHER_TOOL, TIME_TOOL, FX_TOOL],
                       "convert_currency", {"amount": "100", "from_currency": "usd", "to_currency": "eur"}),
        ]
        out["tool_probes"] = [t["ok"] for t in tools]
        qual = []
        for prompt, test in FULL_QUALITY:
            qual.append(bool(test(chat_answer(eng, prompt))))
        out["quality_probes"] = qual
    finally:
        eng.stop()
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _rescored(plan: dict, task: str, full: Optional[dict]) -> float:
    p = copy.deepcopy(plan)
    if full:
        p["measured"]["tps"] = full.get("tps") or p["measured"].get("tps")
        if full.get("max_ctx") is not None:
            p["measured"]["max_ctx"] = full["max_ctx"]
        probes = {}
        if task == "agent" and full.get("tool_probes"):
            probes["tool_call"] = sum(full["tool_probes"]) >= 2
        if full.get("quality_probes"):
            probes["quality"] = sum(full["quality_probes"]) / len(full["quality_probes"]) >= 0.6
        p["probes"] = probes
    return score_plan(p, task)


def validate_text(s: dict, cat: dict, headroom: int, tasks=("chat", "agent"), only: Optional[list] = None, log=print) -> dict:
    hw = s["hardware"]
    backend = (primary_gpu(hw) or {}).get("backend", "cpu")
    models = [m for m in _dedupe(all_models(s)) if m.get("kind") == "text" and m.get("gguf")]
    if only:
        models = [m for m in models if any(o.lower() in (m["id"] + m.get("name", "")).lower() for o in only)]
    rows, per_model = [], {}
    for m in models:
        plan = plan_model(m, "agent", hw, cat, headroom)
        if plan.get("verdict") not in VIABLE:
            rows.append({"model": m.get("name"), "stage2": plan.get("verdict"), "reason": (plan.get("reasons") or [""])[0]})
            continue
        log(f"  {m['name']}: fast check ...")
        hw_now = scan_hardware()  # fresh free-memory reading; both fast and full use this same budget
        plan = plan_model(m, "agent", hw_now, cat, headroom)
        budget = plan["estimated"]["budget_bytes"]
        t0 = time.time()
        fast_text(m, plan, hw_now)
        fast_s = round(time.time() - t0, 1)
        if plan.get("verdict") in ("failed_to_load", "not_runnable"):
            rows.append({"model": m.get("name"), "stage2": "viable", "fast": plan["verdict"], "reason": plan["reasons"][-1]})
            continue
        log(f"  {m['name']}: full measurement ...")
        full = full_text(m, plan, budget, backend, log)
        fm = plan["measured"]
        row = {"model": m.get("name"), "placement": plan.get("placement", {}).get("mode"),
               "budget_gb": round(budget / GB, 2), "fast_seconds": fast_s, "full_seconds": full.get("seconds"),
               "stage2_max_ctx": plan["estimated"].get("max_ctx"), "fast_max_ctx": fm.get("max_ctx"), "full_max_ctx": full.get("max_ctx"),
               "fast_tps": fm.get("tps"), "full_tps": full.get("tps"), "full_tps_runs": full.get("tps_runs"),
               "fast_tool": (plan.get("probes") or {}).get("tool_call"), "full_tools": full.get("tool_probes"),
               "fast_quality": (plan.get("probes") or {}).get("quality"), "full_quality": full.get("quality_probes"),
               "fast_n_cpu_moe": plan.get("placement", {}).get("n_cpu_moe"), "full_n_cpu_moe": full.get("n_cpu_moe"),
               "error": full.get("error")}
        if row["fast_tps"] and row["full_tps"]:
            row["tps_error_pct"] = round((row["fast_tps"] - row["full_tps"]) / row["full_tps"] * 100, 1)
        if row["fast_max_ctx"] is not None and row["full_max_ctx"] is not None:
            row["ctx_diff"] = row["fast_max_ctx"] - row["full_max_ctx"]
            row["ctx_conservative_or_equal"] = row["ctx_diff"] <= 0
        rows.append(row)
        per_model[m["id"]] = (m, plan, full)
    picks = {}
    for task in tasks:
        fast_rank, full_rank = [], []
        for mid, (m, plan, full) in per_model.items():
            pf = copy.deepcopy(plan)
            pf["task"] = task
            fast_rank.append((score_plan(_task_probes(pf, task), task), m["name"]))
            full_rank.append((_rescored(pf, task, full), m["name"]))
        fast_rank.sort(reverse=True)
        full_rank.sort(reverse=True)
        picks[task] = {"fast_pick": fast_rank[0][1] if fast_rank else None, "full_pick": full_rank[0][1] if full_rank else None,
                       "fast_order": [n for _, n in fast_rank], "full_order": [n for _, n in full_rank]}
        picks[task]["same"] = picks[task]["fast_pick"] == picks[task]["full_pick"]
    return {"rows": rows, "picks": picks}


def _task_probes(plan: dict, task: str) -> dict:
    """The agent-task fast check ran a tool probe; for other tasks only the quality probe counts."""
    if task != "agent":
        plan["probes"] = {k: v for k, v in (plan.get("probes") or {}).items() if k != "tool_call"}
    return plan


def validate_image(s: dict, headroom: int, log=print) -> list:
    rows = []
    hw = s["hardware"]
    for m in [x for x in all_models(s) if x.get("kind") == "diffusion" and x.get("status") == "ok"]:
        plan = plan_model(m, m.get("task") or "text-to-image", hw, {}, headroom)
        if plan.get("verdict") not in VIABLE:
            continue
        recipe = next(r for r in RECIPES if r["id"] == m["recipe"])
        if recipe["task"] not in ("text-to-image",):
            continue
        log(f"  {m['name']}: fast check (two tiny samples) ...")
        t0 = time.time()
        fast_image(m, plan, hw)
        fast_s = round(time.time() - t0, 1)
        d = recipe["defaults"]
        log(f"  {m['name']}: full run at {d['width']}x{d['height']}, {d['steps']} steps (x2) ...")
        t1 = time.time()
        runs = [run_sd_cli(sd_cli_binary(), m, recipe, d["width"], d["height"], d["steps"]) for _ in range(2)]
        full_s = round(time.time() - t1, 1)
        good = [r for r in runs if r["ok"]]
        if not good:
            rows.append({"model": m["name"], "error": runs[-1].get("error")})
            continue
        r = good[-1]
        full_first = statistics.median(x["total_generate_seconds"] for x in good)
        enc = max((r.get("encode_seconds") or 0) - (r.get("load_parts") or [0])[0], 0.05)
        full_next = enc + r["step_seconds"] * r["steps"] + (r.get("decode_seconds") or 0)
        comp = r.get("compute_mb") or {}
        full_peak_log = ((r.get("params_vram_mb") or 0) + max(comp.values() or [0])) / 1024 + 0.45
        full_peak_smi = max((x["vram_peak"] or 0) - (x["vram_before"] or 0) for x in good) / GB
        est = plan["measured"]

        def err(a, b):
            return round((a - b) / b * 100, 1) if a and b else None
        rows.append({"model": m["name"], "target": f"{d['width']}x{d['height']}, {d['steps']} steps",
                     "fast_seconds": fast_s, "full_seconds": full_s,
                     "fast_step_s": est.get("est_seconds_per_step"), "full_step_s": round(r["step_seconds"], 3),
                     "step_error_pct": err(est.get("est_seconds_per_step"), r["step_seconds"]),
                     "fast_first_image_s": est.get("est_seconds_first_image"), "full_first_image_s": round(full_first, 1),
                     "first_image_error_pct": err(est.get("est_seconds_first_image"), full_first),
                     "fast_next_image_s": est.get("est_seconds_per_image"), "full_next_image_s": round(full_next, 1),
                     "next_image_error_pct": err(est.get("est_seconds_per_image"), full_next),
                     "fast_peak_gb": est.get("est_peak_vram_gb"), "full_peak_gb_log": round(full_peak_log, 2),
                     "full_peak_gb_nvidia_smi": round(full_peak_smi, 2), "alpha": est.get("alpha"),
                     "full_runs_first_image_s": [x["total_generate_seconds"] for x in good]})
    return rows


def validate_stt(s: dict, log=print) -> list:
    from .files import python_with
    rows = []
    hw = s["hardware"]
    long_audio = make_speech(LONG_TEXT, "probe-long")
    for m in [x for x in all_models(s) if x.get("kind") == "stt" and x.get("status") == "ok"]:
        plan = plan_model(m, "speech-to-text", hw, {}, DEFAULT_HEADROOM)
        log(f"  {m['name']}: fast check ...")
        t0 = time.time()
        fast_stt(m, plan, hw)
        fast_s = round(time.time() - t0, 1)
        if plan.get("verdict") != "verified" and plan.get("verdict") != "failed_probe":
            rows.append({"model": m["name"], "fast": plan.get("verdict"), "reason": plan["reasons"][-1]})
            continue
        log(f"  {m['name']}: full measurement (long clip, 3 timed runs) ...")
        py = python_with("faster_whisper" if m["runtime"] == "faster-whisper" else "onnx_asr")
        t1 = time.time()
        r = run_stt(m, long_audio, runs=3, python=py, timeout=900)
        full_s = round(time.time() - t1, 1)
        if not r.get("ok"):
            rows.append({"model": m["name"], "error": r.get("error")})
            continue
        secs = wav_seconds(long_audio)
        med = statistics.median(x["seconds"] for x in r["runs"])
        full_x = round(secs / med, 1)
        full_wer = statistics.median(wer(LONG_TEXT, x["text"]) for x in r["runs"])
        fm = plan["measured"]
        rows.append({"model": m["name"], "device_fast": fm.get("device"), "device_full": r.get("device"),
                     "fast_seconds": fast_s, "full_seconds": full_s,
                     "fast_x_realtime": fm.get("x_realtime"), "full_x_realtime": full_x,
                     "speed_error_pct": round((fm["x_realtime"] - full_x) / full_x * 100, 1) if fm.get("x_realtime") else None,
                     "fast_wer": fm.get("wer"), "full_wer": full_wer, "fast_score": plan.get("score"),
                     "quality": (plan.get("quality") or {}).get("score", 70)})
    pick = stt_pick_agreement(rows)
    if pick:
        rows.append(pick)
    return rows


def stt_pick_agreement(rows: list) -> Optional[dict]:
    """Would the fast check and the full measurement pick the same speech model? Both use the real pick score."""
    ok = [r for r in rows if r.get("full_wer") is not None and r.get("fast_wer") is not None]
    if not ok:
        return None
    def q(r):
        if r.get("quality") is not None:
            return r["quality"]
        # runs saved before the quality field existed: recover the prior from the old fast score
        return r["fast_score"] + 100 * r["fast_wer"] - min(10, math.log2(max(r["fast_x_realtime"] or 1, 1)))
    fast_pick = max(ok, key=lambda r: stt_score(q(r), r["fast_wer"], r["fast_x_realtime"]))["model"]
    full_pick = max(ok, key=lambda r: stt_score(q(r), r["full_wer"], r["full_x_realtime"]))["model"]
    return {"pick": True, "fast_pick": fast_pick, "full_pick": full_pick, "same": fast_pick == full_pick}


def run_validation(kinds=("text", "image", "stt"), only: Optional[list] = None, headroom_gb: float = DEFAULT_HEADROOM / GB,
                   install_task: Optional[str] = None, yes: bool = False, log=print) -> dict:
    t0 = time.time()
    s = scan()
    cat = catalog_mod.load()
    headroom = int(headroom_gb * GB)
    res: dict = {"schema": "homeplate.validate/1", "generated_at": now_iso(),
                 "machine": {"gpu": (primary_gpu(s["hardware"]) or {}).get("name"), "os": s["hardware"]["os"]["system"],
                             "ram_gb": round((s["hardware"]["ram"]["total_bytes"] or 0) / GB, 1)},
                 "headroom_gb": headroom_gb}
    if install_task:
        from .install import get
        log(f"install path: homeplate get --task {install_task}")
        res["install"] = get(install_task, yes=yes)
    if "text" in kinds:
        log("text models:")
        res["text"] = validate_text(s, cat, headroom, only=only, log=log)
    if "image" in kinds:
        log("image models:")
        res["image"] = validate_image(s, headroom, log=log)
    if "stt" in kinds:
        log("speech models:")
        res["stt"] = validate_stt(s, log=log)
    res["seconds"] = round(time.time() - t0, 1)
    out = home_dir() / "runs" / f"validate-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["saved_to"] = str(out)
    return res


def table(res: dict) -> str:
    """Markdown tables for the README and the receipt."""
    L = []
    t = res.get("text")
    if t:
        L += ["### Text models: fast check vs full measurement", "",
              "| Model | Placement | Fast tok/s | Full tok/s (median of 5) | Error | Fast max ctx | Full max ctx (sweep) | Conservative? | Tools fast / full | Quality fast / full | Fast check s | Full s |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in t["rows"]:
            if "fast_tps" not in r:
                L.append(f"| {r['model']} | ruled out in stage 2 or failed: {r.get('reason', '')[:70]} | | | | | | | | | | |")
                continue
            ctxf = r.get("fast_max_ctx") if r.get("placement") == "gpu" else f"n_cpu_moe {r.get('fast_n_cpu_moe')}"
            ctxF = r.get("full_max_ctx") if r.get("placement") == "gpu" else f"n_cpu_moe {r.get('full_n_cpu_moe')}"
            cons = ("yes" if r.get("ctx_conservative_or_equal") else "no") if r.get("placement") == "gpu" else \
                ("yes" if (r.get("fast_n_cpu_moe") or 0) >= (r.get("full_n_cpu_moe") or 0) else "no")
            tools = f"{_yn(r.get('fast_tool'))} / {sum(r.get('full_tools') or [])}of{len(r.get('full_tools') or [])}"
            qual = f"{_yn(r.get('fast_quality'))} / {sum(r.get('full_quality') or [])}of{len(r.get('full_quality') or [])}"
            L.append(f"| {r['model']} | {r.get('placement')} | {r.get('fast_tps')} | {r.get('full_tps')} | {r.get('tps_error_pct')}% | "
                     f"{ctxf} | {ctxF} | {cons} | {tools} | {qual} | {r.get('fast_seconds')} | {r.get('full_seconds')} |")
        L += ["", "| Task | Fast pick | Full pick | Same? |", "|---|---|---|---|"]
        for task, p in t["picks"].items():
            L.append(f"| {task} | {p['fast_pick']} | {p['full_pick']} | {'yes' if p['same'] else 'no'} |")
        L.append("")
    if res.get("image"):
        L += ["### Image models: two small samples vs full settings", "",
              "| Model | Target | s/step fast / full | First image s fast / full | Each next image s fast / full | Peak GB fast / full (log) / full (nvidia-smi) | Fast check s |",
              "|---|---|---|---|---|---|---|"]
        for r in res["image"]:
            if r.get("error"):
                L.append(f"| {r['model']} | error: {r['error'][:80]} | | | | | |")
                continue
            L.append(f"| {r['model']} | {r.get('target')} | {r.get('fast_step_s')} / {r.get('full_step_s')} ({r.get('step_error_pct')}%) | "
                     f"{r.get('fast_first_image_s')} / {r.get('full_first_image_s')} ({r.get('first_image_error_pct')}%) | "
                     f"{r.get('fast_next_image_s')} / {r.get('full_next_image_s')} ({r.get('next_image_error_pct')}%) | "
                     f"{r.get('fast_peak_gb')} / {r.get('full_peak_gb_log')} / {r.get('full_peak_gb_nvidia_smi')} | {r.get('fast_seconds')} |")
        L.append("")
    if res.get("stt"):
        L += ["### Speech-to-text: short clip vs long clip", "",
              "| Model | Device | Fast x real time | Full x real time | Error | Fast WER | Full WER |", "|---|---|---|---|---|---|---|"]
        for r in res["stt"]:
            if r.get("pick"):
                L += ["", f"Speech pick, fast: {r['fast_pick']}; full: {r['full_pick']}; same: {'yes' if r['same'] else 'no'}"]
                continue
            if "full_x_realtime" not in r:
                L.append(f"| {r['model']} | {r.get('fast') or 'error'}: {(r.get('reason') or r.get('error') or '')[:80]} | | | | | |")
                continue
            L.append(f"| {r['model']} | {r.get('device_full')} | {r.get('fast_x_realtime')} | {r.get('full_x_realtime')} | "
                     f"{r.get('speed_error_pct')}% | {r.get('fast_wer')} | {r.get('full_wer')} |")
        L.append("")
    return "\n".join(L)


def _yn(v) -> str:
    return "pass" if v is True else "fail" if v is False else "n/a"
