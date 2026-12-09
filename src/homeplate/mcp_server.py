"""A local MCP server on stdio, so coding agents can ask Home Plate which model to use.

Newline-delimited JSON-RPC 2.0 on stdin/stdout. Logs go to stderr. No network listener.
"""
from __future__ import annotations

import json
import sys
import traceback

from . import __version__

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

TASK_PROP = {"type": "string", "description": "chat, code, agent, embeddings, vision, text-to-image, image-edit, upscale, "
                                             "text-to-video, image-to-video, speech-to-text, text-to-speech, music, 3d"}

TOOLS = [
    {"name": "detect", "description": "Scan this machine: OS, CPU, RAM, GPU and free GPU memory, installed runtimes and models. Loads no model. Takes seconds.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "pick", "description": "Pick the best installed model for a task. mode 'logic' estimates only (seconds); mode 'check' also loads the top candidates for a quick real test (about a minute each). Returns the winner with an OpenAI-compatible endpoint or launch command, and why.",
     "inputSchema": {"type": "object", "properties": {"task": TASK_PROP, "mode": {"type": "string", "enum": ["logic", "check"], "default": "check"},
                                                       "top": {"type": "integer", "default": 2}, "budget_s": {"type": "number", "default": 45}},
                     "required": ["task"]}},
    {"name": "best_for_task", "description": "From the catalog only (no local scan): the best open-weight models for a task on a given hardware tier, with sizes, licenses and sources. Use it to plan before installing.",
     "inputSchema": {"type": "object", "properties": {"task": TASK_PROP, "vram_gb": {"type": "number", "description": "GPU memory, or unified memory on Apple"},
                                                       "ram_gb": {"type": "number"}, "apple": {"type": "boolean", "default": False}, "limit": {"type": "integer", "default": 5}},
                     "required": ["task"]}},
    {"name": "measure", "description": "Quick real check of one installed model: actual GPU memory at a context, largest safe context, warm tokens/s, tool-call and quality probes.",
     "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}, "task": TASK_PROP}, "required": ["model"]}},
    {"name": "install", "description": "Install the best open model for a task through a runtime that is present (Ollama or llama.cpp), verified against the source's published sha256, then check it. Without confirm=true it only lists what it would install (size, license, source).",
     "inputSchema": {"type": "object", "properties": {"task": TASK_PROP, "confirm": {"type": "boolean", "default": False}}, "required": ["task"]}},
    {"name": "catalog_search", "description": "Search the model catalog by name, task, license or creator.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 10}}, "required": ["query"]}},
    {"name": "validate", "description": "Slow (many minutes): compare the quick check with a full measurement on this machine and report the error. kinds: text, image, stt.",
     "inputSchema": {"type": "object", "properties": {"kinds": {"type": "array", "items": {"type": "string"}, "default": ["text"]},
                                                       "only": {"type": "array", "items": {"type": "string"}}}}},
]


def _slim_plan(p: dict) -> dict:
    keep = ("model", "name", "runtime", "task", "verdict", "score", "reasons", "probes", "launch", "placement", "stage", "target_ctx")
    out = {k: p.get(k) for k in keep if p.get(k) is not None}
    est = p.get("estimated") or {}
    out["estimated"] = {k: est.get(k) for k in ("gpu_bytes", "max_ctx", "tps", "budget_bytes") if est.get(k) is not None}
    m = dict(p.get("measured") or {})
    m.pop("runtime_facts", None)
    m.pop("runs", None)
    out["measured"] = m
    return out


def _slim_pick(r: dict) -> dict:
    return {"task": r.get("task"), "hardware": r.get("hardware"), "stages_run": r.get("stages_run"),
            "winner": _slim_plan(r["winner"]) if r.get("winner") else None,
            "ranked": [_slim_plan(p) for p in r.get("ranked", [])[:6]],
            "ruled_out": [{"name": p.get("name"), "reason": (p.get("reasons") or [""])[0]} for p in r.get("ruled_out", [])[:8]],
            "downloads": r.get("downloads"), "seconds": r.get("seconds")}


def tier_hardware(vram_gb: float = 0, ram_gb: float = 16, apple: bool = False) -> dict:
    """A synthetic machine for catalog-only planning. On Apple, vram_gb is the unified memory size and
    the GPU may use about two thirds of it (three quarters above 36 GB), as macOS allows by default."""
    gpus = []
    if vram_gb:
        usable = vram_gb * (0.67 if vram_gb <= 36 else 0.75) if apple else vram_gb
        gpus.append({"name": f"Apple GPU ({vram_gb:g} GB unified)" if apple else f"{vram_gb:g} GB GPU",
                     "vendor": "apple" if apple else "nvidia", "backend": "metal" if apple else "cuda",
                     "vram_total_bytes": int(usable * 1024 ** 3), "memory_source": "tier", "usable": True, "unified": apple})
        if apple:
            ram_gb = vram_gb
    return {"os": {"system": "tier", "release": "", "machine": ""}, "cpu": {"name": "tier", "logical_cores": 8},
            "ram": {"total_bytes": int(ram_gb * 1024 ** 3), "available_bytes": int(ram_gb * 0.6 * 1024 ** 3)}, "gpus": gpus, "notes": []}


def _num(a: dict, key: str, default: float, lo: float, hi: float, integer: bool = False) -> float:
    """A tool argument as a finite number inside [lo, hi]; anything else is a clear error."""
    v = a.get(key, default)
    if v is None:
        v = default
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"{key} must be a number from {lo:g} to {hi:g}")
    try:
        n = float(v)
    except ValueError:
        raise ValueError(f"{key} must be a number from {lo:g} to {hi:g}") from None
    if not (lo <= n <= hi) or (integer and not n.is_integer()):
        raise ValueError(f"{key} must be {'a whole number' if integer else 'a number'} from {lo:g} to {hi:g}")
    return int(n) if integer else n


def _text(a: dict, key: str, required: bool = True, limit: int = 200) -> str:
    v = a.get(key)
    if v is None and not required:
        return None
    if not isinstance(v, str) or not v.strip() or len(v) > limit:
        raise ValueError(f"{key} must be a non-empty string of at most {limit} characters")
    return v


def call_tool(name: str, a: dict) -> object:
    if not isinstance(a, dict):
        raise ValueError("arguments must be an object")
    for key in ("task", "model", "mode"):
        if key in a:
            _text(a, key, required=False)
    if name == "detect":
        from .pick import scan
        s = scan()
        for rt in s.get("runtimes", []):
            for m in rt.get("models", []):
                m.pop("gguf", None)
        s.pop("python_envs", None)
        return s
    if name == "pick":
        from .pick import pick
        r = pick(_text(a, "task"), stop_after=2 if a.get("mode") == "logic" else 3, top_n=_num(a, "top", 2, 1, 10, integer=True),
                 budget_s=_num(a, "budget_s", 45, 5, 3600))
        return _slim_pick(r)
    if name == "best_for_task":
        from . import catalog
        from .logic import suggest_downloads
        from .tasks import resolve
        hw = tier_hardware(_num(a, "vram_gb", 0, 0, 1024), _num(a, "ram_gb", 16, 1, 4096), a.get("apple") is True)
        return {"task": resolve(a["task"]), "tier": {k: a.get(k) for k in ("vram_gb", "ram_gb", "apple")},
                "estimates_only": True,
                "models": suggest_downloads(resolve(a["task"]), hw, catalog.load(), set(), limit=_num(a, "limit", 5, 1, 50, integer=True))}
    if name == "measure":
        from .pick import check
        return _slim_plan(check(a["model"], a.get("task")))
    if name == "install":
        from .install import get
        r = get(_text(a, "task"), yes=True, dry_run=a.get("confirm") is not True)
        if r.get("winner"):
            r["winner"] = _slim_plan(r["winner"])
        for att in r.get("attempts", []):
            if isinstance(att.get("check"), dict):
                att["check"] = _slim_plan(att["check"])
        return r
    if name == "catalog_search":
        from . import catalog
        return catalog.search(a["query"], limit=int(a.get("limit", 10)))
    if name == "validate":
        from .validate import run_validation, table
        r = run_validation(kinds=tuple(a.get("kinds") or ["text"]), only=a.get("only"), log=lambda m: print(m, file=sys.stderr))
        return {"markdown": table(r), "saved_to": r.get("saved_to")}
    raise KeyError(name)


def handle(msg: dict):
    method = msg.get("method")
    mid = msg.get("id")
    if mid is None:
        return None  # notification
    if method == "initialize":
        want = (msg.get("params") or {}).get("protocolVersion")
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[1],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "homeplate", "version": __version__},
            "instructions": "Ask Home Plate which local model to use for a task before hard-coding one. "
                            "pick with mode=logic is instant; mode=check loads models for a real test. "
                            "Nothing leaves this machine."}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        p = msg.get("params") or {}
        try:
            res = call_tool(p.get("name"), p.get("arguments") or {})
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": json.dumps(res, default=str)}], "isError": False}}
        except KeyError as e:
            return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"unknown tool or argument: {e}"}], "isError": True}}
        except ValueError as e:  # bad input from the caller: say what was wrong, no stack trace
            return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"invalid argument: {e}"}], "isError": True}}
        except Exception as e:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}}
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}


def serve(stdin=None, stdout=None) -> None:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            out = handle(msg) if isinstance(msg, dict) else {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "batch not supported"}}
        if out is not None:
            stdout.write(json.dumps(out) + "\n")
            stdout.flush()
