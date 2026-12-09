"""Text runtimes: Ollama, llama.cpp, LM Studio, MLX.

Ollama's store is read directly from disk as well as through its API, so a scan works even when
the Ollama app is stopped or uninstalled, and it catches manifests whose weight blob is missing.
Ollama derives a model's `tools` capability from whether its template references `.Tools`;
we apply the same rule offline.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

from .. import gguf
from ..files import hf_cached_repos, model_dirs, scan_gguf, walk_files
from ..util import config_value, http_json, http_ok, is_mac, is_windows, run, which

# ------------------------------------------------------------------------------------ Ollama


def ollama_base() -> str:
    host = os.environ.get("OLLAMA_HOST", "").strip()
    if not host:
        return "http://127.0.0.1:11434"
    if not host.startswith("http"):
        host = "http://" + host
    host = host.replace("0.0.0.0", "127.0.0.1")
    if not re.search(r":\d+$", host.rstrip("/")):
        host = host.rstrip("/") + ":11434"
    return host.rstrip("/")


def ollama_models_dir() -> Path:
    d = os.environ.get("OLLAMA_MODELS")
    if d:
        return Path(d)
    home = Path.home() / ".ollama" / "models"
    # Ollama's Linux installer runs it as its own "ollama" user, whose store is here.
    service = Path("/usr/share/ollama/.ollama/models")
    if not home.is_dir() and not is_windows() and not is_mac() and (service / "manifests").is_dir():
        return service
    return home


def _summary_from_api(meta: dict, size_bytes: Optional[int]) -> Optional[dict]:
    """GGUF facts from Ollama's /api/show model_info, for models whose files Home Plate cannot read.
    The metadata keys are the GGUF header's own; tensor sizes are not in the answer, so the weight
    size is the model's total size and experts cannot be placed separately."""
    if not meta or not size_bytes or not meta.get("general.architecture"):
        return None
    s = gguf.summarize({"meta": meta, "tensors": [], "file_bytes": size_bytes})
    s.pop("chat_template", None)
    s.update({"params": meta.get("general.parameter_count"), "experts": None, "expert_layer_bytes": None,
              "from_api": True})
    return s


def _ollama_api_item(name: str, info: dict, base: str) -> dict:
    caps = info.get("capabilities") or []
    item = {"id": f"ollama:{name}", "runtime": "ollama", "name": name, "format": "gguf", "problems": [],
            "kind": "embedding" if "embedding" in caps and "completion" not in caps else "text",
            "caps_declared": {"tools": "tools" in caps, "thinking": "thinking" in caps,
                              "vision": "vision" in caps, "embedding": "embedding" in caps},
            "params_override": {}, "size_bytes": info.get("size_bytes"), "api_only": True, "status": "ok",
            "source": {"api": base, "digest": info.get("digest")}}
    s = _summary_from_api(info.get("model_info") or {}, info.get("size_bytes"))
    if s:
        item["gguf"] = s
        if s["kind"] == "embedding":
            item["kind"] = "embedding"
    return item


def _ollama_binary() -> Optional[str]:
    dirs = []
    if is_windows():
        dirs.append(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama"))
    elif is_mac():
        dirs += ["/Applications/Ollama.app/Contents/Resources", "/usr/local/bin", "/opt/homebrew/bin"]
    else:
        dirs += ["/usr/local/bin", "/usr/bin"]
    return which(["ollama"], dirs)


def _read_blob_text(store: Path, digest: str, limit: int = 200_000) -> Optional[str]:
    p = store / "blobs" / digest.replace(":", "-")
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            return f.read(limit)
    except OSError:
        return None


def ollama_store_models(store: Optional[Path] = None) -> list:
    """Models from Ollama's manifests on disk, with blob paths and integrity problems."""
    store = store or ollama_models_dir()
    mroot = store / "manifests"
    out = []
    if not mroot.is_dir():
        return out
    for mf in mroot.rglob("*"):
        if not mf.is_file():
            continue
        rel = mf.relative_to(mroot).parts  # registry/namespace/name/tag
        if len(rel) < 3:
            continue
        registry, *mid, tag = rel
        name = "/".join(mid)
        if registry == "registry.ollama.ai" and name.startswith("library/"):
            name = name[len("library/"):]
        elif registry != "registry.ollama.ai":
            name = f"{registry}/{name}"
        ref = f"{name}:{tag}"
        try:
            manifest = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        item = {"id": f"ollama:{ref}", "runtime": "ollama", "name": ref, "kind": "text", "format": "gguf",
                "problems": [], "caps_declared": {}, "params_override": {}, "source": {"manifest": str(mf)}}
        for layer in manifest.get("layers", []):
            mt = layer.get("mediaType", "")
            digest = layer.get("digest", "")
            blob = store / "blobs" / digest.replace(":", "-")
            if mt.endswith(".model"):
                item["path"] = str(blob)
                item["size_bytes"] = layer.get("size")
                item["source"]["digest"] = digest
                item["source"]["from"] = layer.get("from")
                if not blob.exists():
                    item["problems"].append(f"weight blob {digest[:19]}... is missing from the store; this model cannot load")
            elif mt.endswith(".projector"):
                item["projector"] = str(blob)
                item["caps_declared"]["vision"] = True
                if not blob.exists():
                    item["problems"].append("vision projector blob is missing")
            elif mt.endswith(".template"):
                t = _read_blob_text(store, digest) or ""
                item["caps_declared"]["tools"] = ".Tools" in t
                item["caps_declared"]["thinking"] = (".Thinking" in t) or (".IsThinkSet" in t)
            elif mt.endswith(".params"):
                try:
                    item["params_override"] = json.loads(_read_blob_text(store, digest) or "{}")
                except ValueError:
                    pass
        if item.get("path") and not item["problems"]:
            s = gguf.inspect(item["path"])
            if s:
                s.pop("chat_template", None)
                item["gguf"] = s
                item["kind"] = "embedding" if s["kind"] == "embedding" else "text"
        item["status"] = "broken" if item["problems"] else "ok"
        out.append(item)
    return out


def detect_ollama() -> dict:
    base = ollama_base()
    binary = _ollama_binary()
    running = http_ok(base + "/api/version")
    version = None
    api_models: dict = {}
    loaded = []
    if running:
        try:
            version = http_json(base + "/api/version").get("version")
            for m in http_json(base + "/api/tags").get("models", []):
                info = {"size_bytes": m.get("size"), "digest": m.get("digest")}
                try:
                    show = http_json(base + "/api/show", {"model": m["name"]}, timeout=15)
                    info["capabilities"] = show.get("capabilities")
                    info["details"] = show.get("details")
                    info["model_info"] = show.get("model_info")
                except Exception:
                    pass
                api_models[m["name"]] = info
            loaded = http_json(base + "/api/ps").get("models", [])
        except Exception:
            pass
    elif binary:
        code, out, _ = run([binary, "--version"], timeout=10)
        mv = re.search(r"(\d+\.\d+\.\d+)", out)
        version = mv.group(1) if mv else None
    store = ollama_models_dir()
    models = ollama_store_models(store)
    matched = set()
    for m in models:
        key = m["name"] if m["name"] in api_models else m["name"].replace(":latest", "")
        api = api_models.get(key)
        if api:
            matched.add(key)
        if api and api.get("capabilities"):
            caps = api["capabilities"]
            m["caps_declared"].update({"tools": "tools" in caps, "thinking": "thinking" in caps,
                                       "vision": "vision" in caps, "embedding": "embedding" in caps})
    notes = []
    api_only = [_ollama_api_item(n, info, base) for n, info in api_models.items() if n not in matched]
    if api_only:
        models += api_only
        notes.append(f"{len(api_only)} model(s) are listed by Ollama but their files are not readable here "
                     f"({store}); their memory needs come from Ollama's model details instead of the file. "
                     "Set OLLAMA_MODELS to Ollama's model folder for exact figures.")
    if models and not binary and not running:
        notes.append("Ollama's model store is present but the Ollama app is not installed or not running. "
                     "Its GGUF weights can still be run with llama.cpp, read-only.")
    return {"id": "ollama", "name": "Ollama", "kinds": ["text", "embedding", "vision"],
            "installed": bool(binary) or running, "running": running, "version": version,
            "binary": binary, "endpoint": base if running else None, "store": str(store) if store.is_dir() else None,
            "loaded": [{"name": x.get("name"), "size_vram": x.get("size_vram"), "size": x.get("size")} for x in loaded],
            "models": models, "notes": notes}


# ---------------------------------------------------------------------------------- llama.cpp

LLAMA_DIRS = ["~/llama.cpp/build/bin", "~/llama.cpp/build/bin/Release", "~/llama.cpp", "/opt/homebrew/bin",
              "/usr/local/bin", "/usr/bin"]


def llama_server_binary() -> Optional[str]:
    explicit = config_value("llama_server", "HOMEPLATE_LLAMA_SERVER") or os.environ.get("LLAMA_SERVER")
    if explicit and os.path.isfile(os.path.expanduser(explicit)):
        return os.path.expanduser(explicit)
    return which(["llama-server"], LLAMA_DIRS)


def detect_llamacpp(gguf_items: list, ollama_models: list) -> dict:
    binary = llama_server_binary()
    version = None
    if binary:
        code, out, err = run([binary, "--version"], timeout=20)
        mv = re.search(r"build (\d+)", out + err)
        version = f"b{mv.group(1)}" if mv else None
    models = []
    projectors = [g for g in gguf_items if g["kind"] == "projector"]
    for g in gguf_items:
        if g["kind"] not in ("text", "embedding"):
            continue
        name = Path(g["path"]).name
        item = {"id": f"llamacpp:{name}", "runtime": "llamacpp", "name": name, "kind": g["kind"], "format": "gguf",
                "path": g["path"], "size_bytes": g["file_bytes"], "gguf": g, "problems": [], "status": "ok",
                "caps_declared": {"tools": g["caps_template"]["tools"], "thinking": g["caps_template"]["thinking"]}}
        same_dir = [p for p in projectors if os.path.dirname(p["path"]) == os.path.dirname(g["path"])]
        if same_dir:
            item["projector"] = same_dir[0]["path"]
            item["caps_declared"]["vision"] = True
        models.append(item)
    # Ollama's GGUF blobs are runnable by llama.cpp directly; offer them without copying.
    for om in ollama_models:
        if om["status"] == "ok" and om.get("path") and om.get("gguf") and om["kind"] in ("text", "embedding"):
            item = dict(om)
            item = {**om, "id": f"llamacpp:ollama-store/{om['name']}", "runtime": "llamacpp",
                    "via": "ollama-store", "caps_declared": dict(om["caps_declared"])}
            models.append(item)
    notes = []
    if not binary:
        notes.append("llama-server not found. Set HOMEPLATE_LLAMA_SERVER or add its folder to PATH.")
    return {"id": "llamacpp", "name": "llama.cpp", "kinds": ["text", "embedding", "vision"],
            "installed": bool(binary), "running": False, "version": version, "binary": binary,
            "models": models, "notes": notes}


# ---------------------------------------------------------------------------------- LM Studio

def lmstudio_dirs() -> list:
    dirs = []
    settings = Path.home() / ".lmstudio" / "settings.json"
    try:
        s = json.loads(settings.read_text(encoding="utf-8"))
        if s.get("downloadsFolder"):
            dirs.append(s["downloadsFolder"])
    except (OSError, ValueError):
        pass
    dirs += [str(Path.home() / ".lmstudio" / "models"), str(Path.home() / ".cache" / "lm-studio" / "models")]
    return [d for d in dirs if os.path.isdir(d)]


def detect_lmstudio() -> dict:
    cli = which(["lms"], [str(Path.home() / ".lmstudio" / "bin")])
    app = None
    for cand in (r"C:\Program Files\LM Studio\LM Studio.exe", "/Applications/LM Studio.app",
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "LM Studio", "LM Studio.exe")):
        if cand and os.path.exists(cand):
            app = cand
    base = "http://127.0.0.1:1234"
    running = http_ok(base + "/v1/models")
    models = []
    if running:
        try:
            for m in http_json(base + "/api/v0/models").get("data", []):
                models.append({"id": f"lmstudio:{m.get('id')}", "runtime": "lmstudio", "name": m.get("id"),
                               "kind": {"embeddings": "embedding"}.get(m.get("type"), "text"), "format": m.get("compatibility_type"),
                               "caps_declared": {"tools": "tool_use" in (m.get("capabilities") or []), "vision": m.get("type") == "vlm"},
                               "context_length": m.get("max_context_length"), "state": m.get("state"),
                               "problems": [], "status": "ok"})
        except Exception:
            pass
    dirs = lmstudio_dirs()
    if not models and dirs:
        for g in scan_gguf(walk_files(dirs, (".gguf",))):
            if g["kind"] in ("text", "embedding"):
                models.append({"id": f"lmstudio:{Path(g['path']).name}", "runtime": "lmstudio", "name": Path(g["path"]).name,
                               "kind": g["kind"], "format": "gguf", "path": g["path"], "size_bytes": g["file_bytes"], "gguf": g,
                               "caps_declared": {"tools": g["caps_template"]["tools"]}, "problems": [], "status": "ok"})
    return {"id": "lmstudio", "name": "LM Studio", "kinds": ["text", "embedding", "vision"],
            "installed": bool(cli or app), "running": running, "binary": cli, "app": app,
            "endpoint": base + "/v1" if running else None, "models_dirs": dirs, "models": models,
            "notes": [] if running or not (cli or app) else ["LM Studio is installed but its local server is off (lms server start)."]}


# ---------------------------------------------------------------------------------------- MLX

def detect_mlx(envs: list) -> dict:
    py = next((e["python"] for e in envs if "mlx_lm" in e["packages"]), None)
    models = []
    if is_mac():
        for r in hf_cached_repos():
            if "mlx" in r["repo"].lower():
                models.append({"id": f"mlx:{r['repo']}", "runtime": "mlx", "name": r["repo"], "kind": "text",
                               "format": "mlx", "path": r["snapshot"], "size_bytes": r["size_bytes"],
                               "caps_declared": {}, "problems": [], "status": "ok"})
    return {"id": "mlx", "name": "MLX (mlx-lm)", "kinds": ["text"], "installed": bool(py), "running": False,
            "python": py, "models": models,
            "notes": [] if is_mac() else ["MLX runs on Apple silicon Macs only."]}
