"""Find model files on disk: GGUF files, the Hugging Face cache, Python environments with ML packages."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Iterable, Optional

from . import gguf
from .util import config_list, home_dir, is_windows, run, which

SKIP_DIRS = {"node_modules", ".git", "__pycache__", "site-packages", ".venv", "venv", "$RECYCLE.BIN",
             "System Volume Information", "blobs", "manifests"}
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


def model_dirs() -> list:
    """Directories to search for loose model files (GGUF, safetensors, ONNX, whisper.cpp bins)."""
    dirs = config_list("model_dirs", "HOMEPLATE_MODEL_DIRS")
    dirs.append(str(install_dir()))
    llama_cache = os.environ.get("LLAMA_CACHE")
    if llama_cache:
        dirs.append(llama_cache)
    elif is_windows():
        dirs.append(os.path.join(os.environ.get("LOCALAPPDATA", ""), "llama.cpp"))
    else:
        dirs.append(os.path.expanduser("~/.cache/llama.cpp"))
    return [d for d in dirs if d and os.path.isdir(d)]


def install_dir() -> Path:
    """Where Home Plate puts GGUF files it installs for llama.cpp."""
    from .util import config_value
    d = config_value("install_dir", "HOMEPLATE_MODELS")
    return Path(os.path.expanduser(d)) if d else home_dir() / "models"


def walk_files(roots: Iterable[str], exts: tuple, max_depth: int = 5) -> list:
    out, seen = [], set()
    for root in roots:
        root = os.path.abspath(os.path.expanduser(root))
        base_depth = root.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, filenames in os.walk(root):
            depth = dirpath.count(os.sep) - base_depth
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")] if depth < max_depth else []
            for fn in filenames:
                if fn.lower().endswith(exts):
                    p = os.path.join(dirpath, fn)
                    key = os.path.normcase(os.path.realpath(p))
                    if key not in seen:
                        seen.add(key)
                        out.append(p)
    return out


def scan_gguf(paths: Iterable[str]) -> list:
    """Summaries for GGUF files. Split files are grouped under their first part."""
    out = []
    for p in sorted(paths):
        m = SPLIT_RE.search(p)
        if m and m.group(1) != "00001":
            continue
        s = gguf.inspect(p)
        if not s:
            continue
        if m:
            total = int(m.group(2))
            parts = [SPLIT_RE.sub(f"-{i:05d}-of-{total:05d}.gguf", p) for i in range(1, total + 1)]
            s["file_bytes"] = sum(os.path.getsize(x) for x in parts if os.path.exists(x))
            s["split_parts"] = total
        s.pop("chat_template", None)
        s["path"] = p
        out.append(s)
    return out


# ---------------------------------------------------------------- Hugging Face cache

def hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def hf_cached_repos() -> list:
    """Model repos in the Hugging Face cache: repo id, newest snapshot path, size on disk, file names."""
    root = hf_cache_dir()
    out = []
    if not root.is_dir():
        return out
    for d in root.iterdir():
        if not d.name.startswith("models--"):
            continue
        repo = d.name[len("models--"):].replace("--", "/")
        snaps = d / "snapshots"
        if not snaps.is_dir():
            continue
        snap_list = sorted((s for s in snaps.iterdir() if s.is_dir()), key=lambda s: s.stat().st_mtime, reverse=True)
        if not snap_list:
            continue
        snap = snap_list[0]
        files, size = [], 0
        for dirpath, _, filenames in os.walk(snap):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    size += os.path.getsize(fp)  # follows the symlink/copy to the blob
                except OSError:
                    continue
                files.append(os.path.relpath(fp, snap).replace("\\", "/"))
        out.append({"repo": repo, "snapshot": str(snap), "revision": snap.name, "size_bytes": size, "files": files})
    return out


# ---------------------------------------------------------------- Python environments

ML_PACKAGES = ["faster_whisper", "ctranslate2", "onnx_asr", "onnxruntime", "torch", "diffusers", "transformers",
               "kokoro", "kokoro_onnx", "piper", "mlx_lm", "mlx", "llama_cpp", "whisper"]

_PROBE = (
    "import importlib.util as u, json, sys\n"
    "pk = %r\n"
    "print(json.dumps({'python': sys.executable, 'version': sys.version.split()[0],"
    " 'packages': [p for p in pk if u.find_spec(p)]}))\n"
)

_env_cache: Optional[list] = None


def python_envs() -> list:
    """Python interpreters that can run speech/image packages. Home Plate itself may live in an
    isolated environment, so we also ask the interpreters on PATH (and a configured one)."""
    global _env_cache
    if _env_cache is not None:
        return _env_cache
    cands = []
    cfg = config_list("python", "HOMEPLATE_PYTHON")
    cands += cfg
    cands.append(sys.executable)
    for name in (["python", "py"] if is_windows() else ["python3", "python"]):
        w = which([name])
        if w:
            cands.append(w)
    seen, envs = set(), []
    for c in cands:
        code, out, _ = run([c, "-c", _PROBE % ML_PACKAGES], timeout=20)
        if code != 0:
            continue
        try:
            info = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            continue
        key = os.path.normcase(info["python"])
        if key in seen:
            continue
        seen.add(key)
        envs.append(info)
    _env_cache = envs
    return envs


def python_with(*packages: str) -> Optional[str]:
    for env in python_envs():
        if all(p in env["packages"] for p in packages):
            return env["python"]
    return None
