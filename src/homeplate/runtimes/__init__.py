"""Stage 1 (scan), software half: which runtimes exist and which models they can run."""
from __future__ import annotations

from ..files import model_dirs, python_envs, scan_gguf, walk_files
from .media import detect_comfyui, detect_diffusers, detect_sdcpp
from .speech import detect_speech
from .text import detect_llamacpp, detect_lmstudio, detect_mlx, detect_ollama, lmstudio_dirs


def scan_runtimes() -> dict:
    roots = model_dirs()
    gguf_items = scan_gguf(walk_files(roots, (".gguf",)))
    envs = python_envs()
    ollama = detect_ollama()
    runtimes = [
        ollama,
        detect_llamacpp(gguf_items, ollama["models"]),
        detect_lmstudio(),
        detect_mlx(envs),
        detect_sdcpp(gguf_items, roots),
        detect_comfyui(),
        detect_diffusers(envs),
        *detect_speech(envs),
    ]
    return {"runtimes": runtimes, "model_dirs": roots + lmstudio_dirs(),
            "python_envs": [{"python": e["python"], "version": e["version"], "packages": e["packages"]} for e in envs]}


def all_models(scan: dict) -> list:
    out = []
    for rt in scan.get("runtimes", []):
        for m in rt.get("models", []):
            out.append(m)
    return out
