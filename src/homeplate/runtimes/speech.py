"""Speech runtimes: faster-whisper, whisper.cpp, Parakeet (onnx-asr), Kokoro and Piper.

Lessons carried over from shipping on-device dictation:
- CTranslate2 can report a CUDA device and load a model on a machine without cuBLAS, then fail at
  the first transcription. So the device is only trusted after a real inference.
- ONNX Runtime may be CPU-only; Parakeet on CPU is still fast, Whisper on CPU is not.
"""
from __future__ import annotations

import os
import re

from ..files import hf_cached_repos, model_dirs, walk_files
from ..util import config_value, which

WHISPER_SIZES = {"tiny": 0.075, "base": 0.14, "small": 0.48, "medium": 1.5, "large": 3.1, "turbo": 1.6,
                 "distil": 1.5}


def _whisper_size_label(repo: str) -> str:
    low = repo.lower()
    for k in ("large-v3-turbo", "turbo", "large", "medium", "small", "base", "tiny", "distil"):
        if k in low:
            return k
    return "unknown"


def detect_speech(envs: list) -> list:
    repos = hf_cached_repos()
    out = []

    fw_py = next((e["python"] for e in envs if "faster_whisper" in e["packages"]), None)
    fw_models = []
    for r in repos:
        low = r["repo"].lower()
        if "faster-whisper" in low or (low.endswith("-ct2") and "whisper" in low):
            if "model.bin" not in r["files"]:
                continue
            fw_models.append({"id": f"faster-whisper:{r['repo']}", "runtime": "faster-whisper", "name": r["repo"],
                              "kind": "stt", "format": "ctranslate2", "path": r["snapshot"], "size_bytes": r["size_bytes"],
                              "size_label": _whisper_size_label(r["repo"]),
                              "english_only": low.endswith(".en") or ".en-" in low,
                              "problems": [], "status": "ok", "caps_declared": {}})
    out.append({"id": "faster-whisper", "name": "faster-whisper (CTranslate2)", "kinds": ["speech-to-text"],
                "installed": bool(fw_py), "running": False, "python": fw_py, "models": fw_models,
                "notes": [] if fw_py else (["Whisper models are cached but no Python here has faster-whisper."] if fw_models else [])})

    pk_py = next((e["python"] for e in envs if "onnx_asr" in e["packages"]), None)
    pk_models = []
    for r in repos:
        low = r["repo"].lower()
        if ("parakeet" in low or "canary" in low or "gigaam" in low) and any(f.endswith(".onnx") for f in r["files"]):
            prob = []
            if "canary" in low:
                prob.append("Canary has crashed on DirectML and CPU in earlier testing; treat as experimental")
            pk_models.append({"id": f"onnx-asr:{r['repo']}", "runtime": "onnx-asr", "name": r["repo"], "kind": "stt",
                              "format": "onnx", "path": r["snapshot"], "size_bytes": r["size_bytes"],
                              "problems": prob, "status": "ok" if not prob else "experimental", "caps_declared": {}})
    out.append({"id": "onnx-asr", "name": "onnx-asr (Parakeet, Canary)", "kinds": ["speech-to-text"],
                "installed": bool(pk_py), "running": False, "python": pk_py, "models": pk_models, "notes": []})

    wc = config_value("whisper_cpp", "HOMEPLATE_WHISPER_CPP") or which(["whisper-cli", "whisper-cpp"], ["/opt/homebrew/bin"])
    wc_models = []
    for p in walk_files(model_dirs(), (".bin",)):
        if re.match(r"ggml-.*\.bin$", os.path.basename(p)):
            wc_models.append({"id": f"whisper.cpp:{os.path.basename(p)}", "runtime": "whisper.cpp", "name": os.path.basename(p),
                              "kind": "stt", "format": "ggml", "path": p, "size_bytes": os.path.getsize(p),
                              "problems": [], "status": "ok", "caps_declared": {}})
    out.append({"id": "whisper.cpp", "name": "whisper.cpp", "kinds": ["speech-to-text"], "installed": bool(wc),
                "running": False, "binary": wc, "models": wc_models, "notes": []})

    kk_py = next((e["python"] for e in envs if "kokoro" in e["packages"] or "kokoro_onnx" in e["packages"]), None)
    kk_models = [{"id": f"kokoro:{r['repo']}", "runtime": "kokoro", "name": r["repo"], "kind": "tts", "path": r["snapshot"],
                  "size_bytes": r["size_bytes"], "problems": [], "status": "ok", "caps_declared": {}}
                 for r in repos if "kokoro" in r["repo"].lower()]
    out.append({"id": "kokoro", "name": "Kokoro TTS", "kinds": ["text-to-speech"], "installed": bool(kk_py),
                "running": False, "python": kk_py, "models": kk_models, "notes": []})

    piper = which(["piper"]) or next((e["python"] for e in envs if "piper" in e["packages"]), None)
    pv = [p for p in walk_files(model_dirs(), (".onnx",)) if os.path.exists(p + ".json")]
    out.append({"id": "piper", "name": "Piper TTS", "kinds": ["text-to-speech"], "installed": bool(piper), "running": False,
                "binary": piper, "models": [{"id": f"piper:{os.path.basename(p)}", "runtime": "piper", "name": os.path.basename(p),
                                             "kind": "tts", "path": p, "size_bytes": os.path.getsize(p), "problems": [],
                                             "status": "ok", "caps_declared": {}} for p in pv], "notes": []})
    return out
