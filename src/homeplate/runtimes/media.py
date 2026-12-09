"""Image and video runtimes: stable-diffusion.cpp, ComfyUI, diffusers.

Image and video models are pipelines (a diffusion model plus a text encoder plus a VAE), so a
bare diffusion file is not runnable on its own. Recipes say which companions each family needs
and the default settings its makers recommend; stage 3 times a tiny sample and extrapolates to them.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

from ..files import hf_cached_repos, walk_files
from ..util import config_value, http_json, http_ok, is_windows, which

# Each recipe: how to recognise the diffusion file, which companion files it needs (regexes on
# file names in the same folder or any model folder), and the default generation settings.
RECIPES = [
    {"id": "z-image-turbo", "task": "text-to-image", "family": "Z-Image Turbo", "license": "apache-2.0",
     "match": r"z[_-]?image[_-]?turbo", "companions": {"vae": r"^(ae|flux.*ae|z.?image.*vae).*\.safetensors$",
                                                        "llm": r"^qwen3-4b.*\.gguf$"},
     "defaults": {"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
     "extra_args": ["--flash-attn", "off,diffusion=on"], "latent_down": 16},
    {"id": "flux1-schnell", "task": "text-to-image", "family": "FLUX.1 schnell", "license": "apache-2.0",
     "match": r"flux.?1?.?schnell", "companions": {"vae": r"^(ae|flux.*vae).*\.safetensors$", "clip_l": r"clip_l",
                                                     "t5xxl": r"t5.*xxl"},
     "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg": 1.0}, "extra_args": ["--flash-attn", "on"],
     "latent_down": 16},
    {"id": "flux1-dev", "task": "text-to-image", "family": "FLUX.1 dev", "license": "flux-1-dev-non-commercial",
     "match": r"flux.?1?.?dev", "companions": {"vae": r"^(ae|flux.*vae).*\.safetensors$", "clip_l": r"clip_l",
                                                 "t5xxl": r"t5.*xxl"},
     "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg": 1.0}, "extra_args": ["--flash-attn", "on"],
     "latent_down": 16},
    {"id": "sdxl", "task": "text-to-image", "family": "Stable Diffusion XL", "license": "openrail++",
     "match": r"sd_?xl|stable.?diffusion.?xl", "companions": {},
     "defaults": {"width": 1024, "height": 1024, "steps": 30, "cfg": 7.0}, "extra_args": [], "latent_down": 8},
    {"id": "sd15", "task": "text-to-image", "family": "Stable Diffusion 1.5", "license": "creativeml-openrail-m",
     "match": r"v1-5|sd.?1\.5|stable.?diffusion.?v?1.?5", "companions": {},
     "defaults": {"width": 512, "height": 512, "steps": 25, "cfg": 7.0}, "extra_args": [], "latent_down": 8},
    {"id": "wan2.1-t2v-1.3b", "task": "text-to-video", "family": "Wan 2.1 T2V 1.3B", "license": "apache-2.0",
     "match": r"wan2\.?1.*t2v.*1\.3b", "companions": {"t5xxl": r"umt5.*xxl", "vae": r"wan.*vae"},
     "defaults": {"width": 832, "height": 480, "steps": 20, "cfg": 6.0, "frames": 33}, "extra_args": [],
     "latent_down": 16},
    {"id": "wan2.2-ti2v-5b", "task": "image-to-video", "family": "Wan 2.2 TI2V 5B", "license": "apache-2.0",
     "match": r"wan2\.?2.*ti2v.*5b", "companions": {"t5xxl": r"umt5.*xxl", "vae": r"wan2\.?2.*vae"},
     "defaults": {"width": 1280, "height": 704, "steps": 30, "cfg": 5.0, "frames": 49}, "extra_args": [],
     "latent_down": 32},
]


def recipe_for(filename: str) -> Optional[dict]:
    low = filename.lower()
    for r in RECIPES:
        if re.search(r["match"], low):
            return r
    return None


def sd_cli_binary() -> Optional[str]:
    explicit = config_value("sd_cli", "HOMEPLATE_SD_CLI")
    if explicit and os.path.isfile(os.path.expanduser(explicit)):
        return os.path.expanduser(explicit)
    return which(["sd-cli", "sd"], ["~/stable-diffusion.cpp/build/bin", "/opt/homebrew/bin", "/usr/local/bin"])


def _find_companion(pattern: str, near: str, pool: list) -> Optional[str]:
    rx = re.compile(pattern, re.I)
    same = [p for p in pool if os.path.dirname(p) == os.path.dirname(near) and rx.search(os.path.basename(p))]
    if same:
        return same[0]
    anywhere = [p for p in pool if rx.search(os.path.basename(p))]
    return anywhere[0] if anywhere else None


def detect_sdcpp(gguf_items: list, roots: list) -> dict:
    cli = sd_cli_binary()
    pool = walk_files(roots, (".gguf", ".safetensors", ".ckpt"))
    diff_files = [g["path"] for g in gguf_items if g["kind"] == "diffusion"]
    diff_files += [p for p in pool if p.lower().endswith((".safetensors", ".ckpt")) and recipe_for(os.path.basename(p))
                   and os.path.getsize(p) > 500 * 1024 * 1024]
    models = []
    for path in diff_files:
        recipe = recipe_for(os.path.basename(path))
        item = {"id": f"sdcpp:{os.path.basename(path)}", "runtime": "sdcpp", "name": os.path.basename(path),
                "kind": "diffusion", "format": Path(path).suffix.lstrip("."), "path": path,
                "size_bytes": os.path.getsize(path), "problems": [], "status": "ok", "caps_declared": {}}
        if not recipe:
            item["problems"].append("unknown diffusion family: Home Plate has no recipe for it yet")
            item["status"] = "unknown"
        else:
            item["recipe"] = recipe["id"]
            item["task"] = recipe["task"]
            comps = {}
            for role, pat in recipe["companions"].items():
                hit = _find_companion(pat, path, pool)
                if hit:
                    comps[role] = hit
                else:
                    item["problems"].append(f"missing companion file for '{role}' (pattern {pat})")
            item["companions"] = comps
            item["companion_bytes"] = sum(os.path.getsize(p) for p in comps.values())
            item["status"] = "ok" if not item["problems"] else "incomplete"
        models.append(item)
    notes = [] if cli else ["stable-diffusion.cpp (sd-cli) not found. Set HOMEPLATE_SD_CLI to use local image models."]
    return {"id": "sdcpp", "name": "stable-diffusion.cpp", "kinds": ["text-to-image", "image-edit", "upscale", "text-to-video"],
            "installed": bool(cli), "running": False, "binary": cli, "models": models, "notes": notes}


def comfyui_dirs() -> list:
    cands = [config_value("comfyui_path", "COMFYUI_PATH"), "~/ComfyUI", "~/Documents/ComfyUI", "~/comfy/ComfyUI"]
    if is_windows():
        cands.append(os.path.join(os.environ.get("USERPROFILE", ""), "Documents", "ComfyUI"))
    out = []
    for c in cands:
        if c and os.path.isdir(os.path.join(os.path.expanduser(c), "models")):
            out.append(os.path.expanduser(c))
    return out


def detect_comfyui() -> dict:
    dirs = comfyui_dirs()
    base = "http://127.0.0.1:8188"
    running = http_ok(base + "/system_stats")
    models = []
    for d in dirs:
        for sub in ("checkpoints", "diffusion_models", "unet"):
            for p in walk_files([os.path.join(d, "models", sub)], (".safetensors", ".gguf", ".ckpt"), max_depth=2):
                r = recipe_for(os.path.basename(p))
                models.append({"id": f"comfyui:{os.path.basename(p)}", "runtime": "comfyui", "name": os.path.basename(p),
                               "kind": "diffusion", "path": p, "size_bytes": os.path.getsize(p),
                               "recipe": r["id"] if r else None, "task": r["task"] if r else None,
                               "problems": [], "status": "ok", "caps_declared": {}})
    stats = None
    if running:
        try:
            stats = http_json(base + "/system_stats")
        except Exception:
            stats = None
    return {"id": "comfyui", "name": "ComfyUI", "kinds": ["text-to-image", "image-edit", "upscale", "text-to-video", "image-to-video"],
            "installed": bool(dirs), "running": running, "endpoint": base if running else None, "dirs": dirs,
            "models": models, "system_stats": stats,
            "notes": ["Home Plate v0.1 detects ComfyUI models and plans for them; timing runs through ComfyUI are not built yet."] if dirs else []}


DIFFUSERS_TASKS = {"StableDiffusionPipeline": "text-to-image", "StableDiffusionXLPipeline": "text-to-image",
                   "FluxPipeline": "text-to-image", "StableDiffusion3Pipeline": "text-to-image",
                   "QwenImagePipeline": "text-to-image", "ZImagePipeline": "text-to-image",
                   "QwenImageEditPipeline": "image-edit", "FluxKontextPipeline": "image-edit",
                   "WanPipeline": "text-to-video", "WanImageToVideoPipeline": "image-to-video",
                   "LTXPipeline": "text-to-video", "LTXImageToVideoPipeline": "image-to-video",
                   "StableDiffusionUpscalePipeline": "upscale"}


def detect_diffusers(envs: list) -> dict:
    py = next((e["python"] for e in envs if "diffusers" in e["packages"] and "torch" in e["packages"]), None)
    models = []
    for r in hf_cached_repos():
        if "model_index.json" not in r["files"]:
            continue
        try:
            idx = json.loads(Path(r["snapshot"], "model_index.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        cls = idx.get("_class_name", "")
        models.append({"id": f"diffusers:{r['repo']}", "runtime": "diffusers", "name": r["repo"], "kind": "diffusion",
                       "task": DIFFUSERS_TASKS.get(cls), "pipeline": cls, "path": r["snapshot"],
                       "size_bytes": r["size_bytes"], "problems": [], "status": "ok", "caps_declared": {}})
    return {"id": "diffusers", "name": "diffusers (PyTorch)", "kinds": ["text-to-image", "image-edit", "text-to-video", "image-to-video"],
            "installed": bool(py), "running": False, "python": py, "models": models,
            "notes": [] if py else (["Diffusers pipelines are in the Hugging Face cache but no Python here has diffusers + torch."] if models else [])}
