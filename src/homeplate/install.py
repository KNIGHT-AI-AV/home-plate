"""Stage 4: install the best model for a task, safely.

Rules:
- Official sources only: the Ollama library (through the user's own Ollama) and Hugging Face repos.
- The download must hash to the source's published sha256 (Hugging Face LFS oid, Ollama digest).
  A mismatch is refused and the partial file removed. If the catalog's recorded hash and the
  source's hash disagree, nothing is downloaded.
- Disk space is checked first. Size, license and source are shown and confirmed (unless --yes).
- Existing files and models are never overwritten or deleted.
- After installing, the fast check runs on the new model. If it fails, the next pick is tried.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from . import catalog as catalog_mod
from .files import install_dir
from .hardware import scan_hardware
from .logic import DEFAULT_HEADROOM, suggest_downloads
from .provenance import HF, hf_file_info, hf_model_info, verify_ollama_blob
from .runtimes.text import llama_server_binary, ollama_base, ollama_models_dir
from .tasks import TASKS, resolve
from .util import GB, USER_AGENT, disk_free, http_ok, human_bytes

ALLOWED_HOSTS = ("huggingface.co", "registry.ollama.ai")

MANUAL_STEPS = {
    "text-to-image": ["Install stable-diffusion.cpp (github.com/leejet/stable-diffusion.cpp releases) or ComfyUI.",
                      "Download a model the site lists for your tier, with its VAE and text encoder, into one folder.",
                      "Run: homeplate config add-dir <that folder>, then homeplate pick --task text-to-image."],
    "image-edit": ["Use ComfyUI or diffusers with an image-editing model from the catalog (for example Qwen-Image-Edit).",
                   "Home Plate v0.1 plans memory for these but does not install them yet."],
    "upscale": ["stable-diffusion.cpp can upscale with an ESRGAN model (--upscale-model).",
                "Home Plate v0.1 lists upscalers but does not install them yet."],
    "text-to-video": ["Use ComfyUI or diffusers (Wan 2.x, LTX-Video) or stable-diffusion.cpp with a Wan GGUF.",
                      "Home Plate v0.1 estimates fit for video models but does not install them yet."],
    "image-to-video": ["Same runtimes as text-to-video, with an image-to-video model (for example Wan 2.2 TI2V 5B).",
                       "Home Plate v0.1 estimates fit but does not install them yet."],
    "text-to-speech": ["pip install kokoro (Apache-2.0 voice model, about 330 MB) or install Piper and a voice.",
                       "Home Plate v0.1 detects them; it does not install them yet."],
    "music": ["Use ComfyUI or the model's own repo (for example ACE-Step). Home Plate v0.1 does not install these yet."],
    "3d": ["Use the model's own repo or ComfyUI nodes. Home Plate v0.1 lists 3D models but does not install them yet."],
    "vision": ["Pick a vision model in the catalog that ships an mmproj file; Home Plate installs both for llama.cpp."],
}


class InstallRefused(Exception):
    pass


def _check_host(url: str) -> None:
    host = urllib.request.urlparse(url).hostname or ""
    if not any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS):
        raise InstallRefused(f"refusing to download from {host}: only Hugging Face and the Ollama library are allowed")


def _confirm(lines: list, yes: bool, ask: Callable[[str], str] = input) -> bool:
    for l in lines:
        print("  " + l, file=sys.stderr)
    if yes:
        return True
    try:
        return ask("  Download and install? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def download_verified(url: str, dest: Path, expect_sha256: str, expect_size: Optional[int],
                      progress: Optional[Callable[[int, int], None]] = None) -> dict:
    """Stream to dest.part while hashing; rename only if the hash matches."""
    _check_host(url)
    if dest.exists():
        raise InstallRefused(f"{dest} already exists; Home Plate never overwrites model files")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    done = 0
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or expect_size or 0)
        while True:
            b = r.read(4 << 20)
            if not b:
                break
            f.write(b)
            h.update(b)
            done += len(b)
            if progress:
                progress(done, total)
    got = h.hexdigest()
    if got != expect_sha256 or (expect_size and done != expect_size):
        part.unlink(missing_ok=True)
        raise InstallRefused(f"hash mismatch: got {got[:16]}..., source published {expect_sha256[:16]}...; file removed")
    os.replace(part, dest)
    return {"path": str(dest), "sha256": got, "bytes": done, "seconds": round(time.time() - t0, 1)}


def _bar(done: int, total: int) -> None:
    if total:
        pct = done * 100 // total
        print(f"\r  {human_bytes(done)} / {human_bytes(total)} ({pct}%)", end="", file=sys.stderr, flush=True)


def install_hf_gguf(art: dict, entry: dict, yes: bool, ask=input) -> dict:
    repo, path = art["repo"], art["file"]
    info = hf_model_info(repo)
    if info.get("gated"):
        raise InstallRefused(f"{repo} is gated (needs a Hugging Face login and license acceptance); install it manually")
    revision = info.get("sha") or "main"
    # A split model (several -0000N-of-0000M.gguf parts) installs every part; llama.cpp loads it from part 1.
    parts = [(p["file"], p.get("sha256")) for p in art.get("parts") or []] or [(path, art.get("sha256"))]
    files = parts + ([(art["mmproj"], art.get("mmproj_sha256"))] if art.get("mmproj") else [])
    metas = []
    for fpath, cat_sha in files:
        fi = hf_file_info(repo, fpath, revision)
        if not fi.get("sha256"):
            raise InstallRefused(f"{repo}/{fpath} has no published sha256; refusing to install unverifiable weights")
        if cat_sha and cat_sha != fi["sha256"]:
            raise InstallRefused(f"catalog hash for {fpath} disagrees with the source; refusing")
        metas.append((fpath, fi))
    size = sum(fi["size"] or 0 for _, fi in metas)
    target = install_dir() / repo.replace("/", "--")
    free = disk_free(str(target))
    license_ = (info.get("cardData") or {}).get("license") or entry.get("license") or "unknown"
    if free is not None and free < size + GB:
        raise InstallRefused(f"not enough disk space at {target}: need {human_bytes(size + GB)}, have {human_bytes(free)}")
    ok = _confirm([f"Model:   {entry.get('name') or repo}",
                   f"Source:  {HF}/{repo} (revision {revision[:10]})",
                   f"Files:   {', '.join(p for p, _ in metas)}",
                   f"Size:    {human_bytes(size)}   License: {license_}",
                   f"Into:    {target}   (free: {human_bytes(free)})",
                   "Check:   sha256 of every file must match the source's published LFS hash"], yes, ask)
    if not ok:
        return {"status": "cancelled"}
    results = []
    for fpath, fi in metas:
        dest = target / Path(fpath).name
        if dest.exists():
            from .provenance import sha256_file
            if sha256_file(str(dest)) == fi["sha256"]:
                results.append({"path": str(dest), "sha256": fi["sha256"], "already_present": True})
                continue
            raise InstallRefused(f"{dest} exists with different content; not overwriting")
        url = f"{HF}/{repo}/resolve/{revision}/{fpath}"
        results.append(download_verified(url, dest, fi["sha256"], fi["size"], _bar))
        print("", file=sys.stderr)
    return {"status": "installed", "runtime": "llamacpp", "repo": repo, "revision": revision, "license": license_,
            "files": results}


def install_ollama(ref: str, entry: dict, yes: bool, ask=input) -> dict:
    base = ollama_base()
    if not http_ok(base + "/api/version"):
        raise InstallRefused("Ollama is not running")
    name, _, tag = ref.partition(":")
    tag = tag or "latest"
    repo = name if "/" in name else f"library/{name}"
    murl = f"https://registry.ollama.ai/v2/{repo}/manifests/{tag}"
    _check_host(murl)
    req = urllib.request.Request(murl, headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json",
                                                "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as r:
        manifest = json.loads(r.read().decode())
    size = sum(l.get("size", 0) for l in manifest.get("layers", []))
    model_layer = next((l for l in manifest["layers"] if l["mediaType"].endswith(".model")), None)
    store = ollama_models_dir()
    free = disk_free(str(store))
    if free is not None and free < size + GB:
        raise InstallRefused(f"not enough disk space in {store}: need {human_bytes(size + GB)}, have {human_bytes(free)}")
    ok = _confirm([f"Model:   {entry.get('name') or ref}", f"Source:  Ollama library ({ref})",
                   f"Size:    {human_bytes(size)}   License: {entry.get('license') or 'see the model page'}",
                   f"Into:    {store} (Ollama's own model folder)",
                   "Check:   Ollama verifies each layer's sha256; Home Plate re-hashes the weights afterwards"], yes, ask)
    if not ok:
        return {"status": "cancelled"}
    body = json.dumps({"model": ref, "stream": False}).encode()
    preq = urllib.request.Request(base + "/api/pull", data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(preq, timeout=7200) as r:
        res = json.loads(r.read().decode() or "{}")
    if res.get("status") != "success":
        raise InstallRefused(f"ollama pull did not succeed: {res}")
    blob = store / "blobs" / model_layer["digest"].replace(":", "-")
    v = verify_ollama_blob(str(blob), model_layer["digest"])
    if not v["ok"]:
        raise InstallRefused("weights on disk do not match the manifest digest after pull")
    return {"status": "installed", "runtime": "ollama", "ref": ref, "sha256": v["local_sha256"], "bytes": size}


def get(task: str, yes: bool = False, dry_run: bool = False, max_attempts: int = 2, ask=input, evaluate_after: bool = True,
        max_bytes: Optional[int] = None) -> dict:
    """Rank installable models for this machine, install the best, check it, fall back if it fails."""
    task = resolve(task)
    hw = scan_hardware()
    cat = catalog_mod.load_auto()
    out: dict = {"task": task, "attempts": []}
    have_llama = bool(llama_server_binary())
    have_ollama = http_ok(ollama_base() + "/api/version")
    runtimes = [r for r, ok in (("ollama", have_ollama), ("llamacpp", have_llama)) if ok]
    cands = suggest_downloads(task, hw, cat, set(), DEFAULT_HEADROOM, limit=8, runtimes=runtimes) if runtimes else []
    by_id = {e["id"]: e for e in cat.get("models", [])}
    installable = [(c, by_id.get(c["id"], {}), c["artifact"]) for c in cands
                   if not max_bytes or (c["artifact"].get("size_bytes") or 0) <= max_bytes]
    out["candidates"] = [{"id": c["id"], "name": c.get("name"), "verdict": c["verdict"], "size_bytes": a.get("size_bytes"),
                          "runtime": a.get("runtime"), "license": e.get("license")} for c, e, a in installable]
    if not installable:
        out["status"] = "nothing_installable"
        out["manual_steps"] = MANUAL_STEPS.get(task, ["No installable open-weight model in the catalog for this task and machine."])
        if task in TASKS and TASKS[task]["kinds"][0] in ("text", "embedding") and not (have_llama or have_ollama):
            out["manual_steps"] = ["Install Ollama (ollama.com) or llama.cpp, then run this again."]
        return out
    if dry_run:
        out["status"] = "dry_run"
        return out
    from .pick import check
    for c, entry, a in installable[:max_attempts]:
        att: dict = {"id": c["id"], "runtime": a["runtime"]}
        out["attempts"].append(att)
        try:
            if a["runtime"] == "ollama":
                att["install"] = install_ollama(a["ref"], entry, yes, ask)
            else:
                att["install"] = install_hf_gguf(a, entry, yes, ask)
        except InstallRefused as e:
            att["error"] = str(e)
            continue
        except OSError as e:
            att["error"] = f"network or disk error: {e}"
            continue
        if att["install"].get("status") == "cancelled":
            out["status"] = "cancelled"
            return out
        if not evaluate_after:
            out["status"] = "installed"
            return out
        query = a.get("ref") or a.get("file")
        res = check(query, task)
        att["check"] = res
        if res.get("verdict") == "verified":
            out["status"] = "installed_and_verified"
            out["winner"] = res
            return out
        att["error"] = "installed, but the fast check did not pass; trying the next pick (the file is kept)"
    out["status"] = "failed"
    return out
