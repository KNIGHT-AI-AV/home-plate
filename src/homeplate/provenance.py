"""Check that a model file is byte-for-byte the file its source published.

Hugging Face stores large files with Git LFS, and the LFS object id is the file's sha256. Ollama
names every blob by its sha256 digest. So a local hash compared to either is content proof, not a
label check. Never ask a model what it is: self-reports are made up. A matching hash proves which
file you have; it does not prove what was done to the weights before they were published.
"""
from __future__ import annotations

import hashlib
import os
import urllib.parse
from typing import Callable, Optional

from .util import http_json

HF = "https://huggingface.co"


def sha256_file(path: str, progress: Optional[Callable[[int, int], None]] = None, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    total = os.path.getsize(path)
    done = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            done += len(b)
            if progress:
                progress(done, total)
    return h.hexdigest()


def hf_model_info(repo: str) -> dict:
    return http_json(f"{HF}/api/models/{urllib.parse.quote(repo, safe='/')}", timeout=20)


def hf_file_info(repo: str, path: str, revision: str = "main") -> dict:
    """Size and LFS sha256 of one file in a Hugging Face repo, at a revision."""
    url = f"{HF}/api/models/{urllib.parse.quote(repo, safe='/')}/paths-info/{urllib.parse.quote(revision, safe='')}"
    res = http_json(url, {"paths": [path]}, timeout=20)
    if not res:
        raise FileNotFoundError(f"{path} not found in {repo}@{revision}")
    item = res[0]
    lfs = item.get("lfs") or {}
    return {"path": item.get("path"), "size": lfs.get("size") or item.get("size"), "sha256": lfs.get("oid"),
            "is_lfs": bool(lfs)}


def verify_against_hf(local: str, repo: str, path: str, revision: str = "main",
                      progress: Optional[Callable[[int, int], None]] = None) -> dict:
    info = hf_file_info(repo, path, revision)
    if not info.get("sha256"):
        return {"ok": None, "reason": "the source does not publish an LFS hash for this file", "remote": info}
    local_hash = sha256_file(local, progress)
    return {"ok": local_hash == info["sha256"], "local_sha256": local_hash, "published_sha256": info["sha256"],
            "source": f"{HF}/{repo}/blob/{revision}/{path}", "size_matches": os.path.getsize(local) == info.get("size")}


def verify_ollama_blob(blob_path: str, digest: str, progress: Optional[Callable[[int, int], None]] = None) -> dict:
    want = digest.split(":", 1)[-1]
    got = sha256_file(blob_path, progress)
    return {"ok": got == want, "local_sha256": got, "manifest_digest": want}
