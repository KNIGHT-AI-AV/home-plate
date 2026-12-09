"""The model catalog: open-weight models per task, where to get them, their published hashes,
and benchmark priors. Downloaded as one file and used locally.

Privacy: fetching the catalog is a plain GET with no query string, no hardware details, no model
list and no identifiers. Every decision is made on this machine. There is no telemetry.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from importlib import resources
from pathlib import Path
from typing import Optional

from .util import USER_AGENT, config_value, home_dir

DEFAULT_URL = "https://homeplate-app.pages.dev/v1/catalog"


def catalog_url() -> str:
    return config_value("catalog_url", "HOMEPLATE_CATALOG_URL", DEFAULT_URL)


def cache_path() -> Path:
    return home_dir() / "cache" / "catalog.json"


def _seed() -> dict:
    try:
        return json.loads(resources.files("homeplate").joinpath("data/catalog.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, FileNotFoundError):
        return {"schema": 1, "models": [], "source": "empty"}


def load() -> dict:
    """Last downloaded catalog if present, else the snapshot shipped with this version."""
    try:
        data = json.loads(cache_path().read_text(encoding="utf-8"))
        data.setdefault("_origin", "cache")
        return data
    except (OSError, ValueError):
        data = _seed()
        data.setdefault("_origin", "bundled snapshot")
        return data


def update(timeout: float = 15.0) -> dict:
    """Refresh from the catalog service with an ETag. Offline or failing: keep what we have."""
    cur = load()
    etag = cur.get("_etag") if cur.get("_origin") == "cache" else None
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if etag:
        headers["If-None-Match"] = etag
    try:
        req = urllib.request.Request(catalog_url(), headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
            data["_etag"] = r.headers.get("ETag")
    except urllib.error.HTTPError as e:
        if e.code == 304:
            return {"status": "unchanged", "models": len(cur.get("models", [])), "origin": "cache"}
        return {"status": "offline", "error": f"HTTP {e.code}", "models": len(cur.get("models", [])), "origin": cur.get("_origin")}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return {"status": "offline", "error": str(e)[:200], "models": len(cur.get("models", [])), "origin": cur.get("_origin")}
    if not isinstance(data.get("models"), list):
        return {"status": "rejected", "error": "catalog response has no models list", "origin": cur.get("_origin")}
    data["_origin"] = "cache"
    p = cache_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, p)
    return {"status": "updated", "models": len(data["models"]), "generated_at": data.get("generated_at")}


AUTO_UPDATE_DAYS = 7


def load_auto(max_age_days: float = AUTO_UPDATE_DAYS) -> dict:
    """The catalog, refreshed first if the local copy is missing or older than a week.

    The refresh is the same plain GET as `homeplate catalog update` (no query string, nothing about
    this machine) with a short timeout; offline, the local copy is used. Turn it off with
    `homeplate config set catalog_auto_update false` or HOMEPLATE_OFFLINE=1.
    """
    import time
    off = os.environ.get("HOMEPLATE_OFFLINE") or str(config_value("catalog_auto_update", None, True)).lower() in ("false", "0", "no")
    if not off:
        try:
            age_days = (time.time() - cache_path().stat().st_mtime) / 86400
        except OSError:
            age_days = None
        if age_days is None or age_days > max_age_days:
            update(timeout=5.0)
    return load()


# norm() turns "_" into "-" first, so a quant suffix such as Q4_K_M or Q8_0 arrives as q4-k-m or q8-0.
QUANT_TAIL = re.compile(r"[-_.](i?q\d+(?:[-_](?:[a-z]{1,2}|\d))*|f16|bf16|f32|fp16|fp8|mxfp4|ud[-_][\w-]+|gguf|instruct-gguf)$", re.I)


def norm(name: str) -> str:
    n = (name or "").lower()
    n = re.sub(r"\.gguf$", "", n)
    n = n.split("/")[-1]
    n = n.replace(":latest", "").replace(":", "-").replace("_", "-").replace(" ", "-").replace(".", "-")
    prev = None
    while prev != n:
        prev = n
        n = QUANT_TAIL.sub("", n)
    return re.sub(r"-+", "-", n).strip("-")


def match(model: dict, cat: Optional[dict] = None) -> Optional[dict]:
    """The catalog entry for a local model, by name, Ollama tag, GGUF metadata name or file name."""
    cat = cat or load()
    names = {norm(model.get("name", ""))}
    g = model.get("gguf") or {}
    if g.get("name"):
        names.add(norm(g["name"]))
    if model.get("path"):
        names.add(norm(os.path.basename(model["path"])))
    names.discard("")
    best, best_len = None, 0
    for e in cat.get("models", []):
        aliases = {norm(a) for a in e.get("aliases", [])} | {norm(e.get("id", "")), norm(e.get("name", ""))}
        for a in aliases:
            if not a:
                continue
            for n in names:
                if n == a and len(a) > best_len:
                    best, best_len = e, len(a) + 1000
    return best


def for_task(task: str, cat: Optional[dict] = None) -> list:
    cat = cat or load()
    return [e for e in cat.get("models", []) if task in e.get("tasks", []) and e.get("open_weight", True)]


def search(query: str, cat: Optional[dict] = None, limit: int = 20) -> list:
    cat = cat or load()
    q = query.lower()
    hits = [e for e in cat.get("models", []) if q in json.dumps(e).lower()]
    return hits[:limit]
