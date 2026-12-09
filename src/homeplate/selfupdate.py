"""homeplate self-update: upgrade with the same tool that installed it.

- installed with uv tool, pipx or pip: runs that tool's upgrade against the configured source
- running as a single-file homeplate.pyz: downloads the new file and its SHA256SUMS from the
  configured release location, checks the hash, then swaps the file in place
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

from . import __version__
from .util import USER_AGENT, check_argv, config_value, which

DEFAULT_SOURCE = "homeplate"
DEFAULT_RELEASES = "https://homeplate-app.pages.dev/download"


def install_kind() -> str:
    exe = os.path.normcase(sys.executable)
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0.endswith(".pyz"):
        return "pyz"
    # The no-pip installer puts the zipapp at ~/.local/bin/homeplate, with no .pyz suffix: this
    # module then lives inside the file being run.
    if argv0 and os.path.isfile(argv0) and os.path.abspath(__file__).startswith(os.path.abspath(argv0) + os.sep):
        return "pyz"
    if "pipx" in exe:
        return "pipx"
    if os.sep + "uv" + os.sep in exe and "tools" in exe:
        return "uv"
    return "pip"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def _versions_newer(a: str, b: str) -> bool:
    def t(v):
        return tuple(int(x) if x.isdigit() else 0 for x in v.split("."))
    return t(a) > t(b)


def self_update(dry_run: bool = False) -> dict:
    kind = install_kind()
    source = config_value("source", "HOMEPLATE_SOURCE", DEFAULT_SOURCE)
    if kind == "pyz":
        base = config_value("releases_url", "HOMEPLATE_RELEASES_URL", DEFAULT_RELEASES).rstrip("/")
        try:
            latest = json.loads(_get(f"{base}/version.json").decode())
            sums = _get(f"{base}/SHA256SUMS").decode()
        except OSError as e:
            return {"ok": False, "message": f"could not reach {base}: {e}"}
        if not _versions_newer(latest.get("version", "0"), __version__):
            return {"ok": True, "message": f"already up to date ({__version__})"}
        want = next((l.split()[0] for l in sums.splitlines() if l.strip().endswith("homeplate.pyz")), None)
        if not want:
            return {"ok": False, "message": "SHA256SUMS does not list homeplate.pyz"}
        if dry_run:
            return {"ok": True, "message": f"would update {__version__} -> {latest['version']} from {base}/homeplate.pyz"}
        data = _get(f"{base}/homeplate.pyz")
        if hashlib.sha256(data).hexdigest() != want:
            return {"ok": False, "message": "download does not match the published SHA256SUMS; nothing changed"}
        target = Path(sys.argv[0]).resolve()
        tmp = target.with_suffix(".new")
        tmp.write_bytes(data)
        if os.name != "nt":
            os.chmod(tmp, target.stat().st_mode)  # keep it executable when it is run directly
        os.replace(tmp, target)
        return {"ok": True, "message": f"updated to {latest['version']}"}
    if kind == "uv" and which(["uv"]):
        cmd = ["uv", "tool", "upgrade", "homeplate"] if source == DEFAULT_SOURCE else ["uv", "tool", "install", "--force", source]
    elif kind == "pipx" and which(["pipx"]):
        cmd = ["pipx", "upgrade", "homeplate"] if source == DEFAULT_SOURCE else ["pipx", "install", "--force", source]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade", source]
    if dry_run:
        return {"ok": True, "message": "would run: " + " ".join(cmd), "command": cmd}
    rc = subprocess.call(check_argv(cmd))
    return {"ok": rc == 0, "message": f"{' '.join(cmd)} exited with {rc}", "command": cmd}
