"""homeplate self-update: upgrade with the same tool that installed it.

- installed with uv tool, pipx or pip: downloads the latest wheel from the release folder, checks it
  against SHA256SUMS, then reinstalls with the same tool (or installs the configured source instead)
- running as a single-file homeplate.pyz: downloads the new file and its SHA256SUMS from the
  configured release location, checks the hash, then swaps the file in place
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from . import __version__
from .util import USER_AGENT, check_argv, config_value, which

DEFAULT_SOURCE = ""  # empty: the latest wheel from DEFAULT_RELEASES, checked against SHA256SUMS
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


WHEEL_NAME = re.compile(r"homeplate-[0-9][0-9A-Za-z.+]*-py3-none-any\.whl")


def _listed_hash(sums: str, name: str):
    for line in sums.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == name:
            return parts[0].lower()
    return None


def self_update(dry_run: bool = False) -> dict:
    """Update to the latest release. With no source configured, the new file (wheel or single-file
    build) comes from the release folder and must match its SHA256SUMS before anything changes."""
    kind = install_kind()
    source = config_value("source", "HOMEPLATE_SOURCE", DEFAULT_SOURCE)
    tmpdir = None
    if kind == "pyz" or not source:
        base = config_value("releases_url", "HOMEPLATE_RELEASES_URL", DEFAULT_RELEASES).rstrip("/")
        try:
            latest = json.loads(_get(f"{base}/version.json").decode())
            sums = _get(f"{base}/SHA256SUMS").decode()
        except (OSError, ValueError) as e:
            return {"ok": False, "message": f"could not reach {base}: {e}"}
        if not _versions_newer(str(latest.get("version", "0")), __version__):
            return {"ok": True, "message": f"already up to date ({__version__})"}
        name = "homeplate.pyz" if kind == "pyz" else str(latest.get("wheel", ""))
        if name != "homeplate.pyz" and not WHEEL_NAME.fullmatch(name):
            return {"ok": False, "message": f"the release list at {base} names no usable wheel"}
        want = _listed_hash(sums, name)
        if not want:
            return {"ok": False, "message": f"SHA256SUMS does not list {name}"}
        if dry_run:
            return {"ok": True, "message": f"would update {__version__} -> {latest['version']} from {base}/{name}"}
        try:
            data = _get(f"{base}/{name}")
        except OSError as e:
            return {"ok": False, "message": f"could not download {name}: {e}"}
        if hashlib.sha256(data).hexdigest() != want:
            return {"ok": False, "message": "download does not match the published SHA256SUMS; nothing changed"}
        if kind == "pyz":
            target = Path(sys.argv[0]).resolve()
            tmp = target.with_suffix(".new")
            tmp.write_bytes(data)
            if os.name != "nt":
                os.chmod(tmp, target.stat().st_mode)  # keep it executable when it is run directly
            os.replace(tmp, target)
            return {"ok": True, "message": f"updated to {latest['version']}"}
        tmpdir = tempfile.mkdtemp(prefix="homeplate-update-")
        source = os.path.join(tmpdir, name)
        with open(source, "wb") as f:
            f.write(data)
    if kind == "uv" and which(["uv"]):
        cmd = ["uv", "tool", "install", "--force", source]
    elif kind == "pipx" and which(["pipx"]):
        cmd = ["pipx", "install", "--force", source]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade", source]
    try:
        if dry_run:
            return {"ok": True, "message": "would run: " + " ".join(cmd), "command": cmd}
        rc = subprocess.call(check_argv(cmd))
        return {"ok": rc == 0, "message": f"{' '.join(cmd)} exited with {rc}", "command": cmd}
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
