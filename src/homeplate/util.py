"""Small shared helpers: config, paths, HTTP, subprocess. Standard library only."""
from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Optional

USER_AGENT = "homeplate/0.1"
GB = 1024 ** 3
MB = 1024 ** 2


def home_dir() -> Path:
    """Where Home Plate keeps its config, cache and measurement history."""
    override = os.environ.get("HOMEPLATE_HOME")
    if override:
        return Path(override)
    return Path.home() / ".homeplate"


def config_path() -> Path:
    return home_dir() / "config.json"


def load_config() -> dict:
    try:
        return json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_config(cfg: dict) -> None:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def config_list(key: str, env: Optional[str] = None) -> list:
    """A list setting from the environment (os.pathsep separated) plus config.json."""
    out: list = []
    if env and os.environ.get(env):
        out += [x for x in os.environ[env].split(os.pathsep) if x.strip()]
    val = load_config().get(key)
    if isinstance(val, list):
        out += [str(x) for x in val]
    elif isinstance(val, str) and val:
        out.append(val)
    seen, uniq = set(), []
    for x in out:
        k = os.path.normcase(os.path.abspath(os.path.expanduser(x)))
        if k not in seen:
            seen.add(k)
            uniq.append(os.path.expanduser(x))
    return uniq


def config_value(key: str, env: Optional[str] = None, default: Any = None) -> Any:
    if env and os.environ.get(env):
        return os.environ[env]
    return load_config().get(key, default)


def is_windows() -> bool:
    return platform.system() == "Windows"


def is_mac() -> bool:
    return platform.system() == "Darwin"


def which(names: Iterable[str], extra_dirs: Iterable[str] = ()) -> Optional[str]:
    """First executable found on PATH or in extra_dirs."""
    for name in names:
        hit = shutil.which(name)
        if hit and not (is_windows() and hit.lower().endswith(BATCH_SUFFIXES)):
            return hit
    for d in extra_dirs:
        for name in names:
            for cand in (name, name + ".exe"):
                p = Path(os.path.expanduser(d)) / cand
                if p.is_file():
                    return str(p)
    return None


BATCH_SUFFIXES = (".bat", ".cmd")


def check_argv(cmd: list) -> list:
    """Refuse to start a .bat or .cmd file on Windows. CreateProcess hands those to cmd.exe, which
    parses the arguments again, so a file or model name holding & or | could run a command. Every
    process Home Plate starts goes through here; none of them uses a shell. Returns cmd unchanged."""
    if not cmd or not all(isinstance(c, str) for c in cmd):
        raise ValueError("a command must be a non-empty list of strings")
    if is_windows() and cmd[0].strip().strip('"').lower().endswith(BATCH_SUFFIXES):
        raise ValueError(f"refusing to run {cmd[0]}: .bat and .cmd files are run by cmd.exe; use the .exe instead")
    return cmd


def run(cmd: list, timeout: float = 10.0, env: Optional[dict] = None) -> tuple:
    """Run a command; return (returncode, stdout, stderr). Never raises for a missing binary."""
    try:
        check_argv(cmd)
    except ValueError as e:
        return -1, "", str(e)
    kwargs: dict = {}
    if is_windows():
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env,
                           encoding="utf-8", errors="replace", **kwargs)
        return p.returncode, p.stdout or "", p.stderr or ""
    except (OSError, subprocess.SubprocessError) as e:
        return -1, "", str(e)


def http_json(url: str, data: Any = None, timeout: float = 10.0, method: Optional[str] = None,
              headers: Optional[dict] = None) -> Any:
    """GET (or POST when data is given) and parse JSON. Raises on HTTP or network errors."""
    body = None
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw.decode("utf-8")) if raw else None


def http_ok(url: str, timeout: float = 1.5) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def disk_free(path: str) -> Optional[int]:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        return shutil.disk_usage(str(p)).free
    except OSError:
        return None


def gb(n: Optional[float], nd: int = 1) -> Optional[float]:
    return None if n is None else round(n / GB, nd)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def eprint(*a: Any) -> None:
    print(*a, file=sys.stderr, flush=True)


def human_bytes(n: Optional[float]) -> str:
    if n is None:
        return "?"
    if n >= GB:
        return f"{n / GB:.1f} GB"
    if n >= MB:
        return f"{n / MB:.0f} MB"
    return f"{n / 1024:.0f} KB"
