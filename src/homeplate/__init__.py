"""Home Plate: find the local AI model that runs best on this machine, measured here.

Library use:

    import homeplate
    choice = homeplate.pick_model("agent")          # scan, fit logic, quick real check
    ep = homeplate.ensure_model("chat", start=True)  # pick, install if needed, start a server
    if ep.ok:
        print(ep.base_url, ep.model)                 # OpenAI-compatible
        ep.stop()
    else:
        print("no local model:", ep.reason)          # fall back to whatever you use otherwise

Everything runs on this machine. Nothing about the machine or its models is sent anywhere.
"""
from __future__ import annotations

__version__ = "0.1.0"

import subprocess
import sys
import time
from typing import Optional

__all__ = ["__version__", "scan", "pick_model", "ensure_model", "Endpoint", "measure", "tasks"]


def scan() -> dict:
    from .pick import scan as _scan
    return _scan()


def tasks() -> dict:
    from .tasks import TASKS
    return TASKS


def pick_model(task: str = "chat", budget_s: float = 45.0, mode: str = "check", top: int = 2, headroom_gb: float = 1.0) -> dict:
    """Rank installed models for a task. mode: 'scan', 'logic' (estimates only) or 'check' (quick real test)."""
    from .pick import pick
    return pick(task, stop_after={"scan": 1, "logic": 2, "check": 3}[mode], top_n=top, budget_s=budget_s, headroom_gb=headroom_gb)


def measure(model: str, task: Optional[str] = None, budget_s: float = 45.0) -> dict:
    from .pick import check
    return check(model, task, budget_s=budget_s)


class Endpoint:
    """An OpenAI-compatible endpoint for the chosen model, or a clean 'no local model' answer."""

    def __init__(self, ok: bool, reason: str = "", base_url: Optional[str] = None, model: Optional[str] = None,
                 pick: Optional[dict] = None, process: Optional[subprocess.Popen] = None):
        self.ok, self.reason, self.base_url, self.model, self.pick, self._proc = ok, reason, base_url, model, pick, process

    def to_dict(self) -> dict:
        return {"ok": self.ok, "reason": self.reason, "base_url": self.base_url, "model": self.model,
                "started_server": self._proc is not None,
                "verdict": (self.pick or {}).get("verdict"), "measured": (self.pick or {}).get("measured")}

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()

    def __repr__(self) -> str:
        return f"Endpoint(ok={self.ok}, base_url={self.base_url!r}, model={self.model!r}, reason={self.reason!r})"


def ensure_model(task: str = "chat", install: bool = False, yes: bool = False, start: bool = False, port: int = 0,
                 budget_s: float = 45.0) -> Endpoint:
    """Pick the best installed model; optionally install one if none passes; optionally start its server.
    Never raises for 'nothing suitable': returns Endpoint(ok=False, reason=...) so callers can fall back."""
    from .pick import pick
    from .util import free_port, http_ok
    # Invalid arguments are a caller error: raise before anything runs.
    if not isinstance(task, str) or not task.strip() or len(task) > 40:
        raise ValueError(f"invalid task {task!r}")
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError(f"invalid port {port!r}: expected a whole number from 0 to 65535")
    if isinstance(budget_s, bool) or not isinstance(budget_s, (int, float)) or not 5 <= budget_s <= 3600:
        raise ValueError(f"invalid budget_s {budget_s!r}: expected a number from 5 to 3600")
    try:
        res = pick(task, budget_s=budget_s, downloads=False)
    except Exception as e:  # noqa: BLE001
        return Endpoint(False, f"scan failed: {e}")
    win = res.get("winner")
    if (not win or win.get("verdict") != "verified") and install:
        from .install import get
        g = get(task, yes=yes)
        if g.get("status") == "installed_and_verified":
            res = pick(task, budget_s=budget_s, downloads=False)
            win = res.get("winner")
    if not win:
        return Endpoint(False, "no installed model fits this task on this machine", pick=res)
    launch = win.get("launch") or {}
    if not launch.get("command"):
        if launch.get("base_url"):
            return Endpoint(True, "served by its runtime", launch["base_url"], launch.get("model"), win)
        return Endpoint(False, "the best model has no server Home Plate can start (see pick output)", pick=win)
    if not start:
        return Endpoint(True, "not started (start=True starts it)", launch["base_url"], launch.get("model"), win)
    cmd = list(launch["command"])
    port = port or free_port()
    cmd[cmd.index("--port") + 1] = str(port)
    flags = 0x08000000 if sys.platform == "win32" else 0
    from .util import check_argv
    try:
        check_argv(cmd)
    except ValueError as e:
        return Endpoint(False, str(e), pick=win)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
    base = f"http://127.0.0.1:{port}"
    t0 = time.time()
    while time.time() - t0 < 600:
        if proc.poll() is not None:
            return Endpoint(False, f"server exited with code {proc.returncode}", pick=win)
        if http_ok(base + "/health"):
            return Endpoint(True, "started", base + "/v1", launch.get("model"), win, proc)
        time.sleep(0.5)
    proc.kill()
    return Endpoint(False, "server did not become ready in 10 minutes", pick=win)
