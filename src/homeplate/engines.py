"""Engines that load a model and answer probes: llama.cpp's llama-server, the Ollama API,
stable-diffusion.cpp's sd-cli, and Python speech engines in a child process.

Every engine reports what it actually did: layers on the GPU, buffer sizes, load time. Nothing
here trusts a model's own description of itself.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from .hardware import nvidia_used_bytes
from .util import MB, USER_AGENT, check_argv, free_port, is_windows

BUF_RE = re.compile(r"(CUDA\d+|Metal|ROCm\d*|Vulkan\d*|CPU|CUDA_Host)[\w ]*?\s(model|KV|compute|RS|output)\s+buffer size\s*=\s*([\d.]+)\s*MiB", re.I)
OFFLOAD_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")


class VramSampler:
    """Polls nvidia-smi in the background to catch peak VRAM during a run."""

    def __init__(self, gpu_index: int = 0, interval: float = 0.25):
        self.gpu_index, self.interval = gpu_index, interval
        self.peak: Optional[int] = None
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

    def __enter__(self) -> "VramSampler":
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = nvidia_used_bytes(self.gpu_index)
            if v is not None and (self.peak is None or v > self.peak):
                self.peak = v
            self._stop.wait(self.interval)

    def __exit__(self, *a: object) -> None:
        self._stop.set()
        if self._t:
            self._t.join(timeout=3)


def _post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class LlamaServer:
    """Runs llama-server for one model at one context size, with every layer forced onto the GPU
    (or none, for CPU-only), and auto-fit turned off so the context we ask for is the one we get."""

    def __init__(self, binary: str, model_path: str, ctx: int, gpu_layers: int = 999, mmproj: Optional[str] = None,
                 embedding: bool = False, extra: Optional[list] = None, gpu_index: int = 0):
        self.binary, self.model_path, self.ctx = binary, model_path, ctx
        self.gpu_layers, self.mmproj, self.embedding = gpu_layers, mmproj, embedding
        self.extra = extra or []
        self.gpu_index = gpu_index
        self.port = free_port()
        self.proc: Optional[subprocess.Popen] = None
        self.log_path = Path(tempfile.gettempdir()) / f"homeplate-llama-{self.port}.log"
        self.load_seconds: Optional[float] = None
        self.vram_before: Optional[int] = None
        self.vram_after: Optional[int] = None
        self.error: Optional[str] = None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def args(self) -> list:
        a = [self.binary, "-m", self.model_path, "-c", str(self.ctx), "-ngl", str(self.gpu_layers),
             "--host", "127.0.0.1", "--port", str(self.port), "-np", "1", "--no-webui"]
        a += ["-fit", "off", "--cache-ram", "0", "-lv", "4"]
        if self.mmproj:
            a += ["--mmproj", self.mmproj]
        else:
            a += ["--no-mmproj"]
        if self.embedding:
            a += ["--embedding"]
        return a + self.extra

    def start(self, timeout: float = 300.0) -> bool:
        self.vram_before = nvidia_used_bytes(self.gpu_index)
        flags = 0x08000000 if is_windows() else 0
        try:
            argv = check_argv(self.args())
        except ValueError as e:
            self.error = str(e)
            return False
        log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        t0 = time.time()
        self.proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                self.error = self._tail_error() or f"llama-server exited with code {self.proc.returncode}"
                return False
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=2) as r:
                    if r.status == 200:
                        self.load_seconds = time.time() - t0
                        self.vram_after = nvidia_used_bytes(self.gpu_index)
                        return True
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.25)
        self.error = f"model did not finish loading within {timeout:.0f} s"
        self.stop()
        return False

    def _tail_error(self) -> Optional[str]:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return None
        bad = [l for l in lines if re.search(r"error|failed|out of memory|unable", l, re.I)]
        return (bad[-1] if bad else (lines[-1] if lines else "")).strip()[:300]

    def log_facts(self) -> dict:
        """Buffer sizes and offload counts the server printed while loading."""
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {}
        bufs: dict = {}
        for dev, kind, mib in BUF_RE.findall(text):
            key = f"{kind.lower()}_{'gpu' if not dev.upper().startswith('CPU') else 'cpu'}"
            if dev.upper() == "CUDA_HOST":
                key = f"{kind.lower()}_host"
            bufs[key] = bufs.get(key, 0) + int(float(mib) * MB)
        m = OFFLOAD_RE.search(text)
        facts = {"buffers": bufs}
        if m:
            facts["layers_on_gpu"], facts["layers_total"] = int(m.group(1)), int(m.group(2))
        facts["flash_attn"] = bool(re.search(r"flash_attn\s*=\s*(1|true|enabled|auto -> 1)", text, re.I))
        return facts

    def completion(self, prompt: str, n_predict: int, ignore_eos: bool = True, timeout: float = 120) -> dict:
        return _post(self.base + "/completion", {"prompt": prompt, "n_predict": n_predict, "ignore_eos": ignore_eos,
                                                 "temperature": 0, "cache_prompt": False, "seed": 7}, timeout)

    def chat(self, messages: list, tools: Optional[list] = None, max_tokens: int = 256, timeout: float = 120,
             think: bool = False) -> dict:
        payload: dict = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": 7,
                         "chat_template_kwargs": {"enable_thinking": think}}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        return _post(self.base + "/v1/chat/completions", payload, timeout)

    def embeddings(self, texts: list, timeout: float = 60) -> list:
        r = _post(self.base + "/v1/embeddings", {"input": texts}, timeout)
        return [d["embedding"] for d in r["data"]]

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        # Give the driver a moment to hand the memory back before the next measurement.
        time.sleep(1.0)

    def __enter__(self) -> "LlamaServer":
        return self

    def __exit__(self, *a: object) -> None:
        self.stop()


class OllamaEngine:
    """Probe a model through a running Ollama. Uses /api/ps for VRAM and the CPU/GPU split."""

    def __init__(self, base: str, model: str, ctx: int):
        self.base, self.model, self.ctx = base, model, ctx
        self.load_seconds: Optional[float] = None
        self.error: Optional[str] = None

    def _opts(self) -> dict:
        return {"num_ctx": self.ctx, "temperature": 0, "seed": 7}

    def start(self, timeout: float = 300.0) -> bool:
        t0 = time.time()
        try:
            _post(self.base + "/api/generate", {"model": self.model, "prompt": "", "keep_alive": "5m",
                                                "options": self._opts()}, timeout)
            self.load_seconds = time.time() - t0
            return True
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
            return False

    def log_facts(self) -> dict:
        try:
            with urllib.request.urlopen(self.base + "/api/ps", timeout=5) as r:
                ps = json.loads(r.read().decode())
        except Exception:  # noqa: BLE001
            return {}
        for m in ps.get("models", []):
            if m.get("name", "").split(":")[0] == self.model.split(":")[0]:
                size, vram = m.get("size") or 0, m.get("size_vram") or 0
                return {"buffers": {"total_reported": size, "gpu_reported": vram},
                        "gpu_fraction": (vram / size) if size else None,
                        "note": "Ollama reports less than the real VRAM in use; compare with nvidia-smi"}
        return {}

    def completion(self, prompt: str, n_predict: int, ignore_eos: bool = True, timeout: float = 120) -> dict:
        r = _post(self.base + "/api/generate", {"model": self.model, "prompt": prompt, "raw": True, "stream": False,
                                                "options": {**self._opts(), "num_predict": n_predict}}, timeout)
        ev, ed = r.get("eval_count") or 0, (r.get("eval_duration") or 1) / 1e9
        return {"content": r.get("response", ""), "timings": {"predicted_n": ev, "predicted_per_second": ev / ed if ed else None}}

    def chat(self, messages: list, tools: Optional[list] = None, max_tokens: int = 256, timeout: float = 120,
             think: bool = False) -> dict:
        payload: dict = {"model": self.model, "messages": messages, "stream": False, "think": think,
                         "options": {**self._opts(), "num_predict": max_tokens}}
        if tools:
            payload["tools"] = tools
        r = _post(self.base + "/api/chat", payload, timeout)
        msg = r.get("message", {})
        calls = [{"function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"].get("arguments", {}))}}
                 for c in msg.get("tool_calls") or []]
        return {"choices": [{"message": {"content": msg.get("content", ""), "tool_calls": calls or None}}]}

    def embeddings(self, texts: list, timeout: float = 60) -> list:
        return _post(self.base + "/api/embed", {"model": self.model, "input": texts}, timeout)["embeddings"]

    def stop(self) -> None:
        try:
            _post(self.base + "/api/generate", {"model": self.model, "keep_alive": 0}, 30)
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "OllamaEngine":
        return self

    def __exit__(self, *a: object) -> None:
        self.stop()


SD_SAMPLING_RE = re.compile(r"sampling completed, taking ([\d.]+)s")
SD_TOTAL_RE = re.compile(r"generate_image completed in ([\d.]+)s")
SD_LOAD_RE = re.compile(r"loading tensors completed, taking ([\d.]+)s")
SD_DECODE_RE = re.compile(r"(?:latent|decode)\w*[^\n]*?(?:completed|done), taking ([\d.]+)s", re.I)
SD_ENCODE_RE = re.compile(r"get_learned_condition completed, taking ([\d.]+)\s*(ms|s)", re.I)
SD_PARAMS_RE = re.compile(r"total params memory size = ([\d.]+)MB \(VRAM ([\d.]+)MB")
SD_STEP_RE = re.compile(r"\|\s*(\d+)/(\d+) - ([\d.]+)(s/it|it/s)")
SD_COMPUTE_RE = re.compile(r"(\w+) compute buffer size: ([\d.]+) MB\(VRAM\)")
SD_DECODE_STAGE_RE = re.compile(r"decode_first_stage completed, taking ([\d.]+)s")


def run_sd_cli(binary: str, model: dict, recipe: dict, width: int, height: int, steps: int, frames: int = 1,
               out_dir: Optional[str] = None, timeout: float = 600, gpu_index: int = 0) -> dict:
    """One sd-cli run. Returns phase timings parsed from its log and peak VRAM sampled meanwhile."""
    out_dir = out_dir or tempfile.mkdtemp(prefix="homeplate-sd-")
    out = os.path.join(out_dir, f"probe-{width}x{height}-{steps}.png")
    comps = model.get("companions", {})
    args = [binary, "--diffusion-model", model["path"]]
    flag = {"vae": "--vae", "llm": "--llm", "clip_l": "--clip_l", "t5xxl": "--t5xxl"}
    for role, path in comps.items():
        args += [flag.get(role, f"--{role}"), path]
    args += ["-p", "a red apple on a wooden table, studio photo", "--cfg-scale", str(recipe["defaults"].get("cfg", 1.0)),
             "--steps", str(steps), "-W", str(width), "-H", str(height), "--seed", "42", "-o", out]
    if frames > 1:
        args += ["-M", "vid_gen", "--video-frames", str(frames)]
    args += recipe.get("extra_args", []) + ["-v"]
    flags = 0x08000000 if is_windows() else 0
    try:
        check_argv(args)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    before = nvidia_used_bytes(gpu_index)
    t0 = time.time()
    with VramSampler(gpu_index) as vs:
        try:
            p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, creationflags=flags,
                               encoding="utf-8", errors="replace")
            log, code = (p.stdout or "") + (p.stderr or ""), p.returncode
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"sd-cli did not finish within {timeout:.0f} s"}
    wall = time.time() - t0

    def f(rx: re.Pattern) -> Optional[float]:
        m = rx.findall(log)
        if not m:
            return None
        v = m[-1]
        if isinstance(v, tuple):
            return float(v[0]) / (1000 if v[1] == "ms" else 1)
        return float(v)

    loads = [float(x) for x in SD_LOAD_RE.findall(log)]
    steps_t = []
    for i, n, v, unit in SD_STEP_RE.findall(log):
        sec = float(v) if unit == "s/it" else 1.0 / max(float(v), 1e-9)
        steps_t.append((int(i), sec))
    steady = [sec for i, sec in steps_t if i >= 2]
    compute: dict = {}
    for name, mb in SD_COMPUTE_RE.findall(log):
        compute[name] = max(compute.get(name, 0.0), float(mb))
    pm = SD_PARAMS_RE.findall(log)
    res = {"ok": code == 0 and os.path.exists(out), "wall_seconds": round(wall, 2), "width": width, "height": height,
           "steps": steps, "frames": frames, "load_seconds": round(sum(loads), 2), "load_parts": loads,
           "sampling_seconds": f(SD_SAMPLING_RE), "total_generate_seconds": f(SD_TOTAL_RE), "encode_seconds": f(SD_ENCODE_RE),
           "decode_seconds": f(SD_DECODE_STAGE_RE),
           "step_seconds": round(statistics.median(steady), 4) if steady else (steps_t[-1][1] if steps_t else None),
           "first_step_seconds": steps_t[0][1] if steps_t else None,
           "params_mb": float(pm[-1][0]) if pm else None, "params_vram_mb": float(pm[-1][1]) if pm else None,
           "compute_mb": compute, "vram_before": before, "vram_peak": vs.peak, "output": out if os.path.exists(out) else None}
    if not res["ok"]:
        bad = [l for l in log.splitlines() if re.search(r"error|failed|out of memory", l, re.I)]
        res["error"] = (bad[-1] if bad else log.strip().splitlines()[-1] if log.strip() else f"exit {code}")[:300]
    return res
