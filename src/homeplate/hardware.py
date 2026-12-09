"""Stage 1 (scan), hardware half: OS, CPU, RAM, GPUs and their real, currently free memory.

Rules learned the hard way:
- A GPU driver binary that exists is not a working GPU. nvidia-smi must run cleanly.
- Total VRAM is not usable VRAM. Other apps (browsers, editors, the desktop) hold some of it,
  so every decision uses the free figure read right now, minus a safety headroom.
- On Windows, WMI's AdapterRAM caps at 4 GB. The display class registry key holds the real size.
- Apple silicon shares RAM with the GPU; Metal can use only part of it by default.
"""
from __future__ import annotations

import ctypes
import os
import platform
import re
from typing import Optional

from .util import GB, MB, is_mac, is_windows, run, which

# Approximate memory bandwidth (GB/s) for speed estimates in stage 2. Estimates only;
# stage 3 replaces them with measured tokens per second.
GPU_BANDWIDTH_GBS = [
    (r"rtx\s*5090", 1792), (r"rtx\s*5080", 960), (r"rtx\s*5070\s*ti", 896), (r"rtx\s*5070", 672),
    (r"rtx\s*5060\s*ti", 448), (r"rtx\s*5060", 448),
    (r"rtx\s*4090", 1008), (r"rtx\s*4080", 717), (r"rtx\s*4070\s*ti\s*super", 672), (r"rtx\s*4070\s*ti", 504),
    (r"rtx\s*4070\s*super", 504), (r"rtx\s*4070", 504), (r"rtx\s*4060\s*ti", 288), (r"rtx\s*4060", 272),
    (r"rtx\s*3090\s*ti", 1008), (r"rtx\s*3090", 936), (r"rtx\s*3080\s*ti", 912), (r"rtx\s*3080", 760),
    (r"rtx\s*3070\s*ti", 608), (r"rtx\s*3070", 448), (r"rtx\s*3060\s*ti", 448), (r"rtx\s*3060", 360),
    (r"rtx\s*3050", 224), (r"rtx\s*2080\s*ti", 616), (r"rtx\s*2080", 448), (r"rtx\s*2070", 448),
    (r"rtx\s*2060", 336), (r"gtx\s*1080\s*ti", 484), (r"gtx\s*1080", 320), (r"gtx\s*1070", 256),
    (r"gtx\s*1660", 192), (r"a100", 1555), (r"h100", 2039), (r"l40", 864), (r"a6000", 768), (r"a5000", 768),
    (r"a4000", 448), (r"rx\s*7900\s*xtx", 960), (r"rx\s*7900", 800), (r"rx\s*7800", 624), (r"rx\s*7600", 288),
    (r"rx\s*6900", 512), (r"rx\s*6800", 512), (r"rx\s*6700", 384),
    (r"m1\s*ultra", 800), (r"m1\s*max", 400), (r"m1\s*pro", 200), (r"\bm1\b", 68),
    (r"m2\s*ultra", 800), (r"m2\s*max", 400), (r"m2\s*pro", 200), (r"\bm2\b", 100),
    (r"m3\s*ultra", 819), (r"m3\s*max", 400), (r"m3\s*pro", 150), (r"\bm3\b", 100),
    (r"m4\s*max", 546), (r"m4\s*pro", 273), (r"\bm4\b", 120),
]


def bandwidth_for(name: str) -> Optional[int]:
    n = (name or "").lower()
    for pat, bw in GPU_BANDWIDTH_GBS:
        if re.search(pat, n):
            return bw
    return None


def _cpu_name() -> str:
    if is_windows():
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    elif is_mac():
        code, out, _ = run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if code == 0 and out.strip():
            return out.strip()
    else:
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _physical_cores() -> Optional[int]:
    if is_mac():
        code, out, _ = run(["sysctl", "-n", "hw.physicalcpu"])
        return int(out) if code == 0 and out.strip().isdigit() else None
    if not is_windows():
        try:
            cores = set()
            phys = core = None
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("physical id"):
                        phys = line.split(":")[1].strip()
                    elif line.startswith("core id"):
                        core = line.split(":")[1].strip()
                        cores.add((phys, core))
            return len(cores) or None
        except OSError:
            return None
    return None


def ram() -> dict:
    """Total and currently available system RAM in bytes."""
    total = avail = None
    if is_windows():
        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMSTAT()
        m.dwLength = ctypes.sizeof(MEMSTAT)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            total, avail = m.ullTotalPhys, m.ullAvailPhys
    elif is_mac():
        code, out, _ = run(["sysctl", "-n", "hw.memsize"])
        if code == 0 and out.strip().isdigit():
            total = int(out)
        code, out, _ = run(["vm_stat"])
        if code == 0:
            page = 16384
            mp = re.search(r"page size of (\d+)", out)
            if mp:
                page = int(mp.group(1))
            pages = 0
            for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
                mk = re.search(key + r":\s+(\d+)", out)
                if mk:
                    pages += int(mk.group(1))
            avail = pages * page if pages else None
    else:
        try:
            info = {}
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k] = int(v.strip().split()[0]) * 1024
            total, avail = info.get("MemTotal"), info.get("MemAvailable")
        except (OSError, ValueError):
            pass
    return {"total_bytes": total, "available_bytes": avail}


def nvidia_gpus() -> tuple:
    """GPUs from nvidia-smi. Returns (gpus, note). A failing nvidia-smi means no usable NVIDIA GPU."""
    exe = which(["nvidia-smi"], ["C:/Windows/System32", "/usr/bin", "/usr/local/bin"])
    if not exe:
        return [], None
    code, out, err = run([exe, "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version,compute_cap",
                          "--format=csv,noheader,nounits"], timeout=15)
    if code != 0:
        return [], f"nvidia-smi is installed but failed ({(err or out).strip()[:120]}); treating NVIDIA GPU as unusable"
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        def mib(x: str) -> Optional[int]:
            try:
                return int(float(x)) * MB
            except ValueError:
                return None
        gpus.append({
            "index": int(parts[0]) if parts[0].isdigit() else len(gpus),
            "vendor": "nvidia", "name": parts[1], "backend": "cuda",
            "vram_total_bytes": mib(parts[2]), "vram_used_bytes": mib(parts[3]),
            "vram_free_bytes": mib(parts[4]), "driver": parts[5],
            "compute_capability": parts[6] if len(parts) > 6 else None,
            "memory_source": "nvidia-smi (measured now)",
            "bandwidth_gbs": bandwidth_for(parts[1]),
        })
    return gpus, None


def nvidia_used_bytes(index: int = 0) -> Optional[int]:
    """Current VRAM in use on one NVIDIA GPU, for before/after load deltas and peak polling."""
    exe = which(["nvidia-smi"], ["C:/Windows/System32"])
    if not exe:
        return None
    code, out, _ = run([exe, f"--id={index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=10)
    try:
        return int(float(out.strip().splitlines()[0])) * MB if code == 0 else None
    except (ValueError, IndexError):
        return None


def _windows_display_adapters() -> list:
    """Non-NVIDIA adapters on Windows with their real VRAM from the display class registry key."""
    out = []
    try:
        import winreg
        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base)
        i = 0
        while True:
            try:
                sub = winreg.EnumKey(root, i)
            except OSError:
                break
            i += 1
            if not sub.isdigit():
                continue
            try:
                k = winreg.OpenKey(root, sub)
                name = str(winreg.QueryValueEx(k, "DriverDesc")[0])
            except OSError:
                continue
            size = None
            for val in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                try:
                    raw = winreg.QueryValueEx(k, val)[0]
                    size = int.from_bytes(raw, "little") if isinstance(raw, (bytes, bytearray)) else int(raw)
                    break
                except OSError:
                    continue
            low = name.lower()
            if "nvidia" in low or "microsoft basic" in low or "remote" in low or "virtual" in low:
                continue
            vendor = "amd" if ("amd" in low or "radeon" in low) else "intel" if "intel" in low else "other"
            out.append({"index": len(out), "vendor": vendor, "name": name,
                        "backend": "vulkan/directml", "vram_total_bytes": size, "vram_free_bytes": None,
                        "memory_source": "registry (total only; free memory not readable)",
                        "integrated": vendor == "intel" and (size or 0) < 2 * GB,
                        "bandwidth_gbs": bandwidth_for(name)})
    except Exception:  # registry layout differs on some builds; scanning must never crash
        return out
    return out


def _apple_gpu(total_ram: Optional[int]) -> list:
    if not (is_mac() and platform.machine() == "arm64"):
        return []
    chip = _cpu_name()
    limit = None
    code, out, _ = run(["sysctl", "-n", "iogpu.wired_limit_mb"])
    if code == 0 and out.strip().isdigit() and int(out.strip()) > 0:
        limit = int(out.strip()) * MB
    if limit is None and total_ram:
        # macOS lets Metal wire roughly 2/3 of RAM on small machines and about 3/4 on large ones.
        limit = int(total_ram * (0.75 if total_ram >= 36 * GB else 0.66))
    return [{"index": 0, "vendor": "apple", "name": chip, "backend": "metal", "unified_memory": True,
             "vram_total_bytes": limit, "vram_free_bytes": None,
             "memory_source": "estimated Metal working-set limit of unified memory",
             "bandwidth_gbs": bandwidth_for(chip)}]


def _amd_linux() -> list:
    exe = which(["rocm-smi"])
    if not exe:
        return []
    code, out, _ = run([exe, "--showmeminfo", "vram", "--csv"], timeout=10)
    gpus = []
    if code == 0:
        for line in out.splitlines()[1:]:
            parts = line.split(",")
            if len(parts) >= 3 and parts[1].strip().isdigit():
                total, used = int(parts[1]), int(parts[2])
                gpus.append({"index": len(gpus), "vendor": "amd", "name": "AMD GPU (ROCm)", "backend": "rocm",
                             "vram_total_bytes": total, "vram_used_bytes": used, "vram_free_bytes": total - used,
                             "memory_source": "rocm-smi (measured now)", "bandwidth_gbs": None})
    return gpus


def scan_hardware() -> dict:
    mem = ram()
    gpus, note = nvidia_gpus()
    notes = [note] if note else []
    if not gpus:
        gpus = _apple_gpu(mem["total_bytes"]) or _amd_linux()
    if is_windows():
        others = _windows_display_adapters()
        if not gpus:
            gpus = others
        else:
            for o in others:
                o["index"] = len(gpus)
                gpus.append(o)
    cpu = {"name": _cpu_name(), "logical_cores": os.cpu_count(), "physical_cores": _physical_cores(),
           "arch": platform.machine()}
    os_info = {"system": platform.system(), "release": platform.release(), "version": platform.version(),
               "machine": platform.machine()}
    return {"os": os_info, "cpu": cpu, "ram": mem, "gpus": gpus, "notes": notes}


def primary_gpu(hw: dict) -> Optional[dict]:
    """The GPU models should go on: the CUDA/Metal/ROCm one with the most usable memory."""
    best = None
    for g in hw.get("gpus", []):
        if g.get("backend") not in ("cuda", "metal", "rocm"):
            continue
        cap = g.get("vram_free_bytes") or g.get("vram_total_bytes") or 0
        if best is None or cap > (best.get("vram_free_bytes") or best.get("vram_total_bytes") or 0):
            best = g
    return best


def usable_vram(hw: dict, headroom_bytes: int) -> tuple:
    """(usable bytes, explanation). Uses free memory right now, not the label on the box."""
    g = primary_gpu(hw)
    if not g:
        return 0, "no usable GPU found (CPU only)"
    if g.get("vram_free_bytes") is not None:
        free = g["vram_free_bytes"]
        why = (f"{free / GB:.1f} GB free of {g['vram_total_bytes'] / GB:.1f} GB on {g['name']} right now "
               f"(other apps hold {(g['vram_total_bytes'] - free) / GB:.1f} GB), minus {headroom_bytes / GB:.1f} GB headroom")
        return max(0, free - headroom_bytes), why
    total = g.get("vram_total_bytes") or 0
    return max(0, total - headroom_bytes), f"{total / GB:.1f} GB estimated on {g['name']} minus headroom"
