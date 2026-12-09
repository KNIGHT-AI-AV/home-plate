"""Human-readable output and the compact result link for the website."""
from __future__ import annotations

import base64
import json
import zlib

from .tasks import TASKS
from .util import GB, config_value

SITE_URL = "https://homeplate-app.pages.dev"

VERDICT_WORDS = {
    "verified": "runs well (measured)", "fits": "should run (estimate)", "fits_offload": "runs, partly in system RAM",
    "fits_partial": "runs slowly (split CPU/GPU)", "cpu_only": "runs on CPU only", "ruled_out": "won't run well",
    "failed_probe": "loaded but failed a check", "failed_to_load": "failed to load", "not_runnable": "no runtime for it",
    "experimental": "experimental", "unknown": "unknown",
}


def _gb(n) -> str:
    return f"{n / GB:.1f} GB" if n else "?"


def format_scan(s: dict) -> str:
    hw = s["hardware"]
    lines = ["", "Home Plate scan", ""]
    lines.append(f"  OS     {hw['os']['system']} {hw['os']['release']} ({hw['os']['machine']})")
    lines.append(f"  CPU    {hw['cpu']['name']} ({hw['cpu']['logical_cores']} threads)")
    r = hw["ram"]
    lines.append(f"  RAM    {_gb(r.get('total_bytes'))} total, {_gb(r.get('available_bytes'))} available now")
    for g in hw["gpus"]:
        free = f", {_gb(g.get('vram_free_bytes'))} free now" if g.get("vram_free_bytes") is not None else ""
        lines.append(f"  GPU    {g['name']}: {_gb(g.get('vram_total_bytes'))}{free} [{g.get('memory_source')}]")
    if not hw["gpus"]:
        lines.append("  GPU    none usable (CPU only)")
    for n in hw.get("notes", []):
        lines.append(f"  note   {n}")
    lines += ["", "Runtimes"]
    for rt in s["runtimes"]:
        state = "running" if rt.get("running") else "installed" if rt.get("installed") else "not found"
        ver = f" {rt['version']}" if rt.get("version") else ""
        lines.append(f"  {rt['name']:<30} {state}{ver}, {len(rt['models'])} model(s)")
        for m in rt["models"]:
            flag = "" if m.get("status") in ("ok", None) else f"  [{m['status']}: {'; '.join(m.get('problems', []))[:90]}]"
            lines.append(f"      {m.get('name')}  ({_gb(m.get('size_bytes'))}){flag}")
        for n in rt.get("notes", []):
            lines.append(f"      note: {n}")
    lines.append(f"\n  scanned in {s.get('seconds')} s; no model was loaded\n")
    return "\n".join(lines)


def format_pick(r: dict) -> str:
    hw = r["hardware"]
    lines = ["", f"Home Plate pick: {r['task_label']} ({r['task']})", ""]
    lines.append(f"  machine  {hw.get('gpu') or 'CPU only'}, {hw['vram_usable_gb']} GB usable: {hw['vram_why']}")
    lines.append(f"  stages   {' > '.join({1: 'scan', 2: 'logic', 3: 'fast check'}[s] for s in r['stages_run'])}")
    w = r.get("winner")
    lines.append("")
    if w:
        lines.append(f"  PICK     {w['name']}  [{VERDICT_WORDS.get(w['verdict'], w['verdict'])}]")
        for why in w.get("reasons", []):
            lines.append(f"           - {why}")
        launch = w.get("launch")
        if launch:
            lines.append(f"  use it   {launch.get('base_url')}  model={launch.get('model')}")
            if launch.get("command"):
                lines.append("           " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in launch["command"]))
    else:
        lines.append("  PICK     nothing installed fits this task yet")
    others = [p for p in r.get("ranked", []) if not w or p["model"] != w["model"]]
    if others:
        lines += ["", "  Also considered"]
        for p in others[:6]:
            meas = p.get("measured", {})
            tps = f", {meas['tps']} tok/s measured" if meas.get("tps") else (f", ~{p['estimated'].get('tps')} tok/s est." if p.get("estimated", {}).get("tps") else "")
            lines.append(f"    {p['name']}: {VERDICT_WORDS.get(p['verdict'], p['verdict'])}{tps}")
    if r.get("ruled_out"):
        lines += ["", "  Ruled out (no test needed)"]
        for p in r["ruled_out"][:8]:
            lines.append(f"    {p['name']}: {(p.get('reasons') or ['?'])[0]}")
    if r.get("downloads"):
        lines += ["", "  Could install (estimates)"]
        for d in r["downloads"]:
            a = d["artifact"]
            lines.append(f"    {d['name']}  {(a.get('size_bytes') or 0) / GB:.1f} GB, {d.get('license') or 'license ?'}, "
                         f"{VERDICT_WORDS.get(d['verdict'], d['verdict'])}")
        lines.append(f"    install the best one:  homeplate get --task {r['task']}")
    lines.append(f"\n  done in {r.get('seconds')} s\n")
    return "\n".join(lines)


def compact(r: dict) -> dict:
    """The smallest result the website needs to draw a verdict. No paths, no serials, no user names."""
    hw = r.get("hardware", {})
    out = {"v": 1, "hw": {"gpu": hw.get("gpu"), "vram": hw.get("vram_total_gb"), "usable": hw.get("vram_usable_gb"),
                          "ram": hw.get("ram_gb"), "os": hw.get("os")}, "r": []}
    for task_res in r.get("tasks", [r]):
        task = task_res.get("task")
        for p in (task_res.get("ranked") or [])[:5]:
            m = p.get("measured", {})
            out["r"].append([task, (p.get("name") or "")[:60], p.get("verdict"), m.get("max_ctx") or p.get("estimated", {}).get("max_ctx"),
                             m.get("tps") or m.get("x_realtime") or m.get("est_seconds_per_image"),
                             1 if m else 0, (p.get("reasons") or [""])[0][:120]])
        for p in (task_res.get("ruled_out") or [])[:5]:
            out["r"].append([task, (p.get("name") or "")[:60], "ruled_out", None, None, 0, (p.get("reasons") or [""])[0][:120]])
    return out


def fragment(r: dict) -> str:
    raw = json.dumps(compact(r), separators=(",", ":")).encode()
    comp = zlib.compressobj(9, zlib.DEFLATED, -15)
    data = comp.compress(raw) + comp.flush()
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def result_url(r: dict) -> str:
    base = config_value("site_url", "HOMEPLATE_SITE_URL", SITE_URL).rstrip("/")
    return f"{base}/#r={fragment(r)}"


def decode_fragment(frag: str) -> dict:
    pad = "=" * (-len(frag) % 4)
    data = base64.urlsafe_b64decode(frag + pad)
    return json.loads(zlib.decompress(data, -15).decode())


def tasks_table() -> str:
    lines, group = [], None
    for k, t in TASKS.items():
        if t["group"] != group:
            group = t["group"]
            lines.append(f"\n{group}")
        lines.append(f"  {k:<16} {t['label']}")
    return "\n".join(lines) + "\n"
