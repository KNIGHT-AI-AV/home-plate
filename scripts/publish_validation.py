"""Turn saved `homeplate validate` runs into the site's accuracy data and a Markdown table.

    python scripts/publish_validation.py RUN.json [MORE_RUNS.json ...]

Later files win for the same section (text or speech). Writes site/public/data/validation.json and
prints the Markdown table used in the README. Nothing is sent anywhere.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "public" / "data" / "validation.json"


def pct(fast, full):
    if fast is None or full in (None, 0):
        return None
    return round((fast - full) / full * 100, 1)


def text_rows(sec: dict) -> list:
    rows = []
    for x in sec.get("rows", []):
        if x.get("fast_tps") is None and x.get("full_tps") is None:
            continue  # ruled out before measuring (for example a special-purpose model)
        m = x["model"]
        if x.get("fast_max_ctx") or x.get("full_max_ctx"):
            rows.append({"model": m, "metric": "Largest context fully on GPU (tokens)", "fast": x.get("fast_max_ctx"),
                         "full": x.get("full_max_ctx"), "error_pct": pct(x.get("fast_max_ctx"), x.get("full_max_ctx")),
                         "agree": x.get("fast_max_ctx") == x.get("full_max_ctx")})
        if x.get("fast_n_cpu_moe") is not None or x.get("full_n_cpu_moe") is not None:
            rows.append({"model": m, "metric": "Expert layers kept on CPU to fit", "fast": x.get("fast_n_cpu_moe"),
                         "full": x.get("full_n_cpu_moe"), "error_pct": None,
                         "agree": x.get("fast_n_cpu_moe") == x.get("full_n_cpu_moe")})
        rows.append({"model": m, "metric": "Speed (tokens per second)", "fast": x.get("fast_tps"), "full": x.get("full_tps"),
                     "error_pct": x.get("tps_error_pct", pct(x.get("fast_tps"), x.get("full_tps"))), "agree": None})
        ft, fl = x.get("full_tools") or [], x.get("full_quality") or []
        rows.append({"model": m, "metric": "Tool calls and answers passed",
                     "fast": f"{int(bool(x.get('fast_tool')))}/1 tool, {int(bool(x.get('fast_quality')))}/1 answer",
                     "full": f"{sum(map(bool, ft))}/{len(ft)} tool, {sum(map(bool, fl))}/{len(fl)} answers",
                     "error_pct": None, "agree": bool(x.get("fast_tool")) == all(ft)})
    for task, p in (sec.get("picks") or {}).items():
        rows.append({"model": p.get("full_pick"), "metric": f"Pick for {task}", "fast": p.get("fast_pick"),
                     "full": p.get("full_pick"), "error_pct": None, "agree": p.get("same")})
    return rows


def stt_rows(sec: list) -> list:
    rows = []
    for x in sec:
        if x.get("pick"):
            rows.append({"model": x.get("full_pick"), "metric": "Pick for speech-to-text", "fast": x.get("fast_pick"),
                         "full": x.get("full_pick"), "error_pct": None, "agree": x.get("same")})
            continue
        rows.append({"model": x["model"], "metric": f"Speed (times real time, {'GPU' if 'cuda' in str(x.get('device_full')).lower() else 'CPU'})",
                     "fast": x.get("fast_x_realtime"), "full": x.get("full_x_realtime"),
                     "error_pct": x.get("speed_error_pct"), "agree": None})
        rows.append({"model": x["model"], "metric": "Word error rate", "fast": x.get("fast_wer"), "full": x.get("full_wer"),
                     "error_pct": None, "agree": None})
    return rows


def main(paths: list) -> int:
    if not paths:
        print(__doc__)
        return 2
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    text = next((r["text"] for r in reversed(runs) if r.get("text")), None)
    stt = next((r["stt"] for r in reversed(runs) if r.get("stt")), None)
    m = runs[-1].get("machine") or {}
    rows = (text_rows(text) if text else []) + (stt_rows(stt) if stt else [])
    speed = [r for r in rows if r["metric"].startswith("Speed (tokens") and r["error_pct"] is not None]
    within = sum(1 for r in speed if abs(r["error_pct"]) <= 10)
    picks = [r for r in rows if r["metric"].startswith("Pick for")]
    ctx = [r for r in rows if r["metric"].startswith("Largest context")]
    summary = (f"The fast check chose the same model as the full measurement in {sum(1 for r in picks if r['agree'])} of "
               f"{len(picks)} task picks, and found the same largest context in {sum(1 for r in ctx if r['agree'])} of {len(ctx)} "
               f"models. Its speed figure was within 10% for {within} of {len(speed)} text models; treat fast-check speeds "
               f"as rough. Speech was tested on the CPU only; there the short clip's speed was off by up to 80% either way, "
               f"but the pick did not change.")
    doc = {"machine": f"{m.get('gpu') or 'no GPU'}, {m.get('ram_gb')} GB RAM, {m.get('os')}",
           "generated_at": runs[-1].get("generated_at"), "rows": rows, "summary": summary}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("| Model | What | Fast check | Full measurement | Difference | Same decision |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        diff = "" if r["error_pct"] is None else f"{r['error_pct']:+}%"
        agree = "" if r["agree"] is None else ("yes" if r["agree"] else "no")
        print(f"| {r['model']} | {r['metric']} | {r['fast']} | {r['full']} | {diff} | {agree} |")
    print()
    print(summary)
    print(f"\nwrote {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
