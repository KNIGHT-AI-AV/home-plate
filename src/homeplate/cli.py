"""homeplate command line."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import webbrowser

from . import __version__
from .util import GB, check_argv, config_path, eprint, load_config, save_config


def _out(args, data, human) -> int:
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2, default=str))
    else:
        print(human(data) if callable(human) else human)
    return 0


def _open_site(args, result) -> None:
    from .report import result_url
    url = result_url(result)
    if getattr(args, "open", False):
        eprint(f"opening {url[:80]}...")
        webbrowser.open(url)
    elif getattr(args, "url", False):
        print(url)


def cmd_scan(args) -> int:
    from .pick import scan
    from .report import format_scan
    s = scan()
    rc = _out(args, s, format_scan)
    if args.open or args.url:
        from .pick import pick
        res = {"tasks": [pick(t, stop_after=2, scan_result=s, downloads=False) for t in ("chat", "agent", "code", "embeddings", "vision",
                                                                                       "text-to-image", "speech-to-text")]}
        res["hardware"] = res["tasks"][0]["hardware"]
        _open_site(args, res)
    return rc


def _stop_after(v: str) -> int:
    return {"scan": 1, "logic": 2, "check": 3, "1": 1, "2": 2, "3": 3}[v]


def cmd_pick(args) -> int:
    from .pick import pick
    from .report import format_pick
    progress = None if args.json else (lambda m: eprint("  " + m))
    res = pick(args.task, stop_after=_stop_after(args.stop_after), top_n=args.top, budget_s=args.budget,
               headroom_gb=args.headroom, progress=progress)
    if args.install and (not res.get("winner") or res["winner"].get("verdict") != "verified"):
        from .install import get
        res["install"] = get(args.task, yes=args.yes)
    rc = _out(args, res, format_pick)
    _open_site(args, res)
    return rc


def cmd_plan(args) -> int:
    args.stop_after = "logic"
    args.install = False
    return cmd_pick(args)


def cmd_measure(args) -> int:
    from .pick import check
    from .report import VERDICT_WORDS
    res = check(args.model, args.task, budget_s=args.budget, headroom_gb=args.headroom)

    def human(p):
        if p.get("verdict") == "not_found":
            return p["reasons"][0]
        m = p.get("measured", {})
        lines = ["", f"{p['name']} for {p['task']}: {VERDICT_WORDS.get(p['verdict'], p['verdict'])}", ""]
        for r in p.get("reasons", []):
            lines.append(f"  - {r}")
        keys = ["engine", "ctx_loaded", "load_seconds", "gpu_bytes_at_ctx", "layers_on_gpu", "max_ctx", "kv_bytes_per_token", "tps",
                "items_per_second", "x_realtime", "wer", "device", "est_seconds_per_image", "est_peak_vram_gb", "probe_seconds"]
        lines.append("")
        for k in keys:
            if m.get(k) is not None:
                v = f"{m[k] / GB:.2f} GB" if k == "gpu_bytes_at_ctx" else m[k]
                lines.append(f"  {k:<22} {v}")
        if p.get("probes"):
            lines.append(f"  {'checks':<22} " + ", ".join(f"{k}={'pass' if v else 'fail' if v is False else 'skipped'}" for k, v in p["probes"].items()))
        if p.get("launch"):
            lines.append(f"\n  use it: {p['launch'].get('base_url')}  ({p['launch'].get('how')})")
        return "\n".join(lines) + "\n"
    return _out(args, res, human)


def cmd_get(args) -> int:
    from .install import get
    res = get(args.task, yes=args.yes, dry_run=args.dry_run, max_bytes=int(args.max_gb * GB) if args.max_gb else None)

    def human(r):
        lines = ["", f"homeplate get --task {r['task']}: {r.get('status')}"]
        for c in r.get("candidates", []):
            lines.append(f"  candidate  {c['name']}  {(c.get('size_bytes') or 0) / GB:.1f} GB via {c['runtime']}, {c.get('license') or 'license ?'}")
        for a in r.get("attempts", []):
            lines.append(f"  attempt    {a['id']}: {a.get('error') or (a.get('install') or {}).get('status')}")
        if r.get("winner"):
            lines.append(f"  installed and checked: {r['winner'].get('name')}")
        for s in r.get("manual_steps", []):
            lines.append(f"  manual     {s}")
        return "\n".join(lines) + "\n"
    rc = _out(args, res, human)
    return 0 if res.get("status") in ("installed_and_verified", "installed", "dry_run", "cancelled") else 1 if rc == 0 else rc


def cmd_validate(args) -> int:
    from .validate import run_validation, table
    kinds = tuple(k.strip() for k in args.kinds.split(","))
    log = (lambda m: None) if args.json else (lambda m: eprint(m))
    res = run_validation(kinds=kinds, only=args.only, headroom_gb=args.headroom, install_task=args.install_task, yes=args.yes, log=log)
    return _out(args, res, lambda r: table(r) + f"\nsaved to {r['saved_to']}\n")


def cmd_serve(args) -> int:
    from .pick import check, find_model, launch_hint, scan
    from .logic import plan_model
    from . import catalog
    if not args.model:
        from .pick import pick
        res = pick(args.task or "chat", downloads=False)
        win = res.get("winner")
        if not win:
            eprint(f"no installed model passed for {res.get('task')}; try: homeplate get --task {res.get('task')}")
            return 1
        hint = win.get("launch")
        eprint(f"picked {win['name']} for {res['task']}")
    else:
        s = scan()
        m = find_model(s, args.model)
        if not m:
            eprint(f"no installed model matches '{args.model}'")
            return 1
        plan = plan_model(m, args.task or "chat", s["hardware"], catalog.load())
        hint = launch_hint(m, plan)
    if not hint or not hint.get("command"):
        print(json.dumps(hint, indent=2) if hint else "this model is served by its own runtime")
        return 0
    cmd = list(hint["command"])
    if args.ctx:
        cmd[cmd.index("-c") + 1] = str(args.ctx)
    if args.port:
        cmd[cmd.index("--port") + 1] = str(args.port)
    eprint(f"base_url {hint.get('base_url')}  model {hint.get('model')}")
    try:
        check_argv(cmd)
    except ValueError as e:
        eprint(str(e))
        return 1
    eprint("running: " + " ".join(cmd))
    return subprocess.call(cmd)


def cmd_catalog(args) -> int:
    from . import catalog
    if args.action == "update":
        return _out(args, catalog.update(), lambda r: f"catalog: {r.get('status')} ({r.get('models')} models){' - ' + r['error'] if r.get('error') else ''}")
    if args.action == "search":
        hits = catalog.search(" ".join(args.query))
        return _out(args, hits, lambda h: "\n".join(f"{e['id']:<40} {', '.join(e.get('tasks', []))}  {e.get('license') or ''}" for e in h) or "no match")
    if args.action == "task":
        hits = sorted(catalog.for_task(args.query[0]), key=lambda e: -((e.get("quality") or {}).get("score") or 0))
        return _out(args, hits, lambda h: "\n".join(f"{e['id']:<40} score {(e.get('quality') or {}).get('score')}  {e.get('license') or ''}" for e in h) or "none")
    c = catalog.load()
    return _out(args, {k: v for k, v in c.items() if k != "models"} | {"models": len(c.get("models", []))},
                lambda r: f"catalog from {r.get('_origin')}, generated {r.get('generated_at')}, {r['models']} models, url {catalog.catalog_url()}")


def cmd_config(args) -> int:
    cfg = load_config()
    if args.action == "set":
        key, value = args.args[0], " ".join(args.args[1:])
        try:
            cfg[key] = json.loads(value)
        except ValueError:
            cfg[key] = value
        save_config(cfg)
    elif args.action == "add-dir":
        dirs = cfg.get("model_dirs", [])
        for d in args.args:
            d = os.path.abspath(d)
            if d not in dirs:
                dirs.append(d)
        cfg["model_dirs"] = dirs
        save_config(cfg)
    elif args.action == "unset":
        for k in args.args:
            cfg.pop(k, None)
        save_config(cfg)
    return _out(args, cfg, lambda c: f"{config_path()}\n{json.dumps(c, indent=2)}")


def cmd_verify(args) -> int:
    from .provenance import sha256_file, verify_against_hf, verify_ollama_blob
    if args.repo:
        res = verify_against_hf(args.target, args.repo, args.path or os.path.basename(args.target), args.revision)
    elif args.digest:
        res = verify_ollama_blob(args.target, args.digest)
    else:
        from .pick import find_model, scan
        m = find_model(scan(), args.target)
        if m and m.get("digest") and m.get("path"):
            res = verify_ollama_blob(m["path"], m["digest"])
            res["model"] = m["name"]
        elif os.path.isfile(args.target):
            res = {"ok": None, "local_sha256": sha256_file(args.target), "reason": "no source given: pass --repo and --path to compare"}
        else:
            res = {"ok": None, "reason": "not found"}
    rc = _out(args, res, lambda r: f"{'MATCH' if r.get('ok') else 'MISMATCH' if r.get('ok') is False else 'UNVERIFIED'}: {json.dumps(r, indent=2)}")
    return 0 if res.get("ok") else 1


def cmd_tasks(args) -> int:
    from .report import tasks_table
    from .tasks import TASKS
    return _out(args, TASKS, lambda _: tasks_table())


def cmd_mcp(args) -> int:
    from .mcp_server import serve
    serve()
    return 0


def cmd_self_update(args) -> int:
    from .selfupdate import self_update
    res = self_update(dry_run=args.dry_run)
    return _out(args, res, lambda r: r.get("message", json.dumps(r)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="homeplate", description="Find the local AI model that runs best on this machine, measured here.")
    p.add_argument("--version", action="version", version=f"homeplate {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="command")

    def common(sp, open_flags=False):
        sp.add_argument("--json", action="store_true", help="machine-readable output")
        if open_flags:
            sp.add_argument("--open", action="store_true", help="open the results on the website (results travel in the URL fragment, never to a server)")
            sp.add_argument("--url", action="store_true", help="print the results link instead of opening it")

    def tuning(sp):
        sp.add_argument("--budget", type=float, default=45.0, help="seconds per model for the quick check (default 45)")
        sp.add_argument("--headroom", type=float, default=1.0, help="GB of GPU memory to leave free (default 1.0)")

    for name in ("scan", "detect"):
        sp = sub.add_parser(name, help="what this machine has: hardware, runtimes, models (no model is loaded)")
        common(sp, True)
        sp.set_defaults(fn=cmd_scan)

    sp = sub.add_parser("pick", help="best installed model for a task: scan, then fit logic, then a quick real check")
    sp.add_argument("--task", "-t", default="chat")
    sp.add_argument("--stop-after", default="check", choices=["scan", "logic", "check"], help="stop after this stage")
    sp.add_argument("--top", type=int, default=2, help="how many candidates get the quick check (default 2)")
    sp.add_argument("--install", action="store_true", help="if nothing installed passes, install the best model for the task")
    sp.add_argument("--yes", "-y", action="store_true", help="do not ask before downloading")
    tuning(sp)
    common(sp, True)
    sp.set_defaults(fn=cmd_pick)

    sp = sub.add_parser("plan", help="like pick, but estimates only (no model is loaded)")
    sp.add_argument("--task", "-t", default="chat")
    sp.add_argument("--top", type=int, default=2)
    tuning(sp)
    common(sp, True)
    sp.set_defaults(fn=cmd_plan, yes=False)

    sp = sub.add_parser("measure", help="quick real check of one installed model")
    sp.add_argument("model")
    sp.add_argument("--task", "-t")
    tuning(sp)
    common(sp)
    sp.set_defaults(fn=cmd_measure)

    sp = sub.add_parser("get", help="install the best open model for a task, verified by hash, then check it")
    sp.add_argument("--task", "-t", required=True)
    sp.add_argument("--yes", "-y", action="store_true")
    sp.add_argument("--dry-run", action="store_true", help="show what would be installed")
    sp.add_argument("--max-gb", type=float, help="only consider downloads up to this size")
    common(sp)
    sp.set_defaults(fn=cmd_get)

    sp = sub.add_parser("validate", help="compare the quick check with a full measurement on this machine")
    sp.add_argument("--kinds", default="text,image,stt", help="comma list of text, image, stt")
    sp.add_argument("--only", nargs="*", help="only models whose name contains one of these")
    sp.add_argument("--install-task", help="also test the install path for this task")
    sp.add_argument("--yes", "-y", action="store_true")
    sp.add_argument("--headroom", type=float, default=1.0)
    common(sp)
    sp.set_defaults(fn=cmd_validate)

    sp = sub.add_parser("serve", help="start an OpenAI-compatible server for an installed model (default: the pick for --task)")
    sp.add_argument("model", nargs="?", help="installed model name or path (omit to use the pick for --task)")
    sp.add_argument("--task", "-t")
    sp.add_argument("--ctx", type=int)
    sp.add_argument("--port", type=int)
    sp.set_defaults(fn=cmd_serve)

    sp = sub.add_parser("catalog", help="the model catalog (update, search, task)")
    sp.add_argument("action", nargs="?", default="info", choices=["info", "update", "search", "task"])
    sp.add_argument("query", nargs="*")
    common(sp)
    sp.set_defaults(fn=cmd_catalog)

    sp = sub.add_parser("config", help="show or change settings")
    sp.add_argument("action", nargs="?", default="show", choices=["show", "set", "unset", "add-dir"])
    sp.add_argument("args", nargs="*")
    common(sp)
    sp.set_defaults(fn=cmd_config)

    sp = sub.add_parser("verify", help="check a model file against its published sha256")
    sp.add_argument("target", help="a file path, or an installed model name")
    sp.add_argument("--repo", help="Hugging Face repo, for example Qwen/Qwen3-8B-GGUF")
    sp.add_argument("--path", help="file path inside the repo (default: the file name)")
    sp.add_argument("--revision", default="main")
    sp.add_argument("--digest", help="expected sha256 (for example an Ollama layer digest)")
    common(sp)
    sp.set_defaults(fn=cmd_verify)

    sp = sub.add_parser("tasks", help="list task types")
    common(sp)
    sp.set_defaults(fn=cmd_tasks)

    sp = sub.add_parser("mcp", help="run the MCP server on stdio (for coding agents)")
    sp.set_defaults(fn=cmd_mcp)

    sp = sub.add_parser("self-update", help="update homeplate itself")
    sp.add_argument("--dry-run", action="store_true")
    common(sp)
    sp.set_defaults(fn=cmd_self_update)
    return p


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass
    p = build_parser()
    args = p.parse_args(argv)
    if not getattr(args, "fn", None):
        p.print_help()
        return 0
    try:
        return args.fn(args) or 0
    except KeyboardInterrupt:
        eprint("stopped")
        return 130
    except KeyError as e:
        eprint(f"unknown value: {e}. Run 'homeplate tasks' for task names.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
