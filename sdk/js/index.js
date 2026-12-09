// Home Plate for JavaScript: ask the installed `homeplate` command which local model runs best for a
// task on this machine, and optionally start it. No network calls of its own, no dependencies.
import { spawn } from "node:child_process";

const DEFAULT_TIMEOUT_MS = 15 * 60 * 1000;

function candidates() {
  if (process.env.HOMEPLATE_BIN) return [[process.env.HOMEPLATE_BIN, []]];
  const list = [["homeplate", []]];
  if (process.platform === "win32") list.push(["py", ["-m", "homeplate"]]);
  list.push(["python3", ["-m", "homeplate"]], ["python", ["-m", "homeplate"]]);
  return list;
}

function run(cmd, args, timeoutMs) {
  return new Promise((resolve) => {
    let out = "";
    let err = "";
    let child;
    // .cmd and .bat files need a shell on Windows; arguments are fixed strings built by this module.
    const shell = process.platform === "win32" && /\.(cmd|bat)$/i.test(cmd);
    try {
      child = spawn(shell ? `"${cmd}"` : cmd, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], shell });
    } catch (e) {
      resolve({ code: -1, out, err: String(e), missing: true });
      return;
    }
    const timer = setTimeout(() => child.kill(), timeoutMs);
    child.stdout.on("data", (d) => { out += d; });
    child.stderr.on("data", (d) => { err += d; });
    child.on("error", (e) => { clearTimeout(timer); resolve({ code: -1, out, err: String(e), missing: e.code === "ENOENT" }); });
    child.on("close", (code) => {
      clearTimeout(timer);
      const notFound = shell && code !== 0 && /not recognized|cannot find/i.test(err);
      resolve({ code, out, err, missing: notFound });
    });
  });
}

/** Run a homeplate subcommand with --json and return the parsed result. */
export async function homeplate(args, { timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
  let last;
  for (const [cmd, pre] of candidates()) {
    const r = await run(cmd, [...pre, ...args, "--json"], timeoutMs);
    if (r.missing || (r.code !== 0 && /No module named homeplate/.test(r.err))) {
      last = r;
      continue;
    }
    if (r.code !== 0) throw new Error(`homeplate ${args.join(" ")} failed (${r.code}): ${r.err.trim().slice(-400)}`);
    return JSON.parse(r.out);
  }
  const e = new Error("Home Plate is not installed (see https://homeplate-app.pages.dev/install)");
  e.code = "HOMEPLATE_NOT_FOUND";
  e.detail = last?.err;
  throw e;
}

const STAGE = { scan: "scan", logic: "logic", check: "check", measure: "check" };

/**
 * Rank installed models for a task. mode "logic" only estimates (no model loads, about a second);
 * "check" (default) also runs a short real test of the top candidates.
 */
export async function pickModel({ task = "chat", mode = "check", top = 2, budgetS = 45, timeoutMs } = {}) {
  return homeplate(["pick", "--task", task, "--stop-after", STAGE[mode] || "check", "--top", String(top), "--budget", String(budgetS)], { timeoutMs });
}

async function waitHealthy(base, child, timeoutMs) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    if (child.exitCode !== null) return `server exited with code ${child.exitCode}`;
    try {
      const r = await fetch(`${base}/health`);
      if (r.ok) return null;
    } catch { /* not up yet */ }
    await new Promise((res) => setTimeout(res, 500));
  }
  return "server did not become ready in time";
}

/**
 * The best local model for a task as an OpenAI-compatible endpoint, or { ok: false, reason } so the
 * caller can fall back. Never throws for "nothing suitable" or "Home Plate missing".
 * install: install the best model if nothing installed passes. start: start a llama.cpp server if needed.
 */
export async function ensureModel({ task = "chat", install = false, start = false, port = 0, budgetS = 45, timeoutMs } = {}) {
  const none = (reason, pick = null) => ({ ok: false, reason, baseUrl: null, model: null, pick, stop: async () => {} });
  let res;
  try {
    const args = ["pick", "--task", task, "--budget", String(budgetS)];
    if (install) args.push("--install", "--yes");
    res = await homeplate(args, { timeoutMs });
  } catch (e) {
    return none(e.code === "HOMEPLATE_NOT_FOUND" ? "Home Plate is not installed" : e.message);
  }
  const win = res.winner;
  if (!win) return none("no installed model fits this task on this machine", res);
  const launch = win.launch || {};
  if (!launch.command) {
    return launch.base_url
      ? { ok: true, reason: "served by its runtime", baseUrl: launch.base_url, model: launch.model, pick: win, stop: async () => {} }
      : none("the best model has no server Home Plate can start", win);
  }
  if (!start) {
    return { ok: true, reason: "not started (pass start: true to start it)", baseUrl: launch.base_url, model: launch.model, pick: win,
      command: launch.command, stop: async () => {} };
  }
  const cmd = [...launch.command];
  const p = port || 18000 + Math.floor(Math.random() * 2000);
  cmd[cmd.indexOf("--port") + 1] = String(p);
  const child = spawn(cmd[0], cmd.slice(1), { windowsHide: true, stdio: "ignore" });
  const base = `http://127.0.0.1:${p}`;
  const stop = async () => { if (child.exitCode === null) child.kill(); };
  const err = await waitHealthy(base, child, 10 * 60 * 1000);
  if (err) {
    await stop();
    return none(err, win);
  }
  return { ok: true, reason: "started", baseUrl: `${base}/v1`, model: launch.model, pick: win, stop };
}

export default { homeplate, pickModel, ensureModel };
