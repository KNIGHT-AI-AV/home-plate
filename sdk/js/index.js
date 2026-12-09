// Home Plate for JavaScript: ask the installed `homeplate` command which local model runs best for a
// task on this machine, and optionally start it. No network calls of its own, no dependencies.
//
// Security: nothing here ever goes through a shell. Every process starts from an executable path plus
// an argument array, and caller-supplied values are checked before anything runs. Windows runs .cmd
// and .bat files through cmd.exe even when no shell is asked for, so those are refused outright.
import { spawn } from "node:child_process";

const DEFAULT_TIMEOUT_MS = 15 * 60 * 1000;
const BATCH = /\.(cmd|bat)$/i;

function candidates() {
  if (process.env.HOMEPLATE_BIN) return [[process.env.HOMEPLATE_BIN, []]];
  if (process.env.HOMEPLATE_PYTHON) return [[process.env.HOMEPLATE_PYTHON, ["-m", "homeplate"]]];
  // On Windows a bare "homeplate" resolves to homeplate.exe (the launcher uv, pipx and pip create);
  // Node never resolves a bare name to a .cmd file without a shell.
  const list = [["homeplate", []]];
  if (process.platform === "win32") list.push(["py", ["-3", "-m", "homeplate"]]);
  list.push(["python3", ["-m", "homeplate"]], ["python", ["-m", "homeplate"]]);
  return list;
}

function unsafeExecutable(cmd) {
  return process.platform === "win32" && BATCH.test(String(cmd).trim().replace(/["']+$/, ""));
}

function run(cmd, args, timeoutMs) {
  return new Promise((resolve) => {
    if (unsafeExecutable(cmd)) {
      resolve({ code: -1, out: "", err: "", refused: `refusing to run ${cmd}: .cmd and .bat files go through cmd.exe. ` +
        "Point HOMEPLATE_BIN at homeplate.exe, or set HOMEPLATE_PYTHON to a python.exe that has homeplate installed." });
      return;
    }
    let out = "";
    let err = "";
    let child;
    try {
      child = spawn(cmd, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], shell: false });
    } catch (e) {
      resolve({ code: -1, out, err: String(e), missing: e.code === "ENOENT" || e.code === "EINVAL" });
      return;
    }
    const timer = setTimeout(() => child.kill(), timeoutMs);
    child.stdout.on("data", (d) => { out += d; });
    child.stderr.on("data", (d) => { err += d; });
    child.on("error", (e) => { clearTimeout(timer); resolve({ code: -1, out, err: String(e), missing: e.code === "ENOENT" }); });
    child.on("close", (code) => { clearTimeout(timer); resolve({ code, out, err }); });
  });
}

// ---- argument checks at the SDK boundary --------------------------------------------------------
// Task names are lower-case words joined by hyphens ("chat", "speech-to-text"); the CLI then checks
// them against its own task list. Numbers must be finite and inside a sensible range.
const TASK_RE = /^[a-z0-9][a-z0-9-]{0,39}$/;
const STAGE = { scan: "scan", logic: "logic", check: "check", measure: "check" };

function checkTask(task) {
  if (typeof task !== "string" || !TASK_RE.test(task)) {
    throw new TypeError(`invalid task ${JSON.stringify(task)}: use a task name such as "chat", "code" or "speech-to-text"`);
  }
  return task;
}

function checkNumber(name, value, min, max, integer = false) {
  const ok = (typeof value === "number" || (typeof value === "string" && value.trim() !== "")) && Number.isFinite(Number(value));
  const n = ok ? Number(value) : NaN;
  if (!ok || n < min || n > max || (integer && !Number.isInteger(n))) {
    throw new TypeError(`invalid ${name} ${JSON.stringify(value)}: expected ${integer ? "a whole number" : "a number"} from ${min} to ${max}`);
  }
  return n;
}

function checkMode(mode) {
  if (typeof mode !== "string" || !Object.prototype.hasOwnProperty.call(STAGE, mode)) {
    throw new TypeError(`invalid mode ${JSON.stringify(mode)}: use "scan", "logic" or "check"`);
  }
  return STAGE[mode];
}

function checkTimeout(timeoutMs) {
  return timeoutMs === undefined ? DEFAULT_TIMEOUT_MS : checkNumber("timeoutMs", timeoutMs, 1000, 24 * 3600 * 1000);
}

/** Run a homeplate subcommand with --json and return the parsed result. args must be an array of strings. */
export async function homeplate(args, { timeoutMs } = {}) {
  if (!Array.isArray(args) || !args.every((a) => typeof a === "string" && !a.includes("\0"))) {
    throw new TypeError("homeplate(args): args must be an array of strings");
  }
  const limit = checkTimeout(timeoutMs);
  let last;
  for (const [cmd, pre] of candidates()) {
    const r = await run(cmd, [...pre, ...args, "--json"], limit);
    if (r.refused) {
      const e = new Error(r.refused);
      e.code = "HOMEPLATE_UNSAFE_BIN";
      throw e;
    }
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

/**
 * Rank installed models for a task. mode "logic" only estimates (no model loads, about a second);
 * "check" (default) also runs a short real test of the top candidates.
 * Throws TypeError for an invalid task, mode or number, before anything runs.
 */
export async function pickModel({ task = "chat", mode = "check", top = 2, budgetS = 45, timeoutMs } = {}) {
  const args = ["pick", "--task", checkTask(task), "--stop-after", checkMode(mode),
    "--top", String(checkNumber("top", top, 1, 10, true)), "--budget", String(checkNumber("budgetS", budgetS, 5, 3600))];
  return homeplate(args, { timeoutMs: checkTimeout(timeoutMs) });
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
 * caller can fall back. Never throws for "nothing suitable" or "Home Plate missing"; throws TypeError
 * only for invalid arguments, before anything runs.
 * install: install the best model if nothing installed passes. start: start a llama.cpp server if needed.
 */
export async function ensureModel({ task = "chat", install = false, start = false, port = 0, budgetS = 45, timeoutMs } = {}) {
  checkTask(task);
  const budget = checkNumber("budgetS", budgetS, 5, 3600);
  const wantPort = checkNumber("port", port, 0, 65535, true);
  const limit = checkTimeout(timeoutMs);
  const none = (reason, pick = null) => ({ ok: false, reason, baseUrl: null, model: null, pick, stop: async () => {} });
  let res;
  try {
    const args = ["pick", "--task", task, "--budget", String(budget)];
    if (install === true) args.push("--install", "--yes");
    res = await homeplate(args, { timeoutMs: limit });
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
  if (start !== true) {
    return { ok: true, reason: "not started (pass start: true to start it)", baseUrl: launch.base_url, model: launch.model, pick: win,
      command: launch.command, stop: async () => {} };
  }
  const cmd = Array.isArray(launch.command) ? [...launch.command] : [];
  const portAt = cmd.indexOf("--port");
  if (!cmd.length || !cmd.every((x) => typeof x === "string") || portAt < 0 || portAt + 1 >= cmd.length) {
    return none("the launch command from Home Plate was not in the expected form", win);
  }
  if (unsafeExecutable(cmd[0])) return none("refusing to start a .cmd or .bat server", win);
  const p = wantPort || 18000 + Math.floor(Math.random() * 2000);
  cmd[portAt + 1] = String(p);
  let child;
  try {
    child = spawn(cmd[0], cmd.slice(1), { windowsHide: true, stdio: "ignore", shell: false });
  } catch (e) {
    return none(`could not start the server: ${e.message}`, win);
  }
  const started = await new Promise((res) => {
    child.once("error", (e) => res(e));
    child.once("spawn", () => res(null));
  });
  if (started) return none(`could not start the server: ${started.message}`, win);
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
