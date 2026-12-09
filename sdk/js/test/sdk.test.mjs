import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

const PYTHON = process.env.PYTHON || (process.platform === "win32" ? "python" : "python3");

// A fake `homeplate` Python package that records its arguments and prints a canned result, so the
// SDK is tested without models. It is run as `python -m homeplate` through HOMEPLATE_PYTHON.
function fakeHomeplate(json) {
  const dir = mkdtempSync(path.join(tmpdir(), "hp-sdk-"));
  const data = path.join(dir, "out.json");
  const argsFile = path.join(dir, "args.txt");
  writeFileSync(data, JSON.stringify(json));
  mkdirSync(path.join(dir, "homeplate"));
  writeFileSync(path.join(dir, "homeplate", "__init__.py"), "");
  writeFileSync(path.join(dir, "homeplate", "__main__.py"), [
    "import json, sys",
    `with open(${JSON.stringify(argsFile)}, "a", encoding="utf-8") as f:`,
    "    f.write(json.dumps(sys.argv[1:]) + '\\n')",
    `sys.stdout.write(open(${JSON.stringify(data)}, encoding="utf-8").read())`,
  ].join("\n"));
  return { dir, argsFile };
}

const PICK = {
  schema: "homeplate.pick/1", task: "chat", ranked: [], ruled_out: [],
  winner: { model: "ollama:qwen3:4b", name: "qwen3:4b", verdict: "verified", reasons: [], measured: { tps: 125 }, estimated: {},
    launch: { base_url: "http://127.0.0.1:11434/v1", model: "qwen3:4b", how: "Ollama" } },
};

async function withFake(json, fn) {
  const { dir, argsFile } = fakeHomeplate(json);
  const saved = { py: process.env.HOMEPLATE_PYTHON, path: process.env.PYTHONPATH };
  process.env.HOMEPLATE_PYTHON = PYTHON;
  process.env.PYTHONPATH = dir;
  const mod = await import(`../index.js?x=${Math.random()}`);
  const calls = () => (existsSync(argsFile) ? readFileSync(argsFile, "utf8").trim().split("\n").map((l) => JSON.parse(l)) : []);
  try {
    await fn(mod, calls);
  } finally {
    if (saved.py === undefined) delete process.env.HOMEPLATE_PYTHON; else process.env.HOMEPLATE_PYTHON = saved.py;
    if (saved.path === undefined) delete process.env.PYTHONPATH; else process.env.PYTHONPATH = saved.path;
  }
}

test("pickModel passes the task and stage, returns parsed JSON", async () => {
  await withFake(PICK, async ({ pickModel }, calls) => {
    const r = await pickModel({ task: "code", mode: "logic" });
    assert.equal(r.winner.name, "qwen3:4b");
    const args = calls()[0];
    assert.deepEqual(args.slice(0, 5), ["pick", "--task", "code", "--stop-after", "logic"]);
    assert.equal(args.at(-1), "--json");
  });
});

test("ensureModel returns the runtime endpoint for an Ollama pick", async () => {
  await withFake(PICK, async ({ ensureModel }) => {
    const ep = await ensureModel({ task: "chat" });
    assert.equal(ep.ok, true);
    assert.equal(ep.baseUrl, "http://127.0.0.1:11434/v1");
    assert.equal(ep.model, "qwen3:4b");
    await ep.stop();
  });
});

test("ensureModel never throws when nothing fits", async () => {
  await withFake({ ...PICK, winner: null }, async ({ ensureModel }) => {
    const ep = await ensureModel({ task: "agent" });
    assert.equal(ep.ok, false);
    assert.match(ep.reason, /no installed model/);
  });
});

test("ensureModel with install asks the CLI to install without prompting", async () => {
  await withFake(PICK, async ({ ensureModel }, calls) => {
    await ensureModel({ task: "embeddings", install: true });
    const args = calls()[0];
    assert.ok(args.includes("--install") && args.includes("--yes"));
  });
});

test("missing Home Plate gives a clean answer", async () => {
  process.env.HOMEPLATE_BIN = path.join(tmpdir(), "definitely-not-here-homeplate");
  const { ensureModel } = await import(`../index.js?y=${Math.random()}`);
  const ep = await ensureModel({ task: "chat" });
  delete process.env.HOMEPLATE_BIN;
  assert.equal(ep.ok, false);
  assert.equal(ep.reason, "Home Plate is not installed");
});

// ---- security: caller input never reaches a shell --------------------------------------------

test("a task with shell characters is rejected and nothing runs", async () => {
  await withFake(PICK, async ({ pickModel, ensureModel }, calls) => {
    for (const task of ["text&echo PWNED", "chat|calc", "chat\" & calc", "chat;id", "$(id)", "Chat", "", "a".repeat(41)]) {
      await assert.rejects(pickModel({ task }), TypeError, `pickModel accepted ${JSON.stringify(task)}`);
      await assert.rejects(ensureModel({ task }), TypeError, `ensureModel accepted ${JSON.stringify(task)}`);
    }
    await assert.rejects(pickModel({ task: ["chat"] }), TypeError);
    assert.deepEqual(calls(), [], "the CLI was started for a rejected call");
  });
});

test("numbers and modes are checked before anything runs", async () => {
  await withFake(PICK, async ({ pickModel, ensureModel }, calls) => {
    const bad = [{ top: "2&calc" }, { top: 0 }, { top: 2.5 }, { top: 11 }, { top: true }, { budgetS: NaN }, { budgetS: Infinity },
      { budgetS: "45 & calc" }, { budgetS: 1e9 }, { budgetS: null }, { mode: "check&calc" }, { mode: "toString" }, { timeoutMs: -1 }];
    for (const opts of bad) await assert.rejects(pickModel({ task: "chat", ...opts }), TypeError, JSON.stringify(opts));
    for (const opts of [{ port: 70000 }, { port: "80;id" }, { budgetS: "x" }]) {
      await assert.rejects(ensureModel({ task: "chat", ...opts }), TypeError, JSON.stringify(opts));
    }
    assert.deepEqual(calls(), []);
    const r = await pickModel({ task: "chat", top: "3", budgetS: "60" });
    assert.equal(r.winner.name, "qwen3:4b");
    assert.deepEqual(calls()[0].slice(5, 9), ["--top", "3", "--budget", "60"]);
  });
});

test("homeplate() only takes an array of strings", async () => {
  const { homeplate } = await import(`../index.js?z=${Math.random()}`);
  await assert.rejects(homeplate("pick --task chat"), TypeError);
  await assert.rejects(homeplate(["pick", 3]), TypeError);
  await assert.rejects(homeplate(["pick\0x"]), TypeError);
});

test("a .cmd or .bat HOMEPLATE_BIN is refused on Windows, so cmd.exe never parses arguments",
  { skip: process.platform !== "win32" && "Windows only" }, async () => {
    const dir = mkdtempSync(path.join(tmpdir(), "hp-sdk-bat-"));
    const marker = path.join(dir, "ran.txt");
    for (const name of ["homeplate.cmd", "homeplate.BAT"]) {
      const bin = path.join(dir, name);
      writeFileSync(bin, `@echo ran> "${marker}"\r\n`);
      process.env.HOMEPLATE_BIN = bin;
      const { pickModel, ensureModel } = await import(`../index.js?w=${Math.random()}`);
      await assert.rejects(pickModel({ task: "chat" }), (e) => e.code === "HOMEPLATE_UNSAFE_BIN");
      const ep = await ensureModel({ task: "chat" });
      assert.equal(ep.ok, false);
      assert.match(ep.reason, /refusing to run/);
    }
    delete process.env.HOMEPLATE_BIN;
    assert.equal(existsSync(marker), false, "the batch file ran");
  });
