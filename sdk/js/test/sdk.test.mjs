import { test } from "node:test";
import assert from "node:assert/strict";
import { chmodSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

// A fake `homeplate` command that prints a canned pick, so the SDK is tested without models.
function fakeBin(json) {
  const dir = mkdtempSync(path.join(tmpdir(), "hp-sdk-"));
  const data = path.join(dir, "out.json");
  const argsFile = path.join(dir, "args.txt");
  writeFileSync(data, JSON.stringify(json));
  const script = path.join(dir, "fake.mjs");
  writeFileSync(script, [
    'import { readFileSync, appendFileSync } from "node:fs";',
    `appendFileSync(${JSON.stringify(argsFile)}, JSON.stringify(process.argv.slice(2)) + "\\n");`,
    `process.stdout.write(readFileSync(${JSON.stringify(data)}, "utf8"));`,
  ].join("\n"));
  let bin;
  if (process.platform === "win32") {
    bin = path.join(dir, "homeplate.cmd");
    writeFileSync(bin, `@node "${script}" %*\r\n`);
  } else {
    bin = path.join(dir, "homeplate");
    writeFileSync(bin, `#!/bin/sh\nexec node "${script}" "$@"\n`);
    chmodSync(bin, 0o755);
  }
  return { bin, argsFile };
}

const PICK = {
  schema: "homeplate.pick/1", task: "chat", ranked: [], ruled_out: [],
  winner: { model: "ollama:qwen3:4b", name: "qwen3:4b", verdict: "verified", reasons: [], measured: { tps: 125 }, estimated: {},
    launch: { base_url: "http://127.0.0.1:11434/v1", model: "qwen3:4b", how: "Ollama" } },
};

async function withBin(json, fn) {
  const { bin, argsFile } = fakeBin(json);
  process.env.HOMEPLATE_BIN = bin;
  const mod = await import(`../index.js?x=${Math.random()}`);
  try {
    await fn(mod, () => readFileSync(argsFile, "utf8").trim().split("\n").map((l) => JSON.parse(l)));
  } finally {
    delete process.env.HOMEPLATE_BIN;
  }
}

test("pickModel passes the task and stage, returns parsed JSON", async () => {
  await withBin(PICK, async ({ pickModel }, calls) => {
    const r = await pickModel({ task: "code", mode: "logic" });
    assert.equal(r.winner.name, "qwen3:4b");
    const args = calls()[0];
    assert.deepEqual(args.slice(0, 5), ["pick", "--task", "code", "--stop-after", "logic"]);
    assert.equal(args.at(-1), "--json");
  });
});

test("ensureModel returns the runtime endpoint for an Ollama pick", async () => {
  await withBin(PICK, async ({ ensureModel }) => {
    const ep = await ensureModel({ task: "chat" });
    assert.equal(ep.ok, true);
    assert.equal(ep.baseUrl, "http://127.0.0.1:11434/v1");
    assert.equal(ep.model, "qwen3:4b");
    await ep.stop();
  });
});

test("ensureModel never throws when nothing fits", async () => {
  await withBin({ ...PICK, winner: null }, async ({ ensureModel }) => {
    const ep = await ensureModel({ task: "agent" });
    assert.equal(ep.ok, false);
    assert.match(ep.reason, /no installed model/);
  });
});

test("ensureModel with install asks the CLI to install without prompting", async () => {
  await withBin(PICK, async ({ ensureModel }, calls) => {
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
