import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { deflateRawSync, inflateRawSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import path from "node:path";

import { TIERS, decodeFragment, estimateFromBrowser, fitFor, rankForTier, tierById, tierFromScan, usableGB, verdictColor } from "../public/js/tiers.js";
import { classify } from "../public/js/bench.js";
import { onRequest } from "../functions/v1/[[path]].js";

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (p) => readFileSync(path.join(here, p), "utf8");
const catalog = JSON.parse(read("../../src/homeplate/data/catalog.json"));
const pyFixture = JSON.parse(read("fixtures/py-verdicts.json"));
const thisPc = JSON.parse(read("fixtures/this-pc.json"));
const inflate = async (bytes) => inflateRawSync(Buffer.from(bytes)).toString("utf8");

test("this PC's real scan maps to the 24 GB tier", () => {
  assert.equal(tierFromScan(thisPc.hw).id, "gpu24");
});

test("results link made by the Python client decodes in the site code", async () => {
  const data = await decodeFragment(thisPc.fragment, inflate);
  assert.equal(data.v, 1);
  assert.equal(data.hw.gpu, "NVIDIA GeForce RTX 3090");
  const [task, name, verdict, ctx, speed, measured] = data.r[0];
  assert.deepEqual([task, name, verdict, ctx, speed, measured], ["agent", "Qwen3-4B-Instruct-2507-Q8_0.gguf", "verified", 89088, 85.7, 1]);
  assert.equal(verdictColor(data.r[1][2]), "red");
  assert.equal(tierFromScan(data.hw).id, "gpu24");
});

test("results link round trip and rejection of foreign data", async () => {
  const b64 = (obj) => deflateRawSync(Buffer.from(JSON.stringify(obj))).toString("base64").replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  const ok = await decodeFragment(b64({ v: 1, hw: {}, r: [] }), inflate);
  assert.deepEqual(ok.r, []);
  await assert.rejects(decodeFragment(b64({ hello: "world" }), inflate));
});

test("site tier verdicts match the Python client for every tier and task", () => {
  assert.equal(pyFixture.catalog_generated_at, catalog.generated_at, "regenerate fixtures with site/tests/gen_py_fixture.py");
  const colorOf = { fits: "green", fits_offload: "yellow" };
  let compared = 0;
  for (const tier of TIERS) {
    for (const [task, pyRows] of Object.entries(pyFixture.tiers[tier.id])) {
      const js = rankForTier(catalog, task, tier)
        .filter((r) => r.fit.color === "green" || r.fit.color === "yellow")
        .map((r) => [r.entry.id, r.fit.color, r.fit.artifact.size_bytes]);
      const py = pyRows.map(([id, verdict, size]) => [id, colorOf[verdict], size]);
      assert.deepEqual(js, py, `${tier.id} / ${task}`);
      compared += js.length;
    }
  }
  assert.ok(compared > 100, `only ${compared} verdicts compared`);
});

test("estimates agree with what was measured on this PC", () => {
  const gpu24 = tierById("gpu24");
  const q = catalog.models.find((m) => m.id === "qwen3-4b-instruct-2507");
  assert.equal(fitFor(q, gpu24).color, "green", "Qwen3-4B ran fully on this 24 GB GPU");
  const big = catalog.models.find((m) => m.id === "qwen3.8-27b");
  assert.equal(fitFor(big, tierById("gpu8")).color === "green", false, "a 27B model does not fit 8 GB");
  assert.equal(fitFor(big, tierById("cpu16")).color === "green", false);
});

test("usable memory rules match the client's tier rules", () => {
  assert.equal(usableGB(tierById("gpu24")), 23);
  assert.equal(usableGB(tierById("cpu16")), 0);
  assert.ok(Math.abs(usableGB(tierById("mac16")) - (16 * 0.67 - 1)) < 1e-9);
  assert.ok(Math.abs(usableGB(tierById("mac64")) - (64 * 0.75 - 1)) < 1e-9);
});

test("manual-only models are grey, never claimed to fit", () => {
  const manual = catalog.models.filter((m) => m.artifacts.every((a) => a.runtime === "manual"));
  assert.ok(manual.length > 0);
  for (const m of manual) assert.equal(fitFor(m, tierById("gpu24")).color, "grey", m.id);
});

test("browser estimate is cautious", () => {
  assert.equal(estimateFromBrowser({ webgpu: true, gpuVendor: "apple", platform: "macOS", architecture: "arm" }).tier.kind, "apple");
  assert.equal(estimateFromBrowser({ webgpu: false, platform: "Windows" }).tier.id, "cpu16");
  const nv = estimateFromBrowser({ webgpu: true, gpuVendor: "nvidia", gpuDescription: "ampere", platform: "Windows" });
  assert.equal(nv.tier.id, "gpu8", "unknown GPU memory starts at the smallest GPU tier");
  assert.match(nv.notes.join(" "), /do not report its memory/);
  assert.equal(estimateFromBrowser({ webgpu: true, gpuVendor: "intel", platform: "Windows" }).tier.id, "cpu16");
});

test("benchmark classes", () => {
  assert.equal(classify(3961), "high-end graphics card"); // measured on this PC's RTX 3090, 2026-12-09
  assert.equal(classify(1599), "mid-range graphics card or a fast Apple chip"); // what the old shader read there
  assert.equal(classify(400), "entry graphics or integrated GPU");
  assert.equal(classify(100), "low-power graphics");
});

test("catalog proxy forwards only GET/HEAD and no visitor headers", async () => {
  let seen;
  const env = { CATALOG: { fetch: async (req) => { seen = req; return new Response("{}", { status: 200, headers: { etag: "\"x\"", "content-type": "application/json", "set-cookie": "a=b" } }); } } };
  const req = new Request("https://site.example/v1/catalog", { headers: { cookie: "secret=1", "if-none-match": "\"y\"", "cf-connecting-ip": "203.0.113.9" } });
  const r = await onRequest({ request: req, env });
  assert.equal(r.status, 200);
  assert.equal(r.headers.get("etag"), "\"x\"");
  assert.equal(r.headers.get("set-cookie"), null);
  assert.equal(seen.headers.get("cookie"), null);
  assert.equal(seen.headers.get("cf-connecting-ip"), null);
  assert.equal(seen.headers.get("if-none-match"), "\"y\"");
  assert.equal(new URL(seen.url).pathname, "/v1/catalog");
  assert.equal((await onRequest({ request: new Request("https://s/v1/catalog", { method: "POST" }), env })).status, 405);
  assert.equal((await onRequest({ request: new Request("https://s/v1/catalog"), env: {} })).status, 503);
});

test("pages: privacy footer, no trackers, no outside scripts, no internal names", () => {
  const dir = path.join(here, "../public");
  const files = readdirSync(dir, { recursive: true }).filter((f) => /\.(html|js|css|txt)$/.test(f));
  assert.ok(files.length >= 10);
  for (const f of files) {
    const s = readFileSync(path.join(dir, f), "utf8");
    assert.doesNotMatch(s, /gtag|googletagmanager|google-analytics|plausible|posthog|segment\.com|mixpanel|hotjar|clarity\.ms|umami/i, f);
    assert.doesNotMatch(s, /mayowa|knight|copper mile|workers\.dev/i, f);
    if (f.endsWith(".html")) {
      assert.match(s, /no analytics, no cookies and no trackers/, f);
      assert.match(s, /Benchmark ranks derived from <a href="https:\/\/artificialanalysis\.ai">Artificial Analysis<\/a>/, f);
      for (const m of s.matchAll(/<script[^>]*src="([^"]+)"/g)) assert.ok(m[1].startsWith("/"), `${f} loads ${m[1]}`);
    }
  }
});

test("buttons: reduced motion, no dependencies, text for every state, 44 px targets", () => {
  const pub = path.join(here, "../public");
  const css = readFileSync(path.join(pub, "css/site.css"), "utf8");
  const rm = css.slice(css.indexOf("@media (prefers-reduced-motion: reduce)"));
  assert.ok(rm.length > 0, "reduced-motion block exists");
  assert.match(rm, /animation: none !important/);
  assert.match(rm, /transition: none !important/);
  // Retro brand (2026-12-09): motion is stepped like a 12 fps broadcast, never eased.
  assert.match(css, /\.switch \.knob[^}]*transition: transform [0-9.]+s steps\(\d+/, "switch knob uses stepped motion");
  for (const sel of ["\.chip", "button\.ghost", "select"]) assert.match(css, new RegExp(`${sel} \{[^}]*min-height: 44px`), sel);
  const js = readFileSync(path.join(pub, "js/buttons.js"), "utf8");
  assert.doesNotMatch(js, /^import /m, "buttons.js has no imports");
  assert.equal(js.match(/innerHTML/g).length, 1, "innerHTML only for fixed icons");
  const html = readFileSync(path.join(pub, "index.html"), "utf8");
  assert.match(html, /id="copy-status" aria-live="polite"/);
  assert.match(html, /id="bench-out" aria-live="polite"/);
  assert.match(html, />Check my machine</);
});

test("buttons: a gray button carries its reason and loses it when enabled", async () => {
  globalThis.window = globalThis.window || {};
  const { explainDisabled } = await import("../public/js/buttons.js");
  const attrs = new Map();
  const btn = { setAttribute: (k, v) => attrs.set(k, v), removeAttribute: (k) => attrs.delete(k) };
  const cls = new Set(["hidden"]);
  const reason = { id: "r1", textContent: "", classList: { add: (c) => cls.add(c), remove: (c) => cls.delete(c) } };
  explainDisabled(btn, reason, "Pick a task type first");
  assert.equal(attrs.get("aria-disabled"), "true");
  assert.equal(attrs.get("aria-describedby"), "r1");
  assert.equal(reason.textContent, "Pick a task type first");
  assert.ok(!cls.has("hidden"));
  explainDisabled(btn, reason, null);
  assert.ok(!attrs.has("aria-disabled"));
  assert.ok(cls.has("hidden"));
});

test("download page lists only real checksum lines, installers first", async () => {
  const { parseSums, describe } = await import("../public/js/download.js");
  const h = "a".repeat(64);
  const text = ["<html>", `${h}  homeplate.pyz`, `${h}  install.sh`, `${h} *homeplate-0.1.0-py3-none-any.whl`, "not a line", `${h}  ../evil`].join("\n");
  assert.deepEqual(parseSums(text).map((r) => r[1]), ["install.sh", "homeplate-0.1.0-py3-none-any.whl", "homeplate.pyz"]);
  assert.deepEqual(parseSums("<!doctype html><title>Home Plate</title>"), []);
  assert.match(describe("homeplate-0.1.0-py3-none-any.whl"), /Python package/);
  assert.equal(describe("SHA256SUMS"), "");
});
