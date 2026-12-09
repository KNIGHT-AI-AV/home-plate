import assert from "node:assert/strict";
import { test } from "node:test";
import worker, { runStep } from "../src/index.js";
import { CURATED, fakeD1, fakeUpstream, req } from "./helpers.mjs";

const FREE_PLAN = { subrequests: 50, queries: 50 };

// Run cron steps until a snapshot is published, checking free-plan limits on every step.
async function fillAndPublish(env, up, clock) {
  const steps = [];
  for (let i = 0; i < 20; i += 1) {
    const before = { q: env.DB.stats.queries, c: up.state.calls.length };
    const r = await runStep(env, { fetchImpl: up.fetchImpl, now: clock });
    const used = { queries: env.DB.stats.queries - before.q, subrequests: up.state.calls.length - before.c };
    assert.ok(used.subrequests <= FREE_PLAN.subrequests, `step ${i} made ${used.subrequests} subrequests`);
    assert.ok(used.queries <= FREE_PLAN.queries, `step ${i} made ${used.queries} D1 queries`);
    steps.push({ ...r, ...used });
    if (r.published) return steps;
  }
  throw new Error("never published");
}

function clockFrom(iso) {
  let t = Date.parse(iso);
  return () => new Date((t += 1000)).toISOString();
}

async function setup() {
  const env = { DB: fakeD1(), AA_API_KEY: "test-key", ADMIN_TOKEN: "admin-secret" };
  const up = fakeUpstream();
  const steps = await fillAndPublish(env, up, clockFrom("2026-12-08T00:00:00Z"));
  return { env, up, steps };
}

const call = (env, path, init) => worker.fetch(req(path, init), env);

test("cron steps fill every source within free-plan limits, then publish", async () => {
  const { env, steps } = await setup();
  assert.ok(steps.length >= 3, "filling takes several steps");
  assert.ok(steps.slice(0, -1).every((s) => s.fetched > 0 && s.published === null));
  const counts = await env.DB.prepare("SELECT COUNT(*) AS n, SUM(ok) AS ok FROM sources").first();
  assert.equal(counts.n, counts.ok);
  // Artificial Analysis rows are stored as derived ranks only.
  const aa = await env.DB.prepare("SELECT data FROM sources WHERE key = 'aa:llm'").first();
  for (const raw of ["41.7", "52.9", "73.4", "33.1"]) assert.ok(!aa.data.includes(raw), `raw AA value ${raw} stored`);
});

test("GET /v1/catalog serves the snapshot with an ETag and honours If-None-Match", async () => {
  const { env } = await setup();
  const r = await call(env, "/v1/catalog");
  assert.equal(r.status, 200);
  assert.equal(r.headers.get("access-control-allow-origin"), "*");
  const etag = r.headers.get("etag");
  assert.match(etag, /^"[0-9a-f]{32}"$/);
  const cat = await r.json();
  assert.equal(cat.schema, 1);
  assert.ok(cat.models.length > 40);
  assert.ok(cat.models.every((m) => m.tasks.length && m.artifacts.length));
  assert.match(cat.sources.artificial_analysis.attribution, /Artificial Analysis/);
  const q35 = cat.models.find((m) => m.id === "qwen3.5-9b");
  assert.equal(q35.benchmarks.source, "artificial-analysis");
  assert.equal(q35.benchmarks.matched, "Qwen3.5 9B", "the 40B row must not match the 9B model");
  assert.ok(q35.quality.per_task.chat > 0);
  assert.ok(cat.reference.some((x) => x.name === "Closed Frontier X"));
  const zi = cat.models.find((m) => m.id === "z-image-turbo");
  assert.equal(zi.artifacts[0].runtime, "sdcpp");
  assert.equal(zi.artifacts[0].files.length, 3);
  assert.ok(zi.artifacts[0].files.every((f) => /^[0-9a-f]{64}$/.test(f.sha256)));

  const again = await call(env, "/v1/catalog", { headers: { "if-none-match": etag } });
  assert.equal(again.status, 304);
  const head = await call(env, "/v1/catalog", { method: "HEAD" });
  assert.equal(head.status, 200);
  assert.equal(await head.text(), "");
});

test("model, task and change endpoints", async () => {
  const { env, up } = await setup();
  let r = await call(env, "/v1/models/qwen3.5-9b");
  assert.equal(r.status, 200);
  assert.equal((await r.json()).name, "Qwen3.5 9B");
  r = await call(env, "/v1/models/qwen3.5:9b");
  assert.equal((await r.json()).id, "qwen3.5-9b", "aliases resolve");
  assert.equal((await call(env, "/v1/models/nope")).status, 404);

  r = await call(env, "/v1/tasks/chat");
  const chat = await r.json();
  assert.equal(chat.task, "chat");
  const scores = chat.models.map((m) => m.quality?.per_task?.chat ?? m.quality?.score ?? 0);
  assert.deepEqual(scores, [...scores].sort((a, b) => b - a));
  assert.equal((await call(env, "/v1/tasks/time-travel")).status, 404);

  r = await call(env, "/v1/changes?since=2020-01-01T00:00:00Z");
  const first = await r.json();
  assert.ok(first.changes.length > 40 && first.changes.every((c) => c.kind === "added"));
  assert.equal((await call(env, "/v1/changes?since=yesterday")).status, 400);

  // A new upstream revision changes every file hash: after the sources go stale and refresh,
  // a second snapshot lists the models as changed.
  up.state.revision = "r2";
  const later = clockFrom("2026-12-09T06:00:00Z");
  await fillAndPublish(env, up, later);
  r = await call(env, "/v1/changes?since=2026-12-08T12:00:00Z");
  const second = await r.json();
  assert.ok(second.changes.length > 0 && second.changes.every((c) => c.kind === "changed"));
  assert.ok(second.changes.some((c) => c.model_id === "qwen3.5-9b" && c.fields.includes("artifacts")));
});

test("health, CORS, admin and method handling", async () => {
  const { env } = await setup();
  const h = await (await call(env, "/v1/health")).json();
  assert.equal(h.ok, true);
  assert.equal(h.sources.total, h.sources.ok);
  const opt = await call(env, "/v1/catalog", { method: "OPTIONS" });
  assert.equal(opt.status, 204);
  assert.match(opt.headers.get("access-control-allow-methods"), /GET/);
  assert.equal((await call(env, "/v1/catalog", { method: "POST" })).status, 405);
  assert.equal((await call(env, "/admin/run", { method: "POST" })).status, 404);
  assert.equal((await call(env, "/admin/run", { method: "POST", headers: { authorization: "Bearer wrong" } })).status, 404);
  const ok = await call(env, "/admin/run", { method: "POST", headers: { authorization: "Bearer admin-secret" } });
  assert.equal(ok.status, 200);
  assert.equal((await call(env, "/nowhere")).status, 404);
  const index = await (await call(env, "/")).json();
  assert.match(index.privacy, /never sends your hardware/);
});

test("before the first snapshot the catalog answers 503", async () => {
  const env = { DB: fakeD1() };
  const r = await call(env, "/v1/catalog");
  assert.equal(r.status, 503);
  assert.ok(r.headers.get("retry-after"));
});

test("an Artificial Analysis rate limit stops the run and keeps earlier data", async () => {
  const { env, up } = await setup();
  const before = await env.DB.prepare("SELECT data FROM sources WHERE key = 'aa:llm'").first();
  up.state.aa429 = true;
  const r = await runStep(env, { fetchImpl: up.fetchImpl, now: clockFrom("2026-12-09T06:00:00Z") });
  assert.ok(r.failed >= 1 && r.errors.some((e) => e.includes("rate limited")));
  const after = await env.DB.prepare("SELECT ok, data FROM sources WHERE key = 'aa:llm'").first();
  assert.equal(after.ok, 0);
  assert.equal(after.data, before.data, "last good data is kept");
  const cat = await (await call(env, "/v1/catalog")).json();
  assert.ok(cat.models.length > 40, "the catalog keeps serving");
});

test("without an Artificial Analysis key the catalog still builds from curated estimates", async () => {
  const env = { DB: fakeD1() };
  const up = fakeUpstream();
  await fillAndPublish(env, up, clockFrom("2026-12-08T00:00:00Z"));
  assert.ok(!up.state.calls.some((u) => u.includes("artificialanalysis.ai")));
  const cat = await (await call(env, "/v1/catalog")).json();
  assert.ok(cat.models.every((m) => m.quality.source === "curated estimate" && m.benchmarks === null));
  assert.equal(cat.sources.artificial_analysis.ok, false);
  assert.equal(cat.models.length, CURATED.models.length);
});
