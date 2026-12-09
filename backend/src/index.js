// Home Plate catalog service.
//
// A cron job refreshes sources in small batches; once every source is fresh, a later run builds
// and publishes a new catalog snapshot if anything changed. Fetching and publishing happen in
// separate runs so each invocation stays inside the free-plan limits (50 subrequests, 50 D1
// queries, a few ms of CPU). Read-only endpoints serve the latest snapshot.
//
// Privacy: every public endpoint is a plain GET. No accounts, cookies or identifiers; nothing about
// the caller is stored.
import curatedDefault from "../../catalog/curated.json" with { type: "json" };
import { TASKS, buildCatalog, diffCatalogs, fetchSource, sha256Hex, sourceKeys } from "./ingest.js";

const HOUR = 3600 * 1000;
export const MAX_AGE = { hf: 20 * HOUR, ollama: 20 * HOUR, aa: 22 * HOUR };
export const RETRY_FAILED_AFTER = { hf: 2 * HOUR, ollama: 2 * HOUR, aa: 8 * HOUR };
export const AA_PAGE_RESERVE = 8;  // budget reserved for one paginated AA board
const FETCH_BUDGET = 25;          // outbound requests per run (free plan allows 50)
const KEEP_SNAPSHOTS = 60;

const CORS = { "access-control-allow-origin": "*" };
const JSON_HEADERS = { "content-type": "application/json; charset=utf-8", "x-content-type-options": "nosniff", ...CORS };

function json(data, status = 200, extra = {}) {
  return new Response(JSON.stringify(data), { status, headers: { ...JSON_HEADERS, ...extra } });
}

// Constant-time comparison of the admin bearer token (hash both sides so lengths match).
async function sameSecret(given, expected) {
  if (!given || !expected) return false;
  const enc = new TextEncoder();
  const [a, b] = await Promise.all([crypto.subtle.digest("SHA-256", enc.encode(given)), crypto.subtle.digest("SHA-256", enc.encode(expected))]);
  const x = new Uint8Array(a), y = new Uint8Array(b);
  let diff = 0;
  for (let i = 0; i < x.length; i += 1) diff |= x[i] ^ y[i];
  return diff === 0;
}

// Keys that are missing or older than their max age, oldest first.
export function staleKeys(allKeys, rows, now = Date.now()) {
  const byKey = new Map(rows.map((r) => [r.key, r]));
  const out = [];
  for (const key of allKeys) {
    const kind = key.split(":")[0];
    const r = byKey.get(key);
    if (!r) { out.push({ key, age: Infinity }); continue; }
    const age = now - Date.parse(r.fetched_at);
    if (age >= (r.ok ? MAX_AGE[kind] : RETRY_FAILED_AFTER[kind])) out.push({ key, age });
  }
  return out.sort((a, b) => b.age - a.age).map((x) => x.key);
}

async function latestSnapshot(db, withBody = true) {
  return db.prepare(`SELECT id, generated_at, etag, n_models${withBody ? ", body" : ""} FROM snapshots ORDER BY id DESC LIMIT 1`).first();
}

// One cron step: fetch what is stale, or publish when everything is fresh and something changed.
export async function runStep(env, { fetchImpl = fetch, now = () => new Date().toISOString(), budget = FETCH_BUDGET, curated = curatedDefault } = {}) {
  const db = env.DB;
  const keys = sourceKeys(curated).filter((k) => !k.startsWith("aa:") || env.AA_API_KEY);
  const rows = (await db.prepare("SELECT key, fetched_at, ok FROM sources").all()).results || [];
  const todo = staleKeys(keys, rows, Date.parse(now()));
  const result = { fetched: 0, failed: 0, calls: 0, aa_calls: 0, stale: todo.length, published: null, errors: [] };

  if (todo.length) {
    const stmts = [];
    for (const key of todo) {
      const isAA = key.startsWith("aa:");
      if (result.calls + (isAA ? AA_PAGE_RESERVE : 1) > budget) continue;
      let r = null, err = null;
      try { r = await fetchSource(key, env, fetchImpl); } catch (e) { err = e; }
      const calls = r ? r.calls : (err.calls || 1);
      result.calls += calls;
      if (isAA) result.aa_calls += calls;
      if (r) {
        result.fetched += 1;
        stmts.push(db.prepare("INSERT INTO sources (key, fetched_at, ok, error, data) VALUES (?1, ?2, 1, NULL, ?3) " +
          "ON CONFLICT(key) DO UPDATE SET fetched_at = ?2, ok = 1, error = NULL, data = ?3").bind(key, now(), JSON.stringify(r.data)));
      } else {
        result.failed += 1;
        const msg = String(err.message || err).slice(0, 200);
        result.errors.push(`${key}: ${msg}`);
        // A failed refresh keeps the last good data; only the status changes.
        stmts.push(db.prepare("INSERT INTO sources (key, fetched_at, ok, error, data) VALUES (?1, ?2, 0, ?3, NULL) " +
          "ON CONFLICT(key) DO UPDATE SET fetched_at = ?2, ok = 0, error = ?3").bind(key, now(), msg));
        if (err.retryAfter) break; // rate limited: stop this run
      }
    }
    stmts.push(db.prepare("INSERT INTO runs (at, fetched, failed, aa_calls, snapshot_id, note) VALUES (?1, ?2, ?3, ?4, NULL, ?5)")
      .bind(now(), result.fetched, result.failed, result.aa_calls, result.errors.slice(0, 6).join(" | ") || null));
    await db.batch(stmts);
    return result;
  }

  // Everything is fresh: publish if the newest source is newer than the latest snapshot.
  const newest = await db.prepare("SELECT MAX(fetched_at) AS t FROM sources WHERE data IS NOT NULL").first();
  const snap = await latestSnapshot(db, false);
  if (!newest?.t || (snap && snap.generated_at >= newest.t)) return result;
  result.published = await publish(env, now(), curated);
  await db.prepare("INSERT INTO runs (at, fetched, failed, aa_calls, snapshot_id, note) VALUES (?1, 0, 0, 0, ?2, ?3)")
    .bind(now(), result.published, result.published ? "published" : "unchanged").run();
  return result;
}

export async function publish(env, nowIso, curated = curatedDefault) {
  const db = env.DB;
  const rows = (await db.prepare("SELECT key, fetched_at, data FROM sources WHERE data IS NOT NULL").all()).results || [];
  const sources = {}, meta = {};
  const field = { aa: "aa_fetched_at", hf: "hf_fetched_at", ollama: "ollama_fetched_at" };
  for (const r of rows) {
    sources[r.key] = JSON.parse(r.data);
    const f = field[r.key.split(":")[0]];
    if (!meta[f] || r.fetched_at > meta[f]) meta[f] = r.fetched_at;
  }
  const cat = buildCatalog(curated, sources, meta, nowIso);
  const { generated_at, ...stable } = cat;
  const etag = `"${(await sha256Hex(JSON.stringify(stable))).slice(0, 32)}"`;
  const prev = await latestSnapshot(db);
  if (prev && prev.etag === etag) {
    await db.prepare("UPDATE snapshots SET generated_at = ?1 WHERE id = ?2").bind(nowIso, prev.id).run();
    return null;
  }
  const changes = diffCatalogs(prev ? JSON.parse(prev.body) : null, cat);
  const res = await db.prepare("INSERT INTO snapshots (generated_at, etag, n_models, body, changes) VALUES (?1, ?2, ?3, ?4, ?5)")
    .bind(cat.generated_at, etag, cat.models.length, JSON.stringify(cat), JSON.stringify(changes)).run();
  await db.prepare("DELETE FROM snapshots WHERE id <= (SELECT id FROM snapshots ORDER BY id DESC LIMIT 1 OFFSET ?1)").bind(KEEP_SNAPSHOTS).run();
  return res.meta?.last_row_id ?? null;
}

const INDEX = {
  name: "Home Plate catalog",
  endpoints: ["/v1/catalog", "/v1/models/:id", "/v1/tasks/:task", "/v1/changes?since=ISO-8601", "/v1/health"],
  privacy: "Read-only. No accounts, cookies or identifiers. The Home Plate client downloads this catalog and decides on your own machine; it never sends your hardware, models or identity here.",
  attribution: "Benchmark ranks derived from Artificial Analysis (https://artificialanalysis.ai). Files, sizes, hashes and licenses from Hugging Face and the Ollama library.",
};

async function handle(request, env) {
  const url = new URL(request.url);
  const path = url.pathname.replace(/\/+$/, "") || "/";
  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: { ...CORS, "access-control-allow-methods": "GET, HEAD, OPTIONS",
      "access-control-allow-headers": "if-none-match", "access-control-expose-headers": "etag", "access-control-max-age": "86400" } });
  }
  if (path === "/admin/run" && request.method === "POST") {
    const auth = request.headers.get("authorization") || "";
    if (!(await sameSecret(auth.startsWith("Bearer ") ? auth.slice(7) : "", env.ADMIN_TOKEN))) return json({ error: "not found" }, 404);
    return json(await runStep(env), 200, { "cache-control": "no-store" });
  }
  if (request.method !== "GET" && request.method !== "HEAD") return json({ error: "method not allowed" }, 405, { allow: "GET, HEAD, OPTIONS" });

  if (path === "/" || path === "/v1") return json(INDEX, 200, { "cache-control": "public, max-age=3600" });

  if (path === "/v1/catalog") {
    const snap = await latestSnapshot(env.DB);
    if (!snap) return json({ error: "catalog not built yet" }, 503, { "retry-after": "900" });
    const headers = { ...CORS, etag: snap.etag, "cache-control": "public, max-age=900", "access-control-expose-headers": "etag",
      "last-modified": new Date(snap.generated_at).toUTCString() };
    const inm = request.headers.get("if-none-match");
    if (inm && inm.split(",").map((s) => s.trim().replace(/^W\//, "")).includes(snap.etag)) return new Response(null, { status: 304, headers });
    return new Response(request.method === "HEAD" ? null : snap.body, { headers: { ...JSON_HEADERS, ...headers } });
  }

  let m = path.match(/^\/v1\/models\/([^/]+)$/);
  if (m) {
    const snap = await latestSnapshot(env.DB);
    if (!snap) return json({ error: "catalog not built yet" }, 503);
    const id = decodeURIComponent(m[1]).toLowerCase();
    const model = JSON.parse(snap.body).models.find((x) => x.id === id || (x.aliases || []).some((a) => a.toLowerCase() === id));
    return model ? json(model, 200, { "cache-control": "public, max-age=900" }) : json({ error: "no such model" }, 404);
  }

  m = path.match(/^\/v1\/tasks\/([^/]+)$/);
  if (m) {
    const task = decodeURIComponent(m[1]);
    if (!TASKS[task]) return json({ error: "unknown task", tasks: Object.keys(TASKS) }, 404);
    const snap = await latestSnapshot(env.DB);
    if (!snap) return json({ error: "catalog not built yet" }, 503);
    const cat = JSON.parse(snap.body);
    const q = (x) => x.quality?.per_task?.[task] ?? x.quality?.score ?? 0;
    const models = cat.models.filter((x) => x.tasks.includes(task)).sort((a, b) => q(b) - q(a));
    return json({ task, label: TASKS[task].label, generated_at: cat.generated_at, sources: cat.sources, models }, 200, { "cache-control": "public, max-age=900" });
  }

  if (path === "/v1/changes") {
    const since = url.searchParams.get("since") || "1970-01-01T00:00:00Z";
    if (Number.isNaN(Date.parse(since))) return json({ error: "since must be an ISO-8601 time" }, 400);
    const rows = (await env.DB.prepare("SELECT id, generated_at, changes FROM snapshots WHERE generated_at > ?1 ORDER BY id ASC LIMIT 60")
      .bind(new Date(since).toISOString()).all()).results || [];
    const changes = rows.flatMap((r) => JSON.parse(r.changes || "[]").map((c) => ({ at: r.generated_at, snapshot: r.id, ...c })));
    return json({ since, changes }, 200, { "cache-control": "public, max-age=300" });
  }

  if (path === "/v1/health") {
    const run = await env.DB.prepare("SELECT at, fetched, failed, snapshot_id, note FROM runs ORDER BY id DESC LIMIT 1").first();
    const snap = await latestSnapshot(env.DB, false);
    const counts = await env.DB.prepare("SELECT COUNT(*) AS total, SUM(ok) AS ok, MIN(fetched_at) AS oldest FROM sources").first();
    return json({ ok: !!snap, latest_snapshot: snap, last_run: run, sources: counts }, 200, { "cache-control": "no-store" });
  }
  return json({ error: "not found" }, 404);
}

export default {
  async fetch(request, env) {
    try {
      return await handle(request, env);
    } catch (e) {
      return json({ error: "internal error" }, 500);
    }
  },
  async scheduled(event, env, ctx) {
    ctx.waitUntil(runStep(env));
  },
};
