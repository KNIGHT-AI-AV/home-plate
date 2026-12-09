// Build a catalog snapshot locally, without the Worker: fetch every source once and write the
// catalog JSON. Used to make the offline seed that ships inside the Python package.
//   AA_API_KEY=... node scripts/build-snapshot.mjs ../src/homeplate/data/catalog.json
// Without AA_API_KEY the snapshot has no benchmark ranks (curated estimates only).
import { readFile, writeFile } from "node:fs/promises";
import { buildCatalog, fetchSource, sourceKeys } from "../src/ingest.js";

const out = process.argv[2];
if (!out) {
  console.error("usage: node scripts/build-snapshot.mjs <out.json>");
  process.exit(2);
}
const curated = JSON.parse(await readFile(new URL("../../catalog/curated.json", import.meta.url), "utf8"));
const env = { AA_API_KEY: process.env.AA_API_KEY || "" };
const keys = sourceKeys(curated).filter((k) => !k.startsWith("aa:") || env.AA_API_KEY);

const sources = {}, meta = {};
const failed = [];
let aaCalls = 0;
const queue = [...keys];
async function worker() {
  while (queue.length) {
    const key = queue.shift();
    try {
      const r = await fetchSource(key, env);
      sources[key] = r.data;
      if (key.startsWith("aa:")) aaCalls += r.calls;
      const f = { aa: "aa_fetched_at", hf: "hf_fetched_at", ollama: "ollama_fetched_at" }[key.split(":")[0]];
      meta[f] = new Date().toISOString();
    } catch (e) {
      if (key.startsWith("aa:")) aaCalls += e.calls || 1;
      failed.push(`${key}: ${String(e.message).slice(0, 120)}`);
    }
  }
}
await Promise.all(Array.from({ length: 6 }, worker));

if (process.env.DUMP_SOURCES) await writeFile(process.env.DUMP_SOURCES, JSON.stringify({ sources, meta }));
const t0 = performance.now();
const cat = buildCatalog(curated, sources, meta);
const ms = performance.now() - t0;
const body = JSON.stringify(cat);
await writeFile(out, JSON.stringify(cat, null, 1) + "\n");
const byTask = {};
for (const m of cat.models) for (const t of m.tasks) byTask[t] = (byTask[t] || 0) + 1;
console.log(JSON.stringify({
  out, sources_ok: Object.keys(sources).length, sources_failed: failed.length, aa_calls: aaCalls,
  models: cat.models.length, dropped: cat.dropped, reference: cat.reference.length,
  with_aa_rank: cat.models.filter((m) => m.quality?.source === "artificial-analysis").length,
  build_ms: Math.round(ms * 10) / 10, bytes: body.length, by_task: byTask,
}, null, 1));
if (failed.length) console.log("failed:\n  " + failed.join("\n  "));
