// Test helpers: an in-memory D1 stand-in on node:sqlite, and a synthetic upstream (Hugging Face,
// Ollama registry, Artificial Analysis). No network, no real benchmark data.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";

export const SCHEMA = readFileSync(new URL("../schema.sql", import.meta.url), "utf8");
export const CURATED = JSON.parse(readFileSync(new URL("../../catalog/curated.json", import.meta.url), "utf8"));

export function fakeD1() {
  const db = new DatabaseSync(":memory:");
  db.exec(SCHEMA);
  const stats = { queries: 0 };
  const stmt = (sql, params = []) => ({
    bind: (...p) => stmt(sql, p),
    all: async () => { stats.queries += 1; return { results: db.prepare(sql).all(...params).map((r) => ({ ...r })) }; },
    first: async () => { stats.queries += 1; const r = db.prepare(sql).get(...params); return r ? { ...r } : null; },
    run: async () => { stats.queries += 1; const r = db.prepare(sql).run(...params); return { meta: { last_row_id: Number(r.lastInsertRowid), changes: r.changes } }; },
  });
  return {
    prepare: (sql) => stmt(sql),
    batch: async (stmts) => {
      db.exec("BEGIN");
      try {
        const out = [];
        for (const s of stmts) out.push(await s.run());
        db.exec("COMMIT");
        return out;
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    },
    stats, raw: db,
  };
}

const sha = (s) => createHash("sha256").update(s).digest("hex");

function jsonResponse(body, status = 200, headers = {}) {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", ...headers } });
}

// Files every curated entry names explicitly, per repo, so synthetic repos contain them.
function explicitFiles(curated) {
  const byRepo = {};
  const add = (repo, file) => { (byRepo[repo] ||= new Set()).add(file); };
  for (const m of curated.models) {
    for (const s of m.sources || []) {
      if (s.repo && s.file) add(s.repo, s.file);
      for (const f of s.files || []) if (f.file) add(f.repo, f.file);
    }
  }
  return byRepo;
}

// Synthetic upstream. `state.revision` lets a test change every HF file hash at once;
// `state.aa429` makes Artificial Analysis rate-limit; `state.fail` is a set of URL substrings to 500.
export function fakeUpstream(curated = CURATED) {
  const explicit = explicitFiles(curated);
  const state = { revision: "r1", aa429: false, fail: new Set(), calls: [] };
  const AA_LLM = [
    { name: "Qwen3.5 9B", slug: "qwen3-5-9b", model_creator: { name: "Alibaba" }, evaluations: { artificial_analysis_intelligence_index: 41.7, artificial_analysis_coding_index: 33.1 } },
    { name: "Qwen3.5 40B", slug: "qwen3-5-40b", model_creator: { name: "Alibaba" }, evaluations: { artificial_analysis_intelligence_index: 52.9, artificial_analysis_coding_index: 47.3 } },
    { name: "Qwen3.5 4B", slug: "qwen3-5-4b", model_creator: { name: "Alibaba" }, evaluations: { artificial_analysis_intelligence_index: 31.3, artificial_analysis_coding_index: 21.9 } },
    { name: "gpt-oss-20B (high)", slug: "gpt-oss-20b", model_creator: { name: "OpenAI" }, evaluations: { artificial_analysis_intelligence_index: 44.6, artificial_analysis_coding_index: 39.8 } },
    { name: "Closed Frontier X", slug: "closed-frontier-x", model_creator: { name: "Example Lab" }, evaluations: { artificial_analysis_intelligence_index: 73.4, artificial_analysis_coding_index: 70.2 } },
    { name: "No Scores Model", slug: "no-scores", model_creator: { name: "Example Lab" }, evaluations: {} },
  ];
  const AA_MEDIA = [
    { name: "Z-Image Turbo", slug: "z-image-turbo", model_creator: { name: "Alibaba" }, elo: 1093.5 },
    { name: "FLUX.1 [schnell]", slug: "flux-1-schnell", model_creator: { name: "Black Forest Labs" }, elo: 1001.2 },
    { name: "Closed Image Y", slug: "closed-image-y", model_creator: { name: "Example Lab" }, elo: 1201.8 },
  ];

  async function fetchImpl(input, init = {}) {
    const url = String(input);
    state.calls.push(url);
    for (const f of state.fail) if (url.includes(f)) return jsonResponse({ error: "boom" }, 500);
    if (url.startsWith("https://artificialanalysis.ai/")) {
      if (!init.headers?.["x-api-key"]) return jsonResponse({ error: "no key" }, 401);
      if (state.aa429) return jsonResponse({ error: "slow down" }, 429, { "retry-after": "3600" });
      const media = url.includes("/media/");
      return jsonResponse({ data: media ? AA_MEDIA : AA_LLM, pagination: { page: 1, total_pages: 1, page_size: 100, has_more: false } });
    }
    let m = url.match(/^https:\/\/huggingface\.co\/api\/models\/([^?]+)\?blobs=true$/);
    if (m) {
      const repo = m[1];
      const base = repo.split("/")[1].replace(/-GGUF$|-gguf$/, "");
      const names = new Set([".gitattributes", "README.md", "config.json"]);
      for (const q of ["Q4_K_M", "Q8_0", "UD-Q4_K_XL"]) names.add(`${base}-${q}.gguf`);
      names.add(`${base}-BF16.gguf`);
      names.add(`eagle3-${base}-Q8_0.gguf`);
      names.add(`mmproj-${base}-F16.gguf`);
      names.add("model.bin");
      for (const f of explicit[repo] || []) names.add(f);
      const siblings = [...names].map((n) => (/\.(gguf|bin|safetensors|onnx)$/.test(n)
        ? { rfilename: n, lfs: { size: 1e9 + n.length * 1e7, sha256: sha(`${repo}/${n}@${state.revision}`), pointerSize: 134 } }
        : { rfilename: n, size: 100 + n.length, blobId: sha(n).slice(0, 40) }));
      return jsonResponse({ id: repo, sha: `${state.revision}-${sha(repo).slice(0, 8)}`, gated: false, downloads: 1000 + repo.length, likes: 10,
        tags: ["gguf", "license:apache-2.0"], cardData: { license: "apache-2.0" }, siblings });
    }
    m = url.match(/^https:\/\/registry\.ollama\.ai\/v2\/(.+)\/manifests\/(.+)$/);
    if (m) {
      return jsonResponse({ schemaVersion: 2, layers: [
        { mediaType: "application/vnd.ollama.image.model", digest: `sha256:${sha(m[1] + m[2])}`, size: 2.5e9 },
        { mediaType: "application/vnd.ollama.image.params", digest: `sha256:${sha("p")}`, size: 120 },
      ] });
    }
    return jsonResponse({ error: "unexpected url" }, 404);
  }
  return { fetchImpl, state };
}

export function req(path, init = {}) {
  return new Request(`https://catalog.test${path}`, init);
}
