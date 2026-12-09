// Catalog ingest: pure functions plus small fetchers with an injectable fetch.
// Artificial Analysis data is reduced to derived ranks (percentiles and positions) before it is
// stored or served; raw benchmark values are never kept.

export const AA_BASE = "https://artificialanalysis.ai/api/v2";
export const AA_ENDPOINTS = {
  llm: "/language/models/free",
  "text-to-image": "/media/text-to-image/models/free",
  "image-edit": "/media/image-editing/models/free",
  "text-to-speech": "/media/text-to-speech/models/free",
  "text-to-video": "/media/text-to-video/models/free",
  "image-to-video": "/media/image-to-video/models/free",
};
export const HF = "https://huggingface.co";
export const OLLAMA_REGISTRY = "https://registry.ollama.ai/v2";
export const UA = "homeplate-catalog/0.1";

export const TASKS = {
  chat: { label: "Chat and writing", group: "Text" },
  code: { label: "Coding help", group: "Text" },
  agent: { label: "Agents and tool use", group: "Text" },
  embeddings: { label: "Search and embeddings", group: "Text" },
  vision: { label: "Image understanding and OCR", group: "Vision" },
  "text-to-image": { label: "Make images from text", group: "Image" },
  "image-edit": { label: "Edit images", group: "Image" },
  upscale: { label: "Upscale images", group: "Image" },
  "text-to-video": { label: "Make video from text", group: "Video" },
  "image-to-video": { label: "Animate an image", group: "Video" },
  "speech-to-text": { label: "Transcribe speech", group: "Audio" },
  "text-to-speech": { label: "Read text aloud", group: "Audio" },
  music: { label: "Make music and sound", group: "Audio" },
  "3d": { label: "Make 3D models", group: "3D" },
};

// ---------------------------------------------------------------------------- names

export function norm(s) {
  return String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, "");
}

// A key matches an AA row when the row's normalized name (or slug) is the key, optionally followed
// only by run-mode words such as "(Reasoning)", "(high)" or "v1.0". "Qwen3.5 40B" does not match
// "qwen3.5 4b", and a hosted "Pro" or "Plus" variant does not match the open model.
const MODE_SUFFIX = /^(nonreasoning|reasoning|thinking|instruct|it|chat|xhigh|high|medium|low|minimal|max|default|adaptive|preview|v\d+)*$/;

function suffixOk(k, t) {
  return !!k && t.startsWith(k) && MODE_SUFFIX.test(t.slice(k.length));
}

export function keyMatches(key, text) {
  return suffixOk(norm(key), norm(text));
}

// ---------------------------------------------------------------------------- Artificial Analysis

function finite(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

// Percentile of v within values (0-100): share of values below v, ties counted half.
export function percentile(values, v) {
  if (!values.length || v == null) return null;
  let below = 0, equal = 0;
  for (const x of values) {
    if (x < v) below += 1;
    else if (x === v) equal += 1;
  }
  return Math.round(((below + equal / 2) / values.length) * 1000) / 10;
}

function rankOf(values, v) {
  return values.filter((x) => x > v).length + 1;
}

// Language rows -> derived ranks per task. chat: intelligence index; code: coding index;
// agent: agentic index when the source has one, else intelligence.
export function deriveLLM(rows) {
  const get = (r, k) => finite(r?.evaluations?.[k]);
  const metrics = {
    chat: rows.map((r) => get(r, "artificial_analysis_intelligence_index")),
    code: rows.map((r) => get(r, "artificial_analysis_coding_index")),
    agent: rows.map((r) => get(r, "artificial_analysis_agentic_index") ?? get(r, "artificial_analysis_intelligence_index")),
  };
  const pools = Object.fromEntries(Object.entries(metrics).map(([k, arr]) => [k, arr.filter((x) => x != null)]));
  return rows.map((r, i) => {
    const pct = {}, rank = {};
    for (const k of Object.keys(metrics)) {
      const v = metrics[k][i];
      if (v != null) {
        pct[k] = percentile(pools[k], v);
        rank[k] = rankOf(pools[k], v);
      }
    }
    return { name: r.name || r.slug || "", slug: r.slug || "", creator: r.model_creator?.name || "", pct, rank, of: pools.chat.length };
  }).filter((d) => Object.keys(d.pct).length);
}

// Media arena rows (elo) -> derived ranks within the arena.
export function deriveMedia(rows, task) {
  const vals = rows.map((r) => finite(r?.elo));
  const pool = vals.filter((x) => x != null);
  return rows.map((r, i) => vals[i] == null ? null : ({
    name: r.name || r.slug || "", slug: r.slug || "", creator: r.model_creator?.name || "",
    pct: { [task]: percentile(pool, vals[i]) }, rank: { [task]: rankOf(pool, vals[i]) }, of: pool.length,
  })).filter(Boolean);
}

export async function fetchAA(path, key, fetchImpl = fetch, maxPages = 8) {
  const rows = [];
  let calls = 0;
  for (let page = 1; page <= maxPages; page += 1) {
    calls += 1;
    const res = await fetchImpl(`${AA_BASE}${path}${page === 1 ? "" : `?page=${page}`}`, {
      headers: { "x-api-key": key, accept: "application/json", "user-agent": UA }, redirect: "manual",
    });
    if (res.status === 429) throw Object.assign(new Error("AA rate limited"), { retryAfter: Number(res.headers.get("retry-after")) || 3600, calls });
    if (!res.ok) throw Object.assign(new Error(`AA HTTP ${res.status}`), { calls });
    const body = await res.json();
    if (!Array.isArray(body?.data)) throw Object.assign(new Error("AA response has no data list"), { calls });
    rows.push(...body.data);
    const p = body.pagination;
    if (!p || !p.has_more) break;
  }
  return { rows, calls };
}

// Normalized names for every derived AA row, computed once per build.
export function indexAA(derivedRows) {
  return derivedRows.map((d) => ({ d, n: norm(d.name), s: norm(d.slug) }));
}

// The best-scoring AA row (by the model's own tasks) whose name or slug matches one of the keys.
// Accepts raw derived rows or the output of indexAA.
export function matchAA(entry, rows) {
  const keys = (entry.aa || []).map(norm).filter(Boolean);
  if (!keys.length || !rows.length) return null;
  const idx = rows[0].d ? rows : indexAA(rows);
  let best = null, bestScore = -1;
  for (const { d, n, s } of idx) {
    if (!keys.some((k) => suffixOk(k, n) || suffixOk(k, s))) continue;
    let score = -1;
    for (const t of entry.tasks || []) if ((d.pct[t] ?? -1) > score) score = d.pct[t];
    if (score > bestScore) { best = d; bestScore = score; }
  }
  return best;
}

// ---------------------------------------------------------------------------- Hugging Face

export async function fetchHF(repo, fetchImpl = fetch) {
  const res = await fetchImpl(`${HF}/api/models/${repo}?blobs=true`, { headers: { "user-agent": UA, accept: "application/json" } });
  if (!res.ok) throw new Error(`HF ${repo}: HTTP ${res.status}`);
  return compactHF(await res.json());
}

const CLUTTER = /(^|\/)(\.gitattributes|README[^/]*|LICENSE[^/]*|NOTICE[^/]*)$|\.(md|png|jpe?g|gif|webp|mp4|wav|mp3|pdf|ipynb)$|(^|\/)(assets|images|examples|figures|docs)\//i;

// Keep only what the catalog needs.
export function compactHF(d) {
  const tagLicense = (d.tags || []).find((t) => t.startsWith("license:"));
  return {
    repo: d.id || d.modelId, revision: d.sha || null, gated: d.gated || false,
    license: d.cardData?.license || (tagLicense ? tagLicense.slice(8) : null),
    downloads: d.downloads ?? null, likes: d.likes ?? null, pipeline_tag: d.pipeline_tag || null,
    files: (d.siblings || []).filter((s) => !CLUTTER.test(s.rfilename)).map((s) => ({
      name: s.rfilename, size: s.lfs?.size ?? s.size ?? null, sha256: s.lfs?.sha256 || s.lfs?.oid || null, git_sha1: s.lfs ? null : (s.blobId || null),
    })),
  };
}

const SKIP_GGUF = /(^|\/)(bf16|f16|f32)[-/]|(^|[\/_-])(mtp|eagle\d*|draft|dflash|dspark|engram)[-_/.]|mmproj|imatrix/i;

export function quantOf(fileName) {
  const base = fileName.split("/").pop().replace(/\.gguf$/i, "");
  const m = base.match(/[-_.]((?:UD-)?(?:I?Q\d[A-Z0-9_]*|MXFP4(?:_MOE)?|F16|BF16|F32))$/i);
  return m ? m[1].toUpperCase().replace(/^UD-/, "UD-") : null;
}

const SPLIT_RE = /-(\d{5})-of-(\d{5})\.gguf$/i;
const MAX_ARTIFACT = 90 * 1024 ** 3;
const MMPROJ_PREF = ["F16", "BF16", "Q8_0", "F32"];

export function pickGGUF(hf, quants, wantMmproj, onlyFile = null) {
  const out = [];
  const art = (f, q) => ({ runtime: "llamacpp", repo: hf.repo, revision: hf.revision, file: f.name, quant: q, size_bytes: f.size, sha256: f.sha256 });
  if (onlyFile) {
    const f = hf.files.find((g) => g.name === onlyFile && g.sha256);
    if (f) out.push(art(f, quantOf(f.name)));
  } else {
    // Quant of each candidate file (or split set), computed once. Single files win over splits.
    const byQuant = new Map(), splits = new Map();
    for (const f of hf.files) {
      if (!f.sha256 || f.size == null || !/\.gguf$/i.test(f.name) || SKIP_GGUF.test(f.name)) continue;
      const sm = f.name.match(SPLIT_RE);
      if (sm) {
        const base = f.name.slice(0, sm.index);
        const g = splits.get(base) || { base, total: Number(sm[2]), parts: [] };
        g.parts.push({ index: Number(sm[1]), f });
        splits.set(base, g);
        continue;
      }
      if (!f.size || f.size > MAX_ARTIFACT) continue;
      const q = quantOf(f.name);
      if (q && !byQuant.has(q)) byQuant.set(q, f);
    }
    const splitByQuant = new Map();
    for (const g of splits.values()) {
      if (g.parts.length !== g.total) continue;
      g.parts.sort((a, b) => a.index - b.index);
      const size = g.parts.reduce((n, p) => n + p.f.size, 0);
      const q = quantOf(g.base + ".gguf");
      if (q && size <= MAX_ARTIFACT && !splitByQuant.has(q)) splitByQuant.set(q, { g, size });
    }
    for (const q0 of quants) {
      const q = q0.toUpperCase();
      const f = byQuant.get(q);
      if (f) { out.push(art(f, q)); byQuant.delete(q); continue; }
      const sp = splitByQuant.get(q);
      if (sp) {
        const first = sp.g.parts[0].f;
        out.push({ ...art(first, q), size_bytes: sp.size,
          parts: sp.g.parts.map((p) => ({ file: p.f.name, size_bytes: p.f.size, sha256: p.f.sha256 })) });
        splitByQuant.delete(q);
      }
    }
  }
  if (wantMmproj && out.length) {
    let best = null, bestRank = 99;
    for (const f of hf.files) {
      if (!f.sha256 || !/mmproj/i.test(f.name) || !/\.gguf$/i.test(f.name)) continue;
      const up = f.name.toUpperCase();
      let r = MMPROJ_PREF.findIndex((p) => up.includes(p));
      if (r < 0) r = 50;
      if (r < bestRank) { best = f; bestRank = r; }
    }
    if (best) for (const a of out) Object.assign(a, { mmproj: best.name, mmproj_sha256: best.sha256, mmproj_size_bytes: best.size });
  }
  return out;
}

function hfFile(hf, name) {
  return hf.files.find((f) => f.name === name) || null;
}

// stable-diffusion.cpp sets: one artifact per diffusion quant, plus the fixed companion files.
export function pickSdcpp(source, hfByRepo) {
  const fixed = [], variants = [];
  for (const spec of source.files) {
    const hf = hfByRepo[spec.repo];
    if (!hf) return [];
    if (spec.file) {
      const f = hfFile(hf, spec.file);
      if (!f || !f.sha256) return [];
      fixed.push({ role: spec.role, repo: spec.repo, revision: hf.revision, file: f.name, size_bytes: f.size, sha256: f.sha256 });
    } else {
      for (const q of spec.quants || []) {
        const f = hf.files.find((g) => /\.gguf$/i.test(g.name) && (quantOf(g.name) || "") === q.toUpperCase() && g.sha256);
        if (f) variants.push({ role: spec.role, repo: spec.repo, revision: hf.revision, file: f.name, quant: q, size_bytes: f.size, sha256: f.sha256 });
      }
    }
  }
  return variants.map((v) => {
    const files = [v, ...fixed];
    return { runtime: "sdcpp", quant: v.quant, files, size_bytes: files.reduce((s, f) => s + (f.size_bytes || 0), 0) };
  });
}

// Whole-folder models (faster-whisper, onnx-asr): every file, each with its published hash.
export function pickFolder(source, hf) {
  const files = hf.files.filter((f) => !CLUTTER.test(f.name) && !/(^|\/)\./.test(f.name) && (f.sha256 || f.git_sha1));
  if (!files.length) return [];
  return [{ runtime: source.runtime, repo: hf.repo, revision: hf.revision,
    files: files.map((f) => ({ file: f.name, size_bytes: f.size, sha256: f.sha256, git_sha1: f.sha256 ? null : f.git_sha1 })),
    size_bytes: files.reduce((s, f) => s + (f.size || 0), 0) }];
}

// ---------------------------------------------------------------------------- Ollama

export async function fetchOllama(ref, fetchImpl = fetch) {
  const [name, tag = "latest"] = ref.split(":");
  const repo = name.includes("/") ? name : `library/${name}`;
  const res = await fetchImpl(`${OLLAMA_REGISTRY}/${repo}/manifests/${tag}`, {
    headers: { accept: "application/vnd.docker.distribution.manifest.v2+json", "user-agent": UA },
  });
  if (!res.ok) throw new Error(`Ollama ${ref}: HTTP ${res.status}`);
  const m = await res.json();
  const layers = m.layers || [];
  const model = layers.find((l) => String(l.mediaType).endsWith(".model"));
  if (!model) throw new Error(`Ollama ${ref}: no model layer`);
  return { ref, digest: model.digest, model_bytes: model.size, size_bytes: layers.reduce((s, l) => s + (l.size || 0), 0),
    projector: layers.some((l) => String(l.mediaType).endsWith(".projector")) };
}

// ---------------------------------------------------------------------------- build

// Per-build indexes are cached on the sources object so a build computes them once.
const HF_CACHE = new WeakMap();
function hfIndex(sources) {
  let idx = HF_CACHE.get(sources);
  if (!idx) {
    idx = {};
    for (const k in sources) if (k.startsWith("hf:") && sources[k]) idx[k.slice(3)] = sources[k];
    HF_CACHE.set(sources, idx);
  }
  return idx;
}

const AA_CACHE = new WeakMap();
function aaIndexes(sources) {
  let idx = AA_CACHE.get(sources);
  if (!idx) {
    idx = {};
    for (const [k, v] of Object.entries(sources)) if (k.startsWith("aa:") && Array.isArray(v)) idx[k] = indexAA(v);
    AA_CACHE.set(sources, idx);
  }
  return idx;
}

// sources: { "hf:<repo>": compactHF, "ollama:<ref>": manifest, "aa:llm": derived[], "aa:<task>": derived[] }
export function buildEntry(cur, sources, globalQuants) {
  const hfByRepo = hfIndex(sources);
  const artifacts = [];
  let mainHF = null;
  const links = {};
  for (const s of cur.sources || []) {
    if (s.runtime === "llamacpp") {
      const hf = hfByRepo[s.repo];
      if (!hf || hf.gated) continue;
      mainHF = mainHF || hf;
      artifacts.push(...pickGGUF(hf, s.quants || globalQuants, !!s.mmproj, s.file || null));
      links.huggingface = links.huggingface || `${HF}/${s.repo}`;
    } else if (s.runtime === "ollama") {
      const o = sources[`ollama:${s.ref}`];
      if (!o) continue;
      artifacts.push({ runtime: "ollama", ref: s.ref, size_bytes: o.size_bytes, digest: o.digest });
      links.ollama = links.ollama || `https://ollama.com/library/${s.ref.split(":")[0]}`;
    } else if (s.runtime === "sdcpp") {
      const arts = pickSdcpp(s, hfByRepo);
      artifacts.push(...arts);
      const first = hfByRepo[s.files[0].repo];
      mainHF = mainHF || first || null;
      if (first) links.huggingface = links.huggingface || `${HF}/${s.files[0].repo}`;
    } else if (s.runtime === "faster-whisper" || s.runtime === "onnx-asr") {
      const hf = hfByRepo[s.repo];
      if (!hf) continue;
      mainHF = mainHF || hf;
      artifacts.push(...pickFolder(s, hf));
      links.huggingface = links.huggingface || `${HF}/${s.repo}`;
    } else if (s.runtime === "whisper.cpp") {
      const hf = hfByRepo[s.repo];
      const f = hf && hfFile(hf, s.file);
      if (f && f.sha256) artifacts.push({ runtime: "whisper.cpp", repo: s.repo, revision: hf.revision, file: f.name, size_bytes: f.size, sha256: f.sha256 });
    } else if (s.runtime === "manual") {
      const hf = hfByRepo[s.repo];
      mainHF = mainHF || hf || null;
      artifacts.push({ runtime: "manual", how: s.how, repo: s.repo });
      links.huggingface = links.huggingface || `${HF}/${s.repo}`;
    }
  }
  if (!artifacts.some((a) => a.runtime !== "manual") && !(cur.sources || []).every((s) => s.runtime === "manual")) return null;
  if ((cur.sources || []).every((s) => s.runtime === "manual") && !mainHF) return null;

  // Quality: a curated 0-100 estimate per task (the scale), plus derived AA ranks when the model is
  // listed there. buildCatalog nudges the estimate by the AA standing (see nudgeByBenchmarks).
  const aaIdx = aaIndexes(sources);
  const derived = [];
  if ((cur.tasks || []).some((t) => LLM_TASKS.has(t)) && aaIdx["aa:llm"]) derived.push(...aaIdx["aa:llm"]);
  for (const t of cur.tasks || []) if (aaIdx[`aa:${t}`]) derived.push(...aaIdx[`aa:${t}`]);
  const hit = derived.length ? matchAA(cur, derived) : null;
  let benchmarks = null;
  if (hit) {
    const pct = {}, rank = {};
    for (const t of cur.tasks || []) {
      const k = hit.pct[t] != null ? t : (t === "vision" && hit.pct.chat != null ? "chat" : null);
      if (k) { pct[t] = hit.pct[k]; rank[t] = hit.rank[k]; }
    }
    if (Object.keys(pct).length) benchmarks = { source: "artificial-analysis", matched: hit.name, of: hit.of, rank, percentile: pct };
  }
  let quality = null;
  if (cur.quality_prior != null) {
    const per = {};
    for (const t of cur.tasks || []) per[t] = cur.quality_by_task?.[t] ?? cur.quality_prior;
    quality = { score: Math.max(...Object.values(per)), per_task: per, source: "curated estimate" };
  }

  const id = cur.id;
  return {
    id, name: cur.name, creator: cur.creator || null,
    license: cur.license || mainHF?.license || null, open_weight: true,
    tasks: cur.tasks, params_b: cur.params_b ?? null, active_b: cur.active_b ?? null, note: cur.note || null,
    aliases: [...new Set([id, ...(cur.aliases || []), ...artifacts.filter((a) => a.file).map((a) => a.file.split("/").pop().replace(/\.gguf$/i, "")),
      ...artifacts.filter((a) => a.ref).map((a) => a.ref)])],
    recipe: cur.recipe || null,
    quality, benchmarks, artifacts, links,
    popularity: mainHF ? { downloads: mainHF.downloads, likes: mainHF.likes } : null,
  };
}

// Highest-ranked AA models that are not in the open catalog: shown only for comparison.
export function buildReference(sources, models) {
  const matched = new Set(models.map((m) => m.benchmarks?.matched).filter(Boolean));
  const out = [];
  const llm = (sources["aa:llm"] || []).filter((d) => d.pct.chat != null && !matched.has(d.name));
  llm.sort((a, b) => b.pct.chat - a.pct.chat);
  for (const d of llm.slice(0, 3)) out.push({ name: d.name, creator: d.creator, tasks: ["chat"], quality: { score: d.pct.chat, source: "artificial-analysis" } });
  for (const t of ["text-to-image", "text-to-video", "text-to-speech"]) {
    const rows = (sources[`aa:${t}`] || []).filter((d) => !matched.has(d.name)).sort((a, b) => (b.pct[t] ?? 0) - (a.pct[t] ?? 0));
    if (rows[0]) out.push({ name: rows[0].name, creator: rows[0].creator, tasks: [t], quality: { score: rows[0].pct[t], source: "artificial-analysis" } });
  }
  return out;
}

const LLM_TASKS = new Set(["chat", "code", "agent", "vision"]);
export const NUDGE_MAX = 4;

// Within each task, move curated estimates up or down by at most NUDGE_MAX points according to how
// each model's AA percentile compares with the other listed models in that task. The curated
// estimate stays the scale; AA can only shift it a little, so near-ties on AA do not reorder much.
export function nudgeByBenchmarks(models) {
  const tasks = new Set(models.flatMap((m) => m.tasks));
  for (const t of tasks) {
    const listed = models.filter((m) => m.quality?.per_task?.[t] != null && m.benchmarks?.percentile?.[t] != null);
    if (listed.length < 2) continue;
    const mean = listed.reduce((n, m) => n + m.benchmarks.percentile[t], 0) / listed.length;
    for (const m of listed) {
      const d = Math.max(-NUDGE_MAX, Math.min(NUDGE_MAX, Math.round((m.benchmarks.percentile[t] - mean) / 5)));
      if (!d) continue;
      m.quality.per_task[t] += d;
      m.quality.source = "curated estimate, adjusted by Artificial Analysis rank";
    }
  }
  for (const m of models) if (m.quality) m.quality.score = Math.max(...Object.values(m.quality.per_task));
  return models;
}

export function buildCatalog(curated, sources, meta, now = new Date().toISOString()) {
  const models = [];
  const dropped = [];
  for (const cur of curated.models) {
    const e = buildEntry(cur, sources, curated.quants);
    if (e) models.push(e);
    else dropped.push(cur.id);
  }
  nudgeByBenchmarks(models);
  return {
    schema: 1, generated_at: now,
    sources: {
      artificial_analysis: { url: "https://artificialanalysis.ai", used_for: "benchmark ranks (derived)",
        attribution: "Benchmark ranks derived from Artificial Analysis", fetched_at: meta.aa_fetched_at || null, ok: !!sources["aa:llm"] },
      huggingface: { url: HF, used_for: "files, sizes, sha256, licenses, downloads", fetched_at: meta.hf_fetched_at || null, ok: true },
      ollama: { url: "https://ollama.com/library", used_for: "tags, sizes, digests", fetched_at: meta.ollama_fetched_at || null, ok: true },
    },
    tasks: TASKS, models, reference: buildReference(sources, models), dropped,
  };
}

// What changed between two catalogs, by model id.
export function diffCatalogs(oldCat, newCat) {
  const changes = [];
  const before = new Map((oldCat?.models || []).map((m) => [m.id, m]));
  const after = new Map((newCat?.models || []).map((m) => [m.id, m]));
  for (const [id, m] of after) {
    const o = before.get(id);
    if (!o) { changes.push({ model_id: id, kind: "added", fields: [] }); continue; }
    const fields = [];
    if (Math.abs((o.quality?.score ?? -1) - (m.quality?.score ?? -1)) >= 1) fields.push("quality");
    if (JSON.stringify(o.benchmarks?.rank || null) !== JSON.stringify(m.benchmarks?.rank || null)) fields.push("benchmarks");
    const sig = (x) => JSON.stringify((x.artifacts || []).map((a) => [a.runtime, a.file || a.ref || a.quant,
      a.sha256 || a.digest || (a.files || a.parts || []).map((f) => f.sha256), (a.parts || []).map((f) => f.sha256)]));
    if (sig(o) !== sig(m)) fields.push("artifacts");
    if (o.license !== m.license) fields.push("license");
    if (fields.length) changes.push({ model_id: id, kind: "changed", fields });
  }
  for (const id of before.keys()) if (!after.has(id)) changes.push({ model_id: id, kind: "removed", fields: [] });
  return changes;
}

// Every external source the curated list needs, as cache keys.
export function sourceKeys(curated) {
  const keys = new Set(["aa:llm", "aa:text-to-image", "aa:image-edit", "aa:text-to-speech", "aa:text-to-video", "aa:image-to-video"]);
  for (const m of curated.models) {
    for (const s of m.sources || []) {
      if (s.repo) keys.add(`hf:${s.repo}`);
      if (s.ref) keys.add(`ollama:${s.ref}`);
      for (const f of s.files || []) keys.add(`hf:${f.repo}`);
    }
  }
  return [...keys];
}

// Fetch one source and return what to store (derived only for AA).
export async function fetchSource(key, env, fetchImpl = fetch) {
  if (key.startsWith("hf:")) return { data: await fetchHF(key.slice(3), fetchImpl), calls: 1 };
  if (key.startsWith("ollama:")) return { data: await fetchOllama(key.slice(7), fetchImpl), calls: 1 };
  if (key.startsWith("aa:")) {
    if (!env.AA_API_KEY) throw new Error("no Artificial Analysis key configured");
    const task = key.slice(3);
    const { rows, calls } = await fetchAA(AA_ENDPOINTS[task], env.AA_API_KEY, fetchImpl);
    return { data: task === "llm" ? deriveLLM(rows) : deriveMedia(rows, task), calls };
  }
  throw new Error(`unknown source ${key}`);
}

export async function sha256Hex(text) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}
