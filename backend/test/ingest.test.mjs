import assert from "node:assert/strict";
import { test } from "node:test";
import {
  buildCatalog, buildEntry, compactHF, deriveLLM, deriveMedia, diffCatalogs, keyMatches, matchAA, nudgeByBenchmarks,
  percentile, pickGGUF, quantOf, sourceKeys,
} from "../src/ingest.js";
import { staleKeys } from "../src/index.js";
import { CURATED } from "./helpers.mjs";

const RAW_LLM = [
  { name: "Alpha 9B", slug: "alpha-9b", model_creator: { name: "A" }, evaluations: { artificial_analysis_intelligence_index: 61.37, artificial_analysis_coding_index: 55.21 } },
  { name: "Alpha 90B", slug: "alpha-90b", model_creator: { name: "A" }, evaluations: { artificial_analysis_intelligence_index: 70.11, artificial_analysis_coding_index: 66.07 } },
  { name: "Beta 4B", slug: "beta-4b", model_creator: { name: "B" }, evaluations: { artificial_analysis_intelligence_index: 33.93 } },
  { name: "Gamma", slug: "gamma", model_creator: { name: "C" }, evaluations: {} },
];

test("percentile counts ties as half", () => {
  assert.equal(percentile([1, 2, 3, 4], 4), 87.5);
  assert.equal(percentile([1, 2, 3, 4], 1), 12.5);
  assert.equal(percentile([5, 5], 5), 50);
  assert.equal(percentile([], 3), null);
});

test("deriveLLM keeps only derived ranks, never the raw benchmark values", () => {
  const d = deriveLLM(RAW_LLM);
  assert.equal(d.length, 3, "rows without any score are dropped");
  const alpha = d.find((x) => x.name === "Alpha 90B");
  assert.deepEqual(Object.keys(alpha).sort(), ["creator", "name", "of", "pct", "rank", "slug"]);
  assert.equal(alpha.rank.chat, 1);
  assert.equal(alpha.of, 3);
  const text = JSON.stringify(d);
  for (const raw of ["61.37", "55.21", "70.11", "66.07", "33.93"]) assert.ok(!text.includes(raw), `raw value ${raw} leaked`);
  const beta = d.find((x) => x.name === "Beta 4B");
  assert.equal(beta.pct.code, undefined, "no coding index means no code rank");
  assert.ok(beta.pct.agent != null, "agent falls back to intelligence");
});

test("deriveMedia ranks arena entries and drops the elo", () => {
  const d = deriveMedia([{ name: "Img A", slug: "a", elo: 1100.25 }, { name: "Img B", slug: "b", elo: 1000.75 }, { name: "Img C", slug: "c" }], "text-to-image");
  assert.equal(d.length, 2);
  assert.equal(d[0].rank["text-to-image"], 1);
  assert.ok(!JSON.stringify(d).includes("1100.25"));
});

test("keyMatches respects digit boundaries", () => {
  assert.ok(keyMatches("alpha 9b", "Alpha 9B"));
  assert.ok(keyMatches("gpt-oss-20b", "gpt-oss-20B (high)"));
  assert.ok(keyMatches("gemma 4 31b", "Gemma 4 31B (Reasoning)"));
  assert.ok(keyMatches("kokoro 82m", "Kokoro 82M v1.0"));
  assert.ok(!keyMatches("qwen-image 2.1", "Qwen-Image-2.1-Pro"), "hosted variants do not match");
  assert.ok(!keyMatches("ltx-2.5", "LTX-2.5 Pro"));
  assert.ok(!keyMatches("alpha 9b", "Alpha 90B"));
  assert.ok(!keyMatches("gpt-oss-20b", "gpt-oss-120B"));
  assert.ok(!keyMatches("", "anything"));
});

test("matchAA picks the best matching row for the model's tasks", () => {
  const d = deriveLLM(RAW_LLM);
  assert.equal(matchAA({ aa: ["alpha 9b"], tasks: ["chat"] }, d).name, "Alpha 9B");
  assert.equal(matchAA({ aa: ["alpha 9b", "alpha 90b"], tasks: ["code"] }, d).name, "Alpha 90B");
  assert.equal(matchAA({ aa: ["alpha"], tasks: ["code"] }, d), null, "a bare prefix followed by digits does not match");
  assert.equal(matchAA({ aa: ["delta"], tasks: ["chat"] }, d), null);
  assert.equal(matchAA({ tasks: ["chat"] }, d), null);
});

test("quantOf reads common GGUF naming", () => {
  assert.equal(quantOf("Qwen3.5-9B-Q4_K_M.gguf"), "Q4_K_M");
  assert.equal(quantOf("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"), "UD-Q4_K_XL");
  assert.equal(quantOf("gpt-oss-20b-MXFP4.gguf"), "MXFP4");
  assert.equal(quantOf("sub/dir/model.IQ4_XS.gguf"), "IQ4_XS");
  assert.equal(quantOf("PaddleOCR-VL-1.6-GGUF.gguf"), null);
});

const HF_RAW = {
  id: "org/Model-GGUF", sha: "abc123", gated: false, downloads: 42, likes: 3, tags: ["license:mit"],
  siblings: [
    { rfilename: "README.md", size: 10, blobId: "x" },
    { rfilename: ".gitattributes", size: 10, blobId: "y" },
    { rfilename: "Model-Q4_K_M.gguf", lfs: { size: 4e9, sha256: "a".repeat(64) } },
    { rfilename: "Model-Q8_0.gguf", lfs: { size: 8e9, sha256: "b".repeat(64) } },
    { rfilename: "Model-BF16.gguf", lfs: { size: 16e9, sha256: "c".repeat(64) } },
    { rfilename: "BF16/Model-BF16-00001-of-00002.gguf", lfs: { size: 9e9, sha256: "d".repeat(64) } },
    { rfilename: "eagle3-Model-Q8_0.gguf", lfs: { size: 1e9, sha256: "e".repeat(64) } },
    { rfilename: "MTP/mtp-Model-Q4_K_M.gguf", lfs: { size: 2e8, sha256: "f".repeat(64) } },
    { rfilename: "mmproj-Model-Q8_0.gguf", lfs: { size: 5e8, sha256: "1".repeat(64) } },
    { rfilename: "mmproj-Model-F16.gguf", lfs: { size: 9e8, sha256: "2".repeat(64) } },
    { rfilename: "assets/diagram.png", lfs: { size: 9e5, sha256: "3".repeat(64) } },
  ],
};

test("compactHF keeps model files and hashes, drops clutter", () => {
  const hf = compactHF(HF_RAW);
  assert.equal(hf.repo, "org/Model-GGUF");
  assert.equal(hf.license, "mit");
  assert.equal(hf.revision, "abc123");
  const names = hf.files.map((f) => f.name);
  assert.ok(!names.includes("README.md") && !names.includes(".gitattributes") && !names.includes("assets/diagram.png"));
  assert.equal(hf.files.find((f) => f.name === "Model-Q8_0.gguf").sha256, "b".repeat(64));
});

test("pickGGUF follows quant preference, skips drafts and splits, attaches the F16 projector", () => {
  const hf = compactHF(HF_RAW);
  const arts = pickGGUF(hf, ["Q4_K_M", "Q8_0", "IQ4_XS"], true);
  assert.deepEqual(arts.map((a) => a.file), ["Model-Q4_K_M.gguf", "Model-Q8_0.gguf"]);
  assert.ok(arts.every((a) => a.mmproj === "mmproj-Model-F16.gguf" && a.revision === "abc123"));
  assert.equal(pickGGUF(hf, ["Q8_0"], false)[0].sha256, "b".repeat(64), "eagle draft with the same quant is ignored");
  const only = pickGGUF(hf, ["Q4_K_M"], false, "Model-Q8_0.gguf");
  assert.deepEqual(only.map((a) => a.file), ["Model-Q8_0.gguf"]);
});

test("buildEntry joins HF, Ollama and AA sources", () => {
  const cur = { id: "model-x", name: "Model X", tasks: ["chat", "code"], aa: ["alpha 9b"],
    sources: [{ runtime: "llamacpp", repo: "org/Model-GGUF" }, { runtime: "ollama", ref: "modelx:9b" }] };
  const sources = {
    "hf:org/Model-GGUF": compactHF(HF_RAW),
    "ollama:modelx:9b": { ref: "modelx:9b", digest: "sha256:" + "9".repeat(64), model_bytes: 5e9, size_bytes: 5.1e9 },
    "aa:llm": deriveLLM(RAW_LLM),
  };
  const e = buildEntry({ ...cur, quality_prior: 60, quality_by_task: { code: 70 } }, sources, ["Q4_K_M"]);
  assert.equal(e.license, "mit");
  assert.equal(e.benchmarks.source, "artificial-analysis");
  assert.equal(e.benchmarks.matched, "Alpha 9B");
  assert.ok(e.benchmarks.percentile.chat > 0 && e.benchmarks.rank.code >= 1);
  assert.deepEqual(e.quality, { score: 70, per_task: { chat: 60, code: 70 }, source: "curated estimate" });
  assert.deepEqual(e.artifacts.map((a) => a.runtime), ["llamacpp", "ollama"]);
  assert.ok(e.aliases.includes("modelx:9b") && e.aliases.includes("Model-Q4_K_M"));
  assert.equal(e.links.huggingface, "https://huggingface.co/org/Model-GGUF");
  assert.equal(e.popularity.downloads, 42);

  const noAA = buildEntry({ ...cur, aa: [], quality_prior: 55 }, sources, ["Q4_K_M"]);
  assert.equal(noAA.benchmarks, null);
  assert.deepEqual(noAA.quality, { score: 55, per_task: { chat: 55, code: 55 }, source: "curated estimate" });
  assert.equal(buildEntry(cur, {}, ["Q4_K_M"]), null, "no reachable source means the entry is dropped");
});

test("diffCatalogs reports added, changed and removed models", () => {
  const a = { models: [{ id: "x", license: "mit", artifacts: [{ runtime: "llamacpp", file: "x.gguf", sha256: "1" }] }, { id: "y", artifacts: [] }] };
  const b = { models: [{ id: "x", license: "mit", artifacts: [{ runtime: "llamacpp", file: "x.gguf", sha256: "2" }] }, { id: "z", artifacts: [] }] };
  const c = diffCatalogs(a, b);
  assert.deepEqual(c.find((x) => x.model_id === "x"), { model_id: "x", kind: "changed", fields: ["artifacts"] });
  assert.equal(c.find((x) => x.model_id === "z").kind, "added");
  assert.equal(c.find((x) => x.model_id === "y").kind, "removed");
  assert.deepEqual(diffCatalogs(b, b), []);
});

test("staleKeys orders missing first and retries failures sooner", () => {
  const now = Date.parse("2026-12-08T12:00:00Z");
  const rows = [
    { key: "hf:a", fetched_at: "2026-12-08T11:00:00Z", ok: 1 },
    { key: "hf:b", fetched_at: "2026-12-07T10:00:00Z", ok: 1 },
    { key: "hf:c", fetched_at: "2026-12-08T09:00:00Z", ok: 0 },
    { key: "aa:llm", fetched_at: "2026-12-08T09:00:00Z", ok: 0 },
  ];
  assert.deepEqual(staleKeys(["hf:a", "hf:b", "hf:c", "hf:new", "aa:llm"], rows, now), ["hf:new", "hf:b", "hf:c"]);
});

test("the curated list is well formed and has no Meta models", () => {
  const ids = new Set();
  const validTasks = new Set(["chat", "code", "agent", "embeddings", "vision", "text-to-image", "image-edit", "upscale", "text-to-video",
    "image-to-video", "speech-to-text", "text-to-speech", "music", "3d"]);
  for (const m of CURATED.models) {
    assert.ok(!ids.has(m.id), `duplicate id ${m.id}`);
    ids.add(m.id);
    assert.ok(m.tasks.length && m.tasks.every((t) => validTasks.has(t)), `bad tasks on ${m.id}`);
    assert.ok(m.sources.length, `no sources on ${m.id}`);
    assert.ok(!/llama|meta/i.test(`${m.id} ${m.name} ${m.creator}`), `Meta model in catalog: ${m.id}`);
    for (const s of m.sources) assert.ok(!/meta-llama|facebook/i.test(JSON.stringify(s)), `Meta source on ${m.id}`);
  }
  for (const t of validTasks) assert.ok(CURATED.models.some((m) => m.tasks.includes(t)), `no model for task ${t}`);
  const keys = sourceKeys(CURATED);
  assert.ok(keys.includes("aa:llm") && keys.some((k) => k.startsWith("hf:")) && keys.some((k) => k.startsWith("ollama:")));
});

test("buildCatalog carries attribution and a closed-model reference list", () => {
  const cat = buildCatalog({ quants: ["Q4_K_M"], models: [] }, { "aa:llm": deriveLLM(RAW_LLM) }, {}, "2026-12-08T00:00:00Z");
  assert.equal(cat.schema, 1);
  assert.match(cat.sources.artificial_analysis.attribution, /Artificial Analysis/);
  assert.ok(cat.reference.length > 0 && cat.reference[0].quality.source === "artificial-analysis");
});

test("split GGUF sets become one artifact with verified parts", () => {
  const hf = compactHF({ id: "org/Big-GGUF", sha: "rev", siblings: [
    { rfilename: "UD-Q4_K_XL/Big-UD-Q4_K_XL-00001-of-00002.gguf", lfs: { size: 20e9, sha256: "a".repeat(64) } },
    { rfilename: "UD-Q4_K_XL/Big-UD-Q4_K_XL-00002-of-00002.gguf", lfs: { size: 10e9, sha256: "b".repeat(64) } },
    { rfilename: "Q8_0/Big-Q8_0-00001-of-00002.gguf", lfs: { size: 30e9, sha256: "c".repeat(64) } },
    { rfilename: "BF16/Big-BF16-00001-of-00001.gguf", lfs: { size: 60e9, sha256: "d".repeat(64) } },
    { rfilename: "MTP/mtp-Big-Q4_K.gguf", lfs: { size: 1e9, sha256: "e".repeat(64) } },
  ] });
  const arts = pickGGUF(hf, ["UD-Q4_K_XL", "Q8_0", "BF16"], false);
  assert.equal(arts.length, 1, "an incomplete set (Q8_0) and BF16 are skipped");
  assert.equal(arts[0].file, "UD-Q4_K_XL/Big-UD-Q4_K_XL-00001-of-00002.gguf");
  assert.equal(arts[0].size_bytes, 30e9);
  assert.deepEqual(arts[0].parts.map((p) => p.sha256), ["a".repeat(64), "b".repeat(64)]);
});

test("benchmark nudges are bounded and keep the curated scale", () => {
  const mk = (id, prior, pct) => ({ id, tasks: ["chat"], quality: { score: prior, per_task: { chat: prior }, source: "curated estimate" },
    benchmarks: pct == null ? null : { percentile: { chat: pct } } });
  const models = nudgeByBenchmarks([mk("a", 80, 90), mk("b", 79, 10), mk("c", 70, 11), mk("d", 60, null)]);
  const by = Object.fromEntries(models.map((m) => [m.id, m.quality.per_task.chat]));
  assert.equal(by.a, 84, "well above the listed mean: capped at +4");
  assert.equal(by.b, 75);
  assert.equal(by.c, 66);
  assert.equal(by.d, 60, "unlisted models keep their estimate");
  assert.match(models[0].quality.source, /Artificial Analysis/);
});
