# Catalog format (schema 1)

The catalog is one JSON document. The client downloads it with a plain GET (no query string, no
headers about the machine) and makes every decision locally. The same document is bundled with each
release as an offline fallback.

Endpoints (read-only, CORS open, no cookies):

| Path | Returns |
|---|---|
| `GET /v1/catalog` | the whole catalog below; supports `ETag` / `If-None-Match` |
| `GET /v1/models/:id` | one model entry |
| `GET /v1/tasks/:task` | open-weight models for one task, best first |
| `GET /v1/changes?since=ISO-8601` | what changed in the catalog since a time |
| `GET /v1/health` | last ingest time and counts |

```jsonc
{
  "schema": 1,
  "generated_at": "2026-12-08T06:17:00Z",
  "sources": {
    "artificial_analysis": { "url": "https://artificialanalysis.ai", "used_for": "benchmark ranks (derived)",
                              "attribution": "Benchmark ranks derived from Artificial Analysis", "fetched_at": "...", "ok": true },
    "huggingface": { "url": "https://huggingface.co", "used_for": "files, sizes, sha256, licenses, downloads", "fetched_at": "...", "ok": true },
    "ollama": { "url": "https://ollama.com/library", "used_for": "tags, sizes, digests", "fetched_at": "...", "ok": true }
  },
  "tasks": { "chat": { "label": "Chat and writing", "group": "Text" }, "...": {} },
  "models": [
    {
      "id": "qwen3.5-9b",                  // stable id
      "name": "Qwen3.5 9B",
      "creator": "Qwen",
      "license": "apache-2.0",             // SPDX-like id from the model card, or "other"
      "open_weight": true,                 // closed models never appear in "models"
      "tasks": ["chat", "agent", "code", "vision"],
      "params_b": 9.0,                     // total parameters, billions
      "active_b": null,                    // active parameters for mixture-of-experts models
      "aliases": ["qwen3.5-9b", "qwen3-5-9b"],
      "quality": {                         // the score used for ranking; an estimate until measured
        "score": 61.0,                     // 0-100
        "per_task": { "chat": 61.0, "code": 58.0, "agent": 60.0 },
        "source": "curated estimate, adjusted by Artificial Analysis rank"
      },
      "benchmarks": {                      // derived ranks only, never raw benchmark values
        "source": "artificial-analysis",
        "matched": "Qwen3.5 9B",           // the entry it was matched to
        "of": 171,                         // how many models the source ranks
        "rank": { "chat": 74, "agent": 74 },
        "percentile": { "chat": 57, "agent": 57 }
      },
      "artifacts": [
        { "runtime": "llamacpp", "repo": "unsloth/Qwen3.5-9B-GGUF", "revision": "<commit sha>",
          "file": "Qwen3.5-9B-Q4_K_M.gguf", "quant": "Q4_K_M", "size_bytes": 5690000000,
          "sha256": "<64 hex>", "mmproj": "mmproj-F16.gguf", "mmproj_sha256": "<64 hex>", "mmproj_size_bytes": 920000000 },
        { "runtime": "llamacpp", "repo": "...", "revision": "<commit sha>", "file": "<first part>.gguf",
          "size_bytes": 36239364384,       // all parts together
          "parts": [ { "file": "...-00001-of-00002.gguf", "size_bytes": 0, "sha256": "<64 hex>" },
                     { "file": "...-00002-of-00002.gguf", "size_bytes": 0, "sha256": "<64 hex>" } ] },
        { "runtime": "ollama", "ref": "qwen3.5:9b", "size_bytes": 6100000000, "digest": "sha256:<64 hex>" },
        { "runtime": "sdcpp", "files": [ { "role": "diffusion", "repo": "...", "file": "...", "size_bytes": 0, "sha256": "..." } ] },
        { "runtime": "manual", "how": "pip install kokoro" }
      ],
      "links": { "huggingface": "https://huggingface.co/...", "ollama": "https://ollama.com/library/..." },
      "popularity": { "downloads": 2810395, "likes": 410 }
    }
  ],
  "dropped": [ ],                         // entries left out of this build, with the reason
  "reference": [                          // closed models: shown only as a point of comparison, never picked
    { "name": "Some hosted model", "creator": "...", "tasks": ["chat"], "quality": { "score": 99.0, "source": "artificial-analysis" } }
  ]
}
```

Rules the client and the website both follow:

- A model fits fully on a GPU when `size_bytes * 1.15 + 0.8 GB <= usable GPU memory`.
  Usable memory is free memory minus 1 GB on Windows and Linux; on Apple silicon the GPU may use
  about two thirds of unified memory (three quarters above 36 GB).
- A mixture-of-experts model that does not fit can still run with some expert layers in system RAM
  when `size_bytes <= usable GPU memory + half of system RAM`.
- Picks only ever come from `models` (open weights). Items in `reference` are comparison points.
- Scores are estimates until Home Plate measures the model on the machine.
- A split download (`parts`) is installed only when every part's sha256 matches, all from the same
  pinned `revision`. A mismatch anywhere stops the install and nothing is kept.
- Wherever ranks from `benchmarks` are shown, the attribution in `sources.artificial_analysis` is
  shown with them.
