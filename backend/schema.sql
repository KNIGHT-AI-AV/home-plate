-- Home Plate catalog service (Cloudflare D1)
CREATE TABLE IF NOT EXISTS sources (
  key TEXT PRIMARY KEY,           -- hf:<repo>, ollama:<ref>, aa:<board>
  fetched_at TEXT NOT NULL,
  ok INTEGER NOT NULL,
  error TEXT,
  data TEXT                       -- compact JSON; for aa:* only derived ranks, never raw scores
);
CREATE TABLE IF NOT EXISTS snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  generated_at TEXT NOT NULL,
  etag TEXT NOT NULL,
  n_models INTEGER,
  body TEXT NOT NULL,             -- the full catalog JSON served at /v1/catalog
  changes TEXT                    -- JSON list of {model_id, kind, fields} versus the previous snapshot
);
CREATE INDEX IF NOT EXISTS snapshots_generated ON snapshots(generated_at);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,
  fetched INTEGER,
  failed INTEGER,
  aa_calls INTEGER,
  snapshot_id INTEGER,
  note TEXT
);
