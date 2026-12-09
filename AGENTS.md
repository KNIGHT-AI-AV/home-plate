# AGENTS.md

Notes for coding agents working in this repository, and for agents that use Home Plate from other
projects.

## Using Home Plate from another project

When an app needs a local model, do not hard-code a model name. Ask Home Plate at runtime:

- Python: `homeplate.ensure_model("chat", start=True)`; check `ep.ok`, then use `ep.base_url` and
  `ep.model` with any OpenAI-compatible client. Fall back when `ep.ok` is false.
- JavaScript: `ensureModel({ task: "chat", start: true })` from the `homeplate` package.
- Shell: `homeplate pick --task chat --json`.
- MCP: `homeplate mcp`.

Verdicts marked `verified` were measured on the machine; everything else is an estimate. Report
them that way. Get the person's agreement before `homeplate get` downloads a model. See
`skills/home-plate/SKILL.md` for the full guide and `site/public/llms.txt` for a short summary.

## Working on this repository

Layout:

- `src/homeplate/`: the client (Python 3.9+, standard library only). Stages: `hardware.py` and
  `runtimes/` (scan), `logic.py` (rule out and estimate), `evaluate.py` (short real checks),
  `pick.py` (ranking), `install.py` (verified downloads), `validate.py` (fast check against full
  measurement), `mcp_server.py`, `cli.py`.
- `catalog/curated.json`: the hand-kept model list. `backend/`: the Cloudflare Worker that joins it
  with Hugging Face, the Ollama library and Artificial Analysis into the published catalog.
- `site/`: the static website and its catalog proxy. `sdk/js/`: the JavaScript package.

Rules:

- The client must not send hardware details, model lists or identifiers anywhere. The only network
  calls are the catalog GET (no query string) and downloads the person asked for.
- No new runtime dependencies in the client. Optional engines are found, not required.
- Store only derived ranks from Artificial Analysis, never raw benchmark values, and keep the
  attribution wherever ranks are shown.
- Do not recommend models whose license forbids normal use, and keep models from Meta out of the
  recommended defaults.
- Keep estimates and measurements apart in every output.

Tests:

```
python -m unittest discover -s tests            # client
cd backend && npm test                          # catalog Worker
cd site && npm test                             # site logic, proxy, page checks
cd sdk/js && npm test                           # JavaScript package
```

After changing the catalog or the fit rules, regenerate the site fixture with
`python site/tests/gen_py_fixture.py` so the site and the client stay in agreement.

Release files:

```
python scripts/build_release.py      # dist/: wheel, sdist, homeplate.pyz, homeplate-js.tgz, installers, SHA256SUMS
python scripts/stage_site.py         # copies them into the site: installers at the root, the rest under /download/
```

Home Plate is not published on PyPI or npm. The installers and `homeplate self-update` download the
latest wheel from the site's /download/ folder and check it against SHA256SUMS before installing.
