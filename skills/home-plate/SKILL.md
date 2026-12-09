---
name: home-plate
description: Choose, install and start the local AI model that actually runs well on this machine for a task (chat, code, agents, embeddings, vision, images, video, speech, music, 3D). Use when code or a user needs a local model and the hardware is unknown, when someone asks which local model to run, when a local model is slow or will not load, or before hard-coding a model name into an app.
---

# Home Plate

Home Plate scans this machine, rules out models that cannot fit or cannot do the task, measures
the rest for real, and returns the best one with an OpenAI-compatible endpoint. Everything runs
locally; nothing about the machine is sent anywhere.

## Check it is installed

```
homeplate --version
```

If missing, the installers are at https://homeplate-app.pages.dev/install (Python 3.9+). Home Plate
is not on PyPI or npm. Ask before installing anything on someone's machine.

## Pick a model

```
homeplate pick --task <task> --json                       # scan, rule out, short real test (about a minute)
homeplate pick --task <task> --stop-after logic --json    # estimates only, no model loads, about a second
```

Tasks: chat, code, agent, embeddings, vision, text-to-image, image-edit, upscale, text-to-video,
image-to-video, speech-to-text, text-to-speech, music, 3d.

Read the JSON:

- `winner`: the pick, or null. `winner.launch.base_url` and `winner.launch.model` are the
  OpenAI-compatible endpoint. If `winner.launch.command` exists, the server is not running yet:
  start it with `homeplate serve --task <task>`.
- `verdict`: `verified` means measured and passed on this machine. `fits` and the other
  non-measured verdicts are estimates; say so when reporting them.
- `measured` holds real numbers (tokens per second, largest context that stays on the GPU);
  `estimated` holds calculations. Prefer measured numbers.
- `reasons` explains each decision in plain words. Quote them rather than inventing reasons.
- `ruled_out`: models that cannot work here, with the reason.
- `downloads`: catalog models that would fit but are not installed (estimates).

## Install the best fit

```
homeplate get --task <task> --dry-run --json   # what it would install: size, license, source
homeplate get --task <task> --yes              # install, verify every file's sha256, then test it
```

Show the person the size, license and source and get their agreement before running without
`--dry-run`; downloads can be many gigabytes. Home Plate only downloads from Hugging Face and the
Ollama library, refuses files whose hash does not match, and never overwrites or deletes models.
For tasks without an automatic path it returns `manual_steps`; relay them as they are.

## From code

- Python: `homeplate.ensure_model(task, start=True)` returns an endpoint with `ok`, `base_url`,
  `model`, `reason` and `stop()`. It never raises for "nothing suitable".
- JavaScript: `ensureModel({ task, start: true })` from the `homeplate` package, same shape.
- MCP: `homeplate mcp` serves the tools detect, pick, best_for_task, measure, install,
  catalog_search and validate over stdio. `install` downloads only with `confirm: true`.

## Planning for other machines

`best_for_task` (MCP) or the site's best-models page answers "what would run on a 12 GB card"
from the catalog alone, without scanning this machine.

## Do not

- Do not report an estimate as a measurement.
- Do not install without the person's agreement.
- Do not loop `pick` in check mode; each run loads models. Use `--stop-after logic` for repeated
  planning questions.
