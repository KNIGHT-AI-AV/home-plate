# Home Plate

Home Plate finds the local AI model that actually runs best on your computer for what you want to
do, and tells you why. It doesn't guess from a spec sheet. It loads the likely candidates briefly and
measures them on your machine: real GPU memory, real speed and the largest context that stays on the
GPU, plus whether tool calls work. Apps and coding agents can ask it the same question at runtime
and get back an OpenAI-compatible endpoint.

Website: https://homeplate-app.pages.dev

```
$ homeplate pick --task chat

Home Plate pick: Chat and writing (chat)

  machine  NVIDIA GeForce RTX 3090, 8.8 GB usable: 9.8 GB free of 24.0 GB on NVIDIA GeForce RTX 3090 right now (other apps hold 14.2 GB), minus 1.0 GB headroom
  stages   scan > logic > fast check

  PICK     qwen3:4b  [runs well (measured)]
           - fits fully on the GPU: needs 4.0 GB at 8K context; you have 8.8 GB usable
           - largest context that fits: about 41K tokens (estimate)
           - measured 119.4 tokens/s (warm, run 1 discarded)
           - largest safe context: 41K tokens (solved from the real KV size)
  use it   http://127.0.0.1:8080/v1  model=qwen3:4b
           llama-server -m "<qwen3:4b weight file>" -c 32768 -ngl 999 --host 127.0.0.1 --port 8080 -np 1

  Also considered
    Qwen3.6-35B-A3B-UD-IQ4_NL_XL.gguf: runs well (measured), 2.0 tok/s measured
    Qwen3-4B-Instruct-2507-Q8_0.gguf: should run (estimate), ~102.5 tok/s est.
    qwen3:4b-instruct-2507-q4_K_M: should run (estimate), ~147.0 tok/s est.
    qwen3:1.7b: should run (estimate), ~203.4 tok/s est.

  Ruled out (no test needed)
    translategemma:4b: special-purpose model (translation, guard, embedding or similar), not a general assistant

  Could install (estimates)
    Qwen3.5 9B  6.1 GB, apache-2.0, should run (estimate)
    Gemma 4 12B  6.9 GB, apache-2.0, should run (estimate)
    Qwen3 VL 8B Instruct  5.8 GB, apache-2.0, should run (estimate)
    Ministral 3 8B  5.6 GB, apache-2.0, should run (estimate)
    Qwen3.5 4B  4.2 GB, apache-2.0, should run (estimate)
    install the best one:  homeplate get --task chat

  done in 277.9 s
```

Real output from a Windows PC with an RTX 3090 while other apps held 14 GB of its memory. Paths are shortened.

![homeplate pick on an Apple M3 Mac with 8 GB of memory](docs/images/pick-mac.png)

The same command on an Apple M3 Mac with 8 GB of memory and one small model in Ollama.


## Install

Windows (PowerShell):

```
irm https://homeplate-app.pages.dev/install.ps1 | iex
```

macOS and Linux:

```
curl -fsSL https://homeplate-app.pages.dev/install.sh | sh
```

![Installing on a fresh Ubuntu 24.04 system that has no pip](docs/images/install-linux.png)

On a fresh Ubuntu 24.04 system with no pip, the installer checks the download and puts in the
single-file build. Paths are shortened.

Every release file, with its SHA-256, is on the [download page](https://homeplate-app.pages.dev/download/)
and attached to each GitHub release: the Python wheel for `uv tool install`, `pipx install` or
`pip install`, a single `homeplate.pyz` file you can run with `python homeplate.pyz`, and the
JavaScript package. Home Plate is not published on PyPI or npm, so install it from there.

Home Plate needs Python 3.9 or newer and nothing else. The installers download the latest wheel,
check it against the published SHA-256, then install it with uv or pipx if you have them and pip
otherwise. When none of those can install it (a stock Linux system often has no pip),
the macOS and Linux installer puts Home Plate in `~/.local/bin` as one self-contained file instead.
The installers need no administrator rights and
change no system settings. Release builds are not code-signed; each release lists SHA-256 checksums
for every file.

To uninstall, run `uv tool uninstall homeplate`, `pipx uninstall homeplate` or
`pip uninstall homeplate`, or delete `~/.local/bin/homeplate` if you have the single-file install.
Settings, the catalog copy and saved results are in the `.homeplate` folder in your home folder.

To run models, Home Plate uses what you already have: Ollama, llama.cpp, LM Studio or MLX for text;
stable-diffusion.cpp, ComfyUI or diffusers for images; faster-whisper, whisper.cpp or onnx-asr for
speech to text; Kokoro or Piper for speech. It installs model files, not engines.

## What it does

| Command | What it does |
|---|---|
| `homeplate scan` | Lists your OS, CPU, RAM, GPU and free GPU memory, plus installed runtimes and models. Loads nothing. |
| `homeplate pick --task chat` | Scans, rules out what can't work, measures the rest, and ranks them with reasons. |
| `homeplate plan --task chat` | Estimates only, with no model loaded. About a second. |
| `homeplate get --task code` | Installs the best open model for a task that fits your machine, checks every file's hash, then tests it. |
| `homeplate serve --task chat` | Starts an OpenAI-compatible server for the pick. |
| `homeplate validate` | Compares the fast check against a full, slow measurement on your machine. |
| `homeplate catalog search whisper` | Searches the model catalog. |
| `homeplate mcp` | Runs an MCP server so coding agents can use all of the above as tools. |

Every command takes `--json`. Add `--open` to `scan` or `pick` to see the results on the website.
The results travel in the link's `#` fragment, which browsers never send to the server.

Tasks: `chat`, `code`, `agent`, `embeddings`, `vision`, `text-to-image`, `image-edit`, `upscale`,
`text-to-video`, `image-to-video`, `speech-to-text`, `text-to-speech`, `music`, `3d`.

## How it decides

1. **Scan.** Reads the hardware and finds installed runtimes and model files, including models
   inside Ollama's store and Hugging Face's cache. It reads each GGUF header for its architecture,
   layer count, attention layout and chat template.
2. **Rule out.** Works out memory for each model: weights, the KV cache at the context you need,
   and the driver's own overhead. It drops what can't fit or can't do the task. For example, a model
   whose chat template has no tool-calling section can't run agent work, whatever its card says.
   Mixture-of-experts models that don't fit get a plan that keeps some expert layers in system RAM.
3. **Check.** Loads the top candidates for about 30 to 60 seconds each. It records real GPU memory
   at one context and the largest context that stays fully on the GPU. It measures warm speed with
   the first run discarded, then runs one tool call and one small quality question. Image models
   make a small image; speech models transcribe a short clip. A wrong answer gets one second
   question before it counts against a model. A thinking model that runs out of room before
   answering is marked "not checked", not failed. If a candidate fails, the next one is checked,
   so one bad model can't hand the pick to a slow one.

`pick` runs all three stages. `--stop-after scan` or `--stop-after logic` stops earlier. Every
number in the output is marked as measured or estimated.

## Is the fast check right?

`homeplate validate` runs the slow version on the same machine: a search for the exact largest
context, five long speed runs, three tool tests and five quality questions per model. It then
compares. Results on one Windows PC with an RTX 3090 (24 GB) and 32 GB of RAM:

| Model | Largest context on GPU, fast / full | Speed, fast / full (tokens/s) | Speed error |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 Q8_0 | 90,112 / 90,112 | 95.3 / 72.7 | +31.1% |
| qwen3:4b-instruct-2507 (Q4_K_M) | 103,424 / 103,424 | 118.4 / 108.7 | +8.9% |
| qwen3:4b | 99,328 / 99,328 | 132.8 / 125.4 | +5.9% |
| qwen3:1.7b | 40,960 / 40,960 | 226.3 / 208.2 | +8.7% |
| Qwen3.6-35B-A3B (mixture of experts) | 8 / 7 expert layers on CPU | 17.6 / 29.2 | -39.7% |

| Speech model (CPU only) | Speed, fast / full (times real time) | Word error rate, fast / full |
|---|---|---|
| parakeet-tdt-0.6b-v3 (ONNX) | 6.7 / 4.5 | 0.0 / 0.019 |
| faster-whisper tiny | 5.6 / 11.8 | 0.0 / 0.019 |
| faster-whisper small.en | 1.3 / 2.4 | 0.0 / 0.019 |
| faster-whisper large-v3 | 0.1 / 0.5 | 0.0 / 0.0 |

What this shows:

- The fast check found the exact same largest context as the full search for every dense model.
- It picked the same model as the full measurement for chat, agents and speech to text.
- Its speed numbers are rough. They came within 10% for three of the five text models, but were 31%
  high for one and 40% low for the mixture-of-experts model.
- The full measurement took 46 to 494 seconds per model; the fast check took 7 to 174.

Speech was tested on the CPU only. On the CPU, a model slower than real time is marked down, so the
pick there was parakeet rather than the most accurate Whisper model. The full table, including tool
and quality results, is on the website's accuracy page.

## Installing models

`homeplate get --task <task>` (or `pick --install`) installs the best open model that fits:

- Downloads come only from Hugging Face and the Ollama library, pinned to a specific revision.
- Every file's SHA-256 must match the hash the source publishes, or the install stops and nothing
  is kept. Split downloads are checked part by part.
- It checks free disk space first, and shows the size, license and source before asking. `--yes`
  skips the question; `--dry-run` only shows the plan; `--max-gb` caps the download size.
- It respects `OLLAMA_MODELS` and never overwrites or deletes existing files.
- After installing, it runs the stage 3 check. If the model fails, it tries the next one.

Tasks with no automatic install path (for example video and 3D) get honest manual steps instead.

## For apps and agents

Python:

```python
import homeplate

with homeplate.ensure_model("chat", start=True) as ep:
    if ep.ok:
        print(ep.base_url, ep.model)   # use with any OpenAI-compatible client
    else:
        print("no local model:", ep.reason)   # fall back to whatever you use otherwise
```

JavaScript (calls the installed `homeplate` command):

```js
import { ensureModel } from "homeplate";
const ep = await ensureModel({ task: "agent", start: true });
```

`ensure_model` and `ensureModel` never fail with an error just because nothing fits; they return
`ok: false` with a reason. Runnable examples are in `examples/`.

MCP: `homeplate mcp` serves the tools `detect`, `pick`, `best_for_task`, `measure`, `install`,
`catalog_search` and `validate` over stdio. `install` only downloads when called with
`confirm: true`.

For coding agents there is a skill file at `skills/home-plate/SKILL.md`, notes in `AGENTS.md`,
and a plain-text summary at https://homeplate-app.pages.dev/llms.txt.

## Privacy

Home Plate decides on your computer. It downloads the model catalog with a plain request that
carries no query string and nothing about your machine. It never sends your hardware details, your
model list or anything that identifies you. There is no telemetry.

The only other network traffic is the downloads you ask for. The catalog refreshes itself when the
local copy is more than a week old. Turn that off with
`homeplate config set catalog_auto_update false` or the `HOMEPLATE_OFFLINE=1` environment variable.

The website works the same way. It has no analytics, no cookies and no trackers. The optional
"Check my machine" test runs in your browser tab, and its result stays there.

## Why Python

Home Plate is plain Python with no dependencies outside the standard library:

- Most of the engines it drives (faster-whisper, diffusers, onnx-asr, Kokoro, MLX) are Python
  packages. A Python tool can find and test them directly.
- Python ships with macOS and most Linux systems and is one installer away on Windows. uv and pipx
  install a tool like this in one line.
- With no compiled parts, one wheel covers Windows, macOS and Linux on every CPU type. There is
  nothing to build or sign per platform.
- JavaScript apps use a small package that calls the command line, so there is one implementation
  of the logic, not two.

A single compiled binary in Go or Rust would start faster. But it would still need Python to test
speech and image engines, and it would need separate builds for every operating system and chip.

## Settings

`homeplate config show` prints the settings file. Useful keys:

- `model_dirs`: extra folders to scan.
- `install_dir`: where `get` saves GGUF files.
- `llama_server`, `sd_cli`, `whisper_cpp`, `comfyui_path`: tool locations, if they aren't on your PATH.
- `catalog_auto_update`: true or false.

The matching environment variables (for example `HOMEPLATE_MODEL_DIRS`) override the file.

## Limits

- It has been tested end to end on Windows 10 with an NVIDIA card. On an Apple M3 Mac, the
  installer, scan and a measured pick through Ollama were tested; image models, speech models and
  llama.cpp were not. The Linux installer, scan and catalog planning were tested on Ubuntu 24.04
  without a GPU. The AMD (ROCm) and Linux GPU paths have unit tests but have not yet run on real
  machines.
- Speed from the fast check is rough (see above). Context limits and picks matched the full
  measurement in every case tested.
- Quality scores are estimates from the catalog, adjusted by public benchmark ranks. The quality
  check only catches models that are clearly broken; it doesn't rank close competitors.
- Speech engines were tested on the CPU only.
- Release builds are not code-signed.

## Data sources

Benchmark ranks derived from [Artificial Analysis](https://artificialanalysis.ai). Only derived
ranks are stored, never their raw benchmark values. Model files, sizes, hashes and licenses come
from [Hugging Face](https://huggingface.co) and the [Ollama library](https://ollama.com/library).

## License

MIT. See `LICENSE`.
