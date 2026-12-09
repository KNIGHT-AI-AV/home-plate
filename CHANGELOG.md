# Changelog

## 0.1.0

First release.

- `scan`: OS, CPU, RAM, GPU and free GPU memory (NVIDIA, AMD, Apple silicon), plus installed
  runtimes and models across Ollama, llama.cpp, LM Studio, MLX, ComfyUI, stable-diffusion.cpp,
  diffusers, faster-whisper, whisper.cpp, onnx-asr, Kokoro and Piper.
- `pick`: three stages (scan, rule out, check) for 14 task types, with reasons, and every number
  marked measured or estimated.
- `get` and `pick --install`: installs the best open model for a task from Hugging Face or the
  Ollama library. Every file is checked against its published SHA-256, and the model is tested
  after it installs.
- `validate`: compares the fast check with a full measurement on your machine.
- `serve`: an OpenAI-compatible server for the pick.
- `mcp`: an MCP server for coding agents.
- Python (`ensure_model`, `pick_model`) and JavaScript (`ensureModel`, `pickModel`) interfaces.
- Website with the best open models by task and machine class, a results view for `--open`, and an
  optional in-browser graphics check. No analytics, no cookies and no trackers.
- Builds are not code-signed. Checksums for every file are in `SHA256SUMS`.
- Home Plate is not published on PyPI or npm. The installers and `self-update` download the latest
  wheel from the download page and install it only if it matches `SHA256SUMS`. The JavaScript
  package is a release file too.
- Models that Ollama lists but whose files can't be read (Ollama running as its own user on Linux,
  for example) are still found, with their memory needs taken from Ollama's model details.
- No command runs through a shell. The JavaScript and Python interfaces and the MCP tools check
  task names and numbers before anything starts, and Windows `.cmd` and `.bat` files are refused.
- A thinking model that runs out of room before answering the quality question counts as not
  checked rather than failed, a wrong answer gets one second question, and a failed candidate no
  longer ends the search.
