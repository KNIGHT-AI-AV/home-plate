# Where Home Plate comes from

## The question

"Which local model should I run on this computer?" Most answers come from spec sheets: a model's
parameter count, a quantization table and the size of a graphics card. Tools such as llmfit,
whichllm and llm-checker answer the question this way, and they're useful for a first pass.
Home Plate starts from the same question and adds two things: it measures on the machine itself,
and programs can ask it at runtime instead of hard-coding a model name.

## Lessons it was built around

Each of these came from running local models day to day on one workstation (Windows, RTX 3090,
32 GB of RAM). Each was a case where the obvious estimate was wrong.

**Context, not weights, decides whether a model fits.** A 27B model at 4-bit is about 17 GB and
fits a 24 GB card easily. With the model's default 262K context, the KV cache pushed the load to
about 35 GB. The runtime moved part of the model to the CPU without any error, and speed fell from
27 tokens per second to 1.4. Home Plate therefore plans memory at the context you need and reports
the largest context that stays fully on the GPU.

**Reported memory isn't real memory.** One runtime's own memory figure ran about 1.8 GB below what
the driver showed, because it leaves out the GPU context overhead. Home Plate reads the driver, and
it treats any estimate as an estimate until a load confirms it.

**The first run is a warm-up.** A cold first request includes loading the weights into GPU memory.
In one case that made a model look twenty times slower than it was. Home Plate discards the first
run of every speed test.

**Capabilities live in the chat template.** A model file can come with a template that has no
tool-calling section. The runtime then refuses tool calls, whatever the model card claims. Home
Plate reads the template from the GGUF header before it trusts a model with agent work.

**Trust the hash, not the label.** A model's internal name can differ from its published name, and
a model asked what it is will often answer wrongly. The file's SHA-256, compared with the hash the
source publishes, is the only reliable identity. Home Plate verifies every download this way and
can check existing files with `homeplate verify`.

**Test the operation, not the neighbor.** Several wrong conclusions came from reasoning about a
capability from an adjacent failure, when one direct check would have settled it. That's the
reason for the third stage, and for `homeplate validate`, which checks the fast check itself.

## Design choices that follow

- Three stages: scan, rule out, check. Each stage is cheaper than the next, so slow measurement is
  spent only on real candidates.
- Every number is marked measured or estimated, in every output.
- Decisions happen on the user's machine. The catalog is a plain download, and nothing about the
  machine is sent back.
- Benchmark sources are used for ranks only, with attribution, and never as a substitute for
  measuring on the machine.
- Downloads come only from the original sources, pinned to a revision and checked by hash.
