# Results link format

`homeplate scan --open` and `homeplate pick --open` open the website with the results packed into
the URL fragment (`#r=...`). Browsers never send the fragment to a server, so the results stay on
the machine; the page decodes and draws them locally.

Encoding: JSON, then raw DEFLATE (no zlib header), then base64url without padding.

```jsonc
{
  "v": 1,
  "hw": { "gpu": "NVIDIA GeForce RTX 3090", "vram": 24.0, "usable": 16.9, "ram": 31.9, "os": "Windows 10" },
  "r": [
    // [task, model name, verdict, max context or null, speed or null, measured (1) or estimated (0), first reason]
    ["agent", "Qwen3-4B-Instruct-2507-Q8_0.gguf", "verified", 89088, 85.7, 1, "fits fully on the GPU: ..."]
  ]
}
```

Speed means tokens per second for text, times real time for speech, and seconds per image for
images. Verdicts: `verified`, `fits`, `fits_offload`, `fits_partial`, `cpu_only`, `ruled_out`,
`failed_probe`, `failed_to_load`, `not_runnable`.

Nothing in the link identifies the machine or the person: no file paths, user names, serial
numbers or hostnames.

Decode in a browser:

```js
const b64 = location.hash.slice(3).replace(/-/g, "+").replace(/_/g, "/");
const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
const json = await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).text();
const results = JSON.parse(json);
```
