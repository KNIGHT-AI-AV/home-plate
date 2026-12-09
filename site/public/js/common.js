// Shared page helpers: catalog loading (same origin, with a bundled fallback) and small DOM utilities.

export async function loadCatalog() {
  for (const url of ["/v1/catalog", "/data/catalog.json"]) {
    try {
      const r = await fetch(url, { headers: { accept: "application/json" } });
      if (!r.ok) continue;
      const cat = await r.json();
      if (Array.isArray(cat.models)) return { cat, live: url.startsWith("/v1") };
    } catch (e) {
      // try the next source
    }
  }
  return { cat: { models: [], tasks: {} }, live: false };
}

export function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else n.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) n.append(k.nodeType ? k : document.createTextNode(String(k)));
  return n;
}

export function gb(bytes) {
  return bytes ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : "";
}

// Short description of a download: size plus quantization, or which runtime it is for.
export function artLabel(a) {
  if (!a) return "manual setup";
  const kind = a.quant || (a.runtime === "ollama" ? "Ollama" : a.runtime === "sdcpp" ? "stable-diffusion.cpp" : a.runtime);
  return `${gb(a.size_bytes)} ${kind || ""}`.trim();
}

export function sourceLink(entry) {
  const l = entry.links || {};
  const href = l.huggingface || l.ollama;
  return href ? el("a", { href, rel: "noopener" }, l.huggingface ? "Hugging Face" : "Ollama") : null;
}

export function dataNote(cat, live) {
  const when = cat.generated_at ? new Date(cat.generated_at).toISOString().slice(0, 10) : "unknown date";
  return `Catalog of ${cat.models.length} open models, updated ${when}${live ? "" : " (bundled copy; the live catalog did not load)"}.`;
}
