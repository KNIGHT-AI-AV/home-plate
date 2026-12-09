// Machine tiers and the fit rules the site uses. The same rules as the Home Plate client's
// catalog-only planning (logic.suggest_downloads and mcp_server.tier_hardware), so the site and the
// command line agree. Everything here runs in the browser; nothing is sent anywhere.

export const GB = 1024 ** 3;
export const HEADROOM_GB = 1.0;

export const TIERS = [
  { id: "cpu16", label: "No GPU, 16 GB RAM", short: "CPU only", kind: "cpu", ram: 16 },
  { id: "gpu8", label: "8 GB graphics card", short: "8 GB GPU", kind: "gpu", vram: 8, ram: 16 },
  { id: "gpu12", label: "12 GB graphics card", short: "12 GB GPU", kind: "gpu", vram: 12, ram: 32 },
  { id: "gpu16", label: "16 GB graphics card", short: "16 GB GPU", kind: "gpu", vram: 16, ram: 32 },
  { id: "gpu24", label: "24 GB graphics card", short: "24 GB GPU", kind: "gpu", vram: 24, ram: 32 },
  { id: "mac16", label: "Apple silicon, 16 GB", short: "Mac 16 GB", kind: "apple", mem: 16 },
  { id: "mac32", label: "Apple silicon, 32 GB", short: "Mac 32 GB", kind: "apple", mem: 32 },
  { id: "mac64", label: "Apple silicon, 64 GB", short: "Mac 64 GB", kind: "apple", mem: 64 },
];

export function tierById(id) {
  return TIERS.find((t) => t.id === id) || null;
}

// GPU memory a model may use, in GB. Apple lets the GPU use about two thirds of unified memory
// (three quarters above 36 GB) by default.
export function usableGB(tier) {
  if (tier.kind === "gpu") return Math.max(0, tier.vram - HEADROOM_GB);
  if (tier.kind === "apple") return Math.max(0, tier.mem * (tier.mem <= 36 ? 0.67 : 0.75) - HEADROOM_GB);
  return 0;
}

export function ramGB(tier) {
  return tier.kind === "apple" ? tier.mem : tier.ram;
}

const sized = (e) => (e.artifacts || []).filter((a) => a.size_bytes && a.runtime !== "manual");

// green: fits on the GPU with room for context; yellow: runs with part in system RAM (or on CPU);
// red: too big; grey: needs manual setup, size not known.
export function fitFor(entry, tier) {
  const arts = sized(entry);
  const usable = usableGB(tier) * GB;
  const ram = ramGB(tier) * GB;
  if (!arts.length) {
    return { color: "grey", verdict: "manual", artifact: null, reason: "Needs manual setup; see the model page." };
  }
  const fits = arts.filter((a) => a.size_bytes * 1.15 + 0.8 * GB <= usable);
  if (fits.length) {
    const a = fits.reduce((x, y) => (y.size_bytes > x.size_bytes ? y : x));
    return { color: "green", verdict: "fits", artifact: a,
      reason: `Fits in ${usableGB(tier).toFixed(1)} GB of GPU memory with room for context.` };
  }
  const smallest = arts.reduce((x, y) => (y.size_bytes < x.size_bytes ? y : x));
  if (smallest.size_bytes <= usable + ram * 0.5) {
    const moe = entry.active_b && entry.params_b && entry.active_b / entry.params_b <= 0.25;
    const where = tier.kind === "cpu" ? "Runs on the CPU, slower" : "Runs with part of it in system RAM, slower";
    return { color: "yellow", verdict: tier.kind === "cpu" ? "cpu_only" : "fits_offload", artifact: smallest,
      reason: `${where}${moe ? `; only ${entry.active_b}B parameters are active per token, so the slowdown is smaller` : ""}.` };
  }
  return { color: "red", verdict: "too_big", artifact: smallest,
    reason: `The smallest download is ${(smallest.size_bytes / GB).toFixed(1)} GB, more than this machine can hold.` };
}

export function scoreFor(entry, task) {
  const q = entry.quality || {};
  return (q.per_task && q.per_task[task] != null) ? q.per_task[task] : (q.score ?? 0);
}

const ORDER = { green: 0, yellow: 1, grey: 2, red: 3 };

// Catalog models for a task on a tier, best first: fit color, then quality, then bigger file.
export function rankForTier(catalog, task, tier) {
  const rows = (catalog.models || [])
    .filter((e) => (e.tasks || []).includes(task) && e.open_weight !== false)
    .map((e) => ({ entry: e, fit: fitFor(e, tier), score: scoreFor(e, task) }));
  rows.sort((a, b) => ORDER[a.fit.color] - ORDER[b.fit.color] || b.score - a.score
    || (b.fit.artifact?.size_bytes || 0) - (a.fit.artifact?.size_bytes || 0));
  return rows;
}

// The closest tier for real hardware from a results link (hw: {gpu, vram, usable, ram, os}).
export function tierFromScan(hw) {
  if (!hw) return null;
  const gpu = String(hw.gpu || "");
  const os = String(hw.os || "");
  if (/apple|m\d( (pro|max|ultra))?\b/i.test(gpu) || (/mac|darwin/i.test(os) && /arm|apple/i.test(gpu + os))) {
    const mem = hw.ram || hw.vram || 16;
    return nearest(TIERS.filter((t) => t.kind === "apple"), (t) => t.mem, mem);
  }
  if (hw.vram) return nearest(TIERS.filter((t) => t.kind === "gpu"), (t) => t.vram, hw.vram);
  return tierById("cpu16");
}

// Largest tier not above the value (falls back to the smallest).
function nearest(list, key, value) {
  const ok = list.filter((t) => key(t) <= value + 0.5);
  return ok.length ? ok[ok.length - 1] : list[0];
}

// A guess from what the browser reveals: graphics vendor (WebGPU), memory hint and platform.
// Browsers do not report graphics memory, so for a separate GPU this can only say "a GPU of unknown
// size"; the person confirms the size, or runs `homeplate scan --open` for real numbers.
export function estimateFromBrowser(s) {
  const out = { tier: null, confidence: "low", notes: [] };
  const vendor = String(s.gpuVendor || "").toLowerCase();
  const desc = String(s.gpuDescription || "").toLowerCase();
  const platform = String(s.platform || "").toLowerCase();
  const arch = String(s.architecture || "").toLowerCase();
  const apple = vendor === "apple" || (platform.includes("mac") && (arch === "arm" || desc.includes("apple")));
  if (apple) {
    out.tier = tierById("mac16");
    out.notes.push("Apple silicon detected. Browsers cap the memory they report, so pick your Mac's memory size below.");
    out.confidence = "medium";
    return out;
  }
  if (!s.webgpu) {
    out.tier = tierById("cpu16");
    out.notes.push("This browser does not expose WebGPU, so the graphics card is unknown. Pick it below if you have one.");
    return out;
  }
  if (/nvidia|amd|ati|radeon|geforce|rtx|gtx/.test(vendor + " " + desc)) {
    out.tier = tierById("gpu8");
    out.notes.push(`${vendorName(s.gpuVendor) || "A"} graphics card detected. Browsers do not report its memory, so choose the size below.`);
    return out;
  }
  if (/intel/.test(vendor) || s.integrated) {
    out.tier = tierById("cpu16");
    out.notes.push("Integrated graphics detected; local models will mostly run on the CPU.");
    out.confidence = "medium";
    return out;
  }
  out.tier = tierById("cpu16");
  out.notes.push("Graphics hardware could not be identified.");
  return out;
}

export function vendorName(v) {
  const k = String(v || "").toLowerCase();
  return { nvidia: "NVIDIA", amd: "AMD", ati: "AMD", intel: "Intel", apple: "Apple", qualcomm: "Qualcomm", arm: "Arm" }[k] || v || "";
}

// Decode a results link fragment (raw DEFLATE, base64url). `inflate` turns bytes into text, so the
// same code runs in the browser (DecompressionStream) and in tests (node:zlib).
export async function decodeFragment(frag, inflate) {
  const b64 = frag.replace(/-/g, "+").replace(/_/g, "/");
  const bin = typeof atob === "function" ? atob(b64 + "=".repeat((4 - (b64.length % 4)) % 4)) : Buffer.from(b64, "base64").toString("binary");
  const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
  const data = JSON.parse(await inflate(bytes));
  if (data.v !== 1 || !Array.isArray(data.r)) throw new Error("not a Home Plate results link");
  return data;
}

export async function browserInflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Response(stream).text();
}

export const VERDICT_WORDS = {
  verified: "runs well (measured)", fits: "should run (estimate)", fits_offload: "runs, partly in system RAM",
  fits_partial: "runs slowly (split CPU and GPU)", cpu_only: "runs on CPU only", ruled_out: "will not run well",
  failed_probe: "loaded but failed a check", failed_to_load: "failed to load", not_runnable: "no runtime for it",
  too_big: "too big for this machine", manual: "manual setup",
};

export function verdictColor(v) {
  if (v === "verified" || v === "fits") return "green";
  if (v === "fits_offload" || v === "fits_partial" || v === "cpu_only" || v === "experimental") return "yellow";
  if (v === "manual" || v === "unknown" || v === "not_runnable") return "grey";
  return "red";
}
