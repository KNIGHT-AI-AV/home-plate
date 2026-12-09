import { TIERS, VERDICT_WORDS, browserInflate, decodeFragment, estimateFromBrowser, rankForTier, tierById, tierFromScan, vendorName, verdictColor } from "./tiers.js";
import { artLabel, dataNote, el, loadCatalog, sourceLink } from "./common.js";
import { runBench } from "./bench.js";
import { busyButton, copyButton, explainDisabled, makeSwitch, nudgeOnDisabledClick } from "./buttons.js";

const GROUPS = [
  ["Text", ["chat", "code", "agent", "embeddings"]],
  ["Vision", ["vision"]],
  ["Image", ["text-to-image", "image-edit", "upscale"]],
  ["Video", ["text-to-video", "image-to-video"]],
  ["Audio", ["speech-to-text", "text-to-speech", "music"]],
  ["3D", ["3d"]],
];
const LABELS = {
  chat: "Chat and writing", code: "Coding help", agent: "Agents and tool use", embeddings: "Search and embeddings",
  vision: "Understand images and OCR", "text-to-image": "Make images", "image-edit": "Edit images", upscale: "Upscale images",
  "text-to-video": "Make video", "image-to-video": "Animate a photo", "speech-to-text": "Transcribe speech",
  "text-to-speech": "Read text aloud", music: "Make music", "3d": "Make 3D models",
};

// Task-first: nothing is chosen until the visitor picks (or a link or ?task= says so).
const params = new URLSearchParams(location.search);
const state = { task: LABELS[params.get("task")] ? params.get("task") : null, tier: "gpu8", cat: null, live: false, showBig: false };

function drawTasks() {
  const box = document.getElementById("tasks");
  box.replaceChildren();
  for (const [group, tasks] of GROUPS) {
    const chips = el("div", { class: "chips" });
    for (const t of tasks) {
      const b = el("button", { class: "chip", type: "button", "aria-pressed": String(t === state.task) }, LABELS[t]);
      b.addEventListener("click", () => {
        state.task = t;
        drawTasks();
        drawList();
        document.querySelector('#tasks .chip[aria-pressed="true"]')?.focus(); // keep keyboard focus after redraw
      });
      chips.append(b);
    }
    box.append(el("div", {}, el("div", { class: "group-name" }, group), chips));
  }
}

function drawTiers() {
  const sel = document.getElementById("tier");
  sel.replaceChildren(...TIERS.map((t) => el("option", { value: t.id }, t.label)));
  sel.value = state.tier;
  sel.addEventListener("change", () => { state.tier = sel.value; drawList(); });
}

function drawList() {
  const tier = tierById(state.tier);
  const list = document.getElementById("list");
  const copy = document.getElementById("copy");
  const reason = document.getElementById("copy-reason");
  if (!state.task) {
    document.getElementById("pick-title").textContent = "Best open models for your task";
    document.getElementById("cmd").textContent = "homeplate get --task ...";
    explainDisabled(copy, reason, "Pick a task type first (Step 1), then copy the command.");
    list.replaceChildren(el("p", { class: "muted" }, "Pick a task type in Step 1 to see the models that fit."));
    return;
  }
  explainDisabled(copy, reason, null);
  document.getElementById("pick-title").textContent = `Best open models for ${LABELS[state.task].toLowerCase()} on: ${tier.label}`;
  document.getElementById("cmd").textContent = `homeplate get --task ${state.task}`;
  if (!state.cat) return;
  const rows = rankForTier(state.cat, state.task, tier);
  const fitting = rows.filter((r) => r.fit.color !== "red");
  const tooBig = rows.filter((r) => r.fit.color === "red");
  const shown = fitting.slice(0, 8).concat(state.showBig ? tooBig.slice(0, 8) : []);
  const hidden = rows.length - fitting.length;
  list.replaceChildren(...shown.map(({ entry, fit }) => {
    const a = fit.artifact;
    const meta = [a ? artLabel(a) : "", entry.license || "license unknown"].filter(Boolean).join(" · ");
    const bench = entry.benchmarks?.rank?.[state.task] ? `Artificial Analysis rank ${entry.benchmarks.rank[state.task]} of ${entry.benchmarks.of}` : null;
    const how = fit.verdict === "manual" ? (entry.artifacts.find((x) => x.how) || {}).how : null;
    return el("div", { class: "row" },
      el("i", { class: `dot ${fit.color}`, title: VERDICT_WORDS[fit.verdict] || fit.verdict }),
      el("div", {},
        el("div", { class: "name" }, entry.name, entry.creator ? el("span", { class: "muted small" }, `  ${entry.creator}`) : null),
        el("div", { class: "why" }, how || fit.reason),
        bench ? el("div", { class: "why small" }, bench) : null),
      el("div", { class: "meta" }, meta, el("br"), sourceLink(entry)));
  }));
  if (!shown.length) list.append(el("p", { class: "muted" }, "Nothing in the catalog fits this machine for this task yet."));
  if (hidden > 0 && !state.showBig) list.append(el("p", { class: "small muted" }, `${hidden} more ${hidden === 1 ? "model is" : "models are"} too big for this machine. Turn on the switch above to see them.`));
}

async function browserSignals() {
  const s = { webgpu: false, deviceMemory: navigator.deviceMemory || null, cores: navigator.hardwareConcurrency || null };
  try {
    if (navigator.userAgentData?.getHighEntropyValues) {
      const ua = await navigator.userAgentData.getHighEntropyValues(["architecture", "platform"]);
      s.platform = ua.platform;
      s.architecture = ua.architecture;
    } else {
      s.platform = navigator.platform || "";
    }
  } catch (e) { /* not available */ }
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        s.webgpu = true;
        const info = adapter.info || {};
        s.gpuVendor = info.vendor || "";
        s.gpuDescription = [info.architecture, info.description].filter(Boolean).join(" ");
        s.integrated = /intel/i.test(info.vendor || "");
      }
    }
  } catch (e) { /* no WebGPU */ }
  return s;
}

async function estimate() {
  const s = await browserSignals();
  const est = estimateFromBrowser(s);
  const bits = [];
  if (s.cores) bits.push(`${s.cores} CPU threads`);
  if (s.deviceMemory) bits.push(`at least ${s.deviceMemory} GB memory (browsers cap this number)`);
  if (s.gpuVendor) bits.push(`graphics: ${vendorName(s.gpuVendor)}${s.gpuDescription ? ` (${s.gpuDescription})` : ""}`);
  const first = bits.join(", ") || "little hardware detail available";
  document.getElementById("est-text").textContent = `${first[0].toUpperCase()}${first.slice(1)}. ${est.notes.join(" ")}`;
  if (est.tier && !state.fromLink) {
    state.tier = est.tier.id;
    document.getElementById("tier").value = state.tier;
  }
  if (!s.webgpu) {
    explainDisabled(document.getElementById("bench-btn"), document.getElementById("bench-reason"),
      "Not available here: this browser does not offer WebGPU. The closest match above still works, or run homeplate scan --open for real numbers.");
  }
}

async function showLinkResults() {
  const m = location.hash.match(/^#r=([A-Za-z0-9_-]+)/);
  if (!m) return;
  let data;
  try {
    data = await decodeFragment(m[1], browserInflate);
  } catch (e) {
    return;
  }
  const hw = data.hw || {};
  document.getElementById("your-results").classList.remove("hidden");
  document.getElementById("rr-hw").textContent = [hw.gpu, hw.vram ? `${hw.vram} GB graphics memory${hw.usable ? ` (${hw.usable} GB free for models)` : ""}` : null,
    hw.ram ? `${hw.ram} GB RAM` : null, hw.os].filter(Boolean).join(" · ");
  const unit = (task) => (task === "speech-to-text" ? "x real time" : ["text-to-image", "image-edit", "text-to-video", "image-to-video"].includes(task) ? "s per image" : "tokens/s");
  document.getElementById("rr-list").replaceChildren(...data.r.map(([task, name, verdict, ctx, speed, measured, why]) =>
    el("div", { class: "row" },
      el("i", { class: `dot ${verdictColor(verdict)}` }),
      el("div", {},
        el("div", { class: "name" }, name, " ", el("span", { class: `tag ${measured ? "measured" : ""}` }, measured ? "measured" : "estimate")),
        el("div", { class: "why" }, `${LABELS[task] || task}: ${VERDICT_WORDS[verdict] || verdict}. ${why ? why[0].toUpperCase() + why.slice(1) : ""}`)),
      el("div", { class: "meta" }, speed != null ? `${speed} ${unit(task)}` : "", ctx ? el("br") : null, ctx ? `${Math.round(ctx / 1024)}K context` : ""))));
  const t = tierFromScan(hw);
  if (t) {
    state.tier = t.id;
    state.fromLink = true;
    document.getElementById("tier").value = t.id;
  }
  const firstTask = data.r[0]?.[0];
  if (firstTask && LABELS[firstTask]) state.task = firstTask;
}

const copyBtn = document.getElementById("copy");
copyButton(copyBtn, () => document.getElementById("cmd").textContent, document.getElementById("copy-status"));
nudgeOnDisabledClick(copyBtn, document.getElementById("copy-reason"));

const benchBtn = document.getElementById("bench-btn");
nudgeOnDisabledClick(benchBtn, document.getElementById("bench-reason"));
benchBtn.addEventListener("click", async () => {
  const out = document.getElementById("bench-out");
  try {
    const r = await busyButton(benchBtn, () => runBench(), { busyText: "Checking", doneText: "Checked", statusEl: out });
    if (r) out.textContent = `About ${r.gflops.toLocaleString()} GFLOPS in this browser tab (${r.className}). A rough class, not a model speed.`;
  } catch (e) {
    out.textContent = `The check could not run: ${e.message}`;
  }
});

makeSwitch(document.getElementById("show-big"), state.showBig, (on) => { state.showBig = on; drawList(); });

window.addEventListener("hashchange", async () => {
  await showLinkResults();
  drawTasks();
  drawList();
});

drawTiers();
await showLinkResults();
drawTasks();
drawList();
estimate();
const { cat, live } = await loadCatalog();
state.cat = cat;
state.live = live;
document.getElementById("data-note").textContent = dataNote(cat, live);
drawList();
