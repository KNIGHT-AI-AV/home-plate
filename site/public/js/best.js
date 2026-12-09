import { TIERS, rankForTier } from "./tiers.js";
import { artLabel, dataNote, el, loadCatalog, sourceLink } from "./common.js";

const PER_TIER = 3;
const sel = document.getElementById("task");
const head = document.querySelector("#grid thead");
const body = document.querySelector("#grid tbody");

function cell(row) {
  if (!row) return el("td", { class: "muted" }, "-");
  const { entry, fit } = row;
  const a = fit.artifact;
  return el("td", {},
    el("i", { class: `dot ${fit.color}`, style: "display:inline-block;margin:0 6px 0 0" }),
    el("b", {}, entry.name),
    el("div", { class: "small muted" }, [artLabel(a), entry.license].filter(Boolean).join(" · ")),
    el("div", { class: "small" }, sourceLink(entry)));
}

function draw(cat) {
  const task = sel.value;
  head.replaceChildren(el("tr", {}, el("th", {}, "Machine"), el("th", {}, "Best"), el("th", {}, "Second"), el("th", {}, "Third")));
  body.replaceChildren(...TIERS.map((tier) => {
    const rows = rankForTier(cat, task, tier).filter((r) => r.fit.color === "green" || r.fit.color === "yellow" || r.fit.color === "grey");
    const cells = [];
    for (let i = 0; i < PER_TIER; i += 1) cells.push(cell(rows[i]));
    return el("tr", {}, el("th", {}, tier.label), ...cells);
  }));
  const url = new URL(location.href);
  url.searchParams.set("task", task);
  history.replaceState(null, "", url);
}

const { cat, live } = await loadCatalog();
const tasks = cat.tasks || {};
sel.replaceChildren(...Object.entries(tasks).map(([k, t]) => el("option", { value: k }, t.label)));
const want = new URLSearchParams(location.search).get("task");
if (want && tasks[want]) sel.value = want;
sel.addEventListener("change", () => draw(cat));
draw(cat);
document.getElementById("data-note").textContent = dataNote(cat, live);

const refBox = document.getElementById("ref");
const refs = cat.reference || [];
refBox.replaceChildren(...Object.entries(tasks).map(([k, t]) => {
  const names = refs.filter((r) => (r.tasks || []).includes(k)).slice(0, 3).map((r) => `${r.name} (${r.creator})`);
  return names.length ? el("p", {}, el("b", {}, `${t.label}: `), names.join(", ")) : null;
}).filter(Boolean));
if (!refBox.childElementCount) refBox.textContent = "No reference list in this catalog.";
