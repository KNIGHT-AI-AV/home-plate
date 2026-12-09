import { el } from "./common.js";

// site/public/data/validation.json is written from a `homeplate validate --json` run:
// { machine: "...", generated_at: "...", rows: [{ model, kind, metric, fast, full, error_pct, agree }], summary: "..." }
const r = await fetch("/data/validation.json").then((x) => (x.ok ? x.json() : null)).catch(() => null);
const head = document.querySelector("#val thead");
const body = document.querySelector("#val tbody");
if (!r || !Array.isArray(r.rows)) {
  document.getElementById("summary").textContent = "No validation results published yet.";
} else {
  document.getElementById("machine").textContent = `Machine: ${r.machine}. Run on ${String(r.generated_at || "").slice(0, 10)}.`;
  head.replaceChildren(el("tr", {}, ...["Model", "What", "Fast check", "Full measurement", "Difference", "Same decision?"].map((h) => el("th", {}, h))));
  body.replaceChildren(...r.rows.map((x) => el("tr", {},
    el("td", {}, x.model), el("td", {}, x.metric), el("td", {}, String(x.fast ?? "-")), el("td", {}, String(x.full ?? "-")),
    el("td", {}, x.error_pct == null ? "-" : `${x.error_pct > 0 ? "+" : ""}${x.error_pct}%`),
    el("td", {}, x.agree == null ? "-" : x.agree ? "yes" : "no"))));
  document.getElementById("summary").textContent = r.summary || "";
}
