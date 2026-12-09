// Big display numerals for the accuracy page, counted from the same validation file the table uses.
const r = await fetch("/data/validation.json").then((x) => (x.ok ? x.json() : null)).catch(() => null);
const box = document.getElementById("big-stats");
if (box && r && Array.isArray(r.rows)) {
  const decided = r.rows.filter((x) => x.agree != null);
  const same = decided.filter((x) => x.agree).length;
  const add = (value, label, cls) => {
    const d = document.createElement("div");
    const n = document.createElement("span");
    n.className = `num ${cls}`;
    n.textContent = value;
    const l = document.createElement("span");
    l.className = "label";
    l.textContent = label;
    d.append(n, l);
    box.append(d);
  };
  add(String(r.rows.length), "checks compared", "c1");
  if (decided.length) add(`${same}/${decided.length}`, "same decision", "c3");
}
