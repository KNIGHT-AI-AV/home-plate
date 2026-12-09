// Download page: list the release files from version.json and SHA256SUMS. Text only goes in
// through textContent; nothing is sent anywhere.
const WHAT = [
  [/^install\.ps1$/, "Windows installer (PowerShell)"],
  [/^install\.sh$/, "macOS and Linux installer"],
  [/\.whl$/, "Python package for uv, pipx or pip, any operating system"],
  [/^homeplate\.pyz$/, "Single file: run it with Python 3.9 or newer"],
  [/^homeplate-js\.tgz$/, "JavaScript package"],
  [/\.tar\.gz$/, "Source code"],
];
const ORDER = [/^install\.ps1$/, /^install\.sh$/, /\.whl$/, /^homeplate\.pyz$/, /^homeplate-js\.tgz$/, /\.tar\.gz$/];

/** Lines of SHA256SUMS as [hash, name]; anything else (an error page, say) is ignored. */
export function parseSums(text) {
  const out = [];
  for (const line of String(text || "").split("\n")) {
    const m = line.trim().match(/^([0-9a-f]{64})\s+\*?([A-Za-z0-9._+-]+)$/);
    if (m) out.push([m[1], m[2]]);
  }
  const rank = (n) => { const i = ORDER.findIndex((r) => r.test(n)); return i < 0 ? ORDER.length : i; };
  return out.sort((a, b) => rank(a[1]) - rank(b[1]));
}

export function describe(name) {
  return (WHAT.find(([r]) => r.test(name)) || [null, ""])[1];
}

function cell(row, text, cls) {
  const td = document.createElement("td");
  if (cls) {
    const c = document.createElement("code");
    c.className = cls;
    c.textContent = text;
    td.append(c);
  } else td.textContent = text;
  row.append(td);
  return td;
}

async function load() {
  const body = document.querySelector("#files tbody");
  const note = document.getElementById("files-note");
  if (!body || !note) return;
  const get = (url, kind) => fetch(url).then((r) => (r.ok ? r[kind]() : null)).catch(() => null);
  const [ver, sums] = await Promise.all([get("/download/version.json", "json"), get("/download/SHA256SUMS", "text")]);
  const files = parseSums(sums);
  if (!files.length) {
    note.textContent = "The file list could not be loaded. SHA256SUMS lists every file.";
    return;
  }
  if (ver && typeof ver.version === "string") document.getElementById("release-title").textContent = "Version " + ver.version;
  for (const [hash, name] of files) {
    const tr = document.createElement("tr");
    const a = document.createElement("a");
    a.href = "/download/" + encodeURIComponent(name);
    a.textContent = name;
    a.setAttribute("download", "");
    const td = document.createElement("td");
    td.append(a);
    tr.append(td);
    cell(tr, describe(name));
    cell(tr, hash, "hash");
    body.append(tr);
  }
  note.textContent = "Also here: version.json, which the self-update command reads.";
}

if (typeof document !== "undefined") load();
