// Button feedback shared by every page. No dependencies: CSS does the motion, and
// prefers-reduced-motion turns it into instant state changes (see site.css). Every state change is
// also written as text, so motion never carries meaning on its own.

const CHECK = '<svg class="ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3.2 3L13 4.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const SPIN = '<span class="spin" aria-hidden="true"></span>';

// Icons are fixed markup; label text always goes in through textContent.
function show(btn, icon, text) {
  btn.innerHTML = icon;
  const t = document.createElement("span");
  t.textContent = text;
  btn.append(t);
}
const saveLabel = (btn) => [...btn.childNodes].map((n) => n.cloneNode(true));
const restoreLabel = (btn, nodes) => btn.replaceChildren(...nodes.map((n) => n.cloneNode(true)));

export const reducedMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

/** A light tap on phones that support it, on success and on error. */
export function haptic(kind = "success") {
  try {
    navigator.vibrate?.(kind === "error" ? [12, 40, 12] : 10);
  } catch (e) { /* not supported */ }
}

function say(statusEl, text) {
  if (statusEl) statusEl.textContent = text;
}

function shake(btn) {
  btn.classList.remove("shake");
  void btn.offsetWidth; // restart the animation
  btn.classList.add("shake");
}

/**
 * Spinner, then check. The button locks while `work()` runs, so it cannot be pressed twice.
 * Success shows a check for about 600 ms; failure restores the label and puts the error in
 * `statusEl`. Returns whatever `work()` returned, or throws its error after showing it.
 */
export async function busyButton(btn, work, { busyText = "Working", doneText = "Done", statusEl = null } = {}) {
  if (btn.getAttribute("aria-busy") === "true" || btn.getAttribute("aria-disabled") === "true") return undefined;
  const label = saveLabel(btn);
  const width = btn.offsetWidth;
  btn.style.minWidth = `${width}px`;
  btn.setAttribute("aria-busy", "true");
  btn.disabled = true;
  btn.classList.add("is-busy");
  show(btn, SPIN, busyText);
  say(statusEl, `${busyText}...`);
  try {
    const out = await work();
    btn.classList.replace("is-busy", "is-done");
    show(btn, CHECK, doneText);
    haptic("success");
    await wait(600);
    return out;
  } catch (e) {
    haptic("error");
    say(statusEl, e?.message || String(e));
    shake(btn);
    throw e;
  } finally {
    btn.classList.remove("is-busy", "is-done");
    restoreLabel(btn, label);
    btn.disabled = false;
    btn.removeAttribute("aria-busy");
    btn.style.minWidth = "";
  }
}

/** "Copied": the label becomes "Copied" with a check for about 1.5 s, announced politely. */
export function copyButton(btn, getText, statusEl = null) {
  const label = btn.textContent;
  let timer = null;
  btn.addEventListener("click", async () => {
    if (btn.getAttribute("aria-disabled") === "true") return;
    try {
      await navigator.clipboard.writeText(getText());
      btn.classList.add("is-done");
      show(btn, CHECK, "Copied");
      say(statusEl, "Copied to the clipboard.");
      haptic("success");
    } catch (e) {
      shake(btn);
      haptic("error");
      say(statusEl, "Copying was blocked. Select the text and copy it yourself.");
      return;
    }
    clearTimeout(timer);
    timer = setTimeout(() => {
      btn.classList.remove("is-done");
      btn.textContent = label;
      say(statusEl, "");
    }, 1500);
  });
}

/**
 * A gray button that says why. It stays focusable (aria-disabled, not disabled), so a tap or a
 * screen reader reaches the reason. Pass reason=null to enable it again.
 */
export function explainDisabled(btn, reasonEl, reason) {
  if (reason) {
    btn.setAttribute("aria-disabled", "true");
    btn.setAttribute("aria-describedby", reasonEl.id);
    reasonEl.textContent = reason;
    reasonEl.classList.remove("hidden");
  } else {
    btn.removeAttribute("aria-disabled");
    btn.removeAttribute("aria-describedby");
    reasonEl.textContent = "";
    reasonEl.classList.add("hidden");
  }
}

/** Wire the reason to pulse when someone taps the gray button anyway. */
export function nudgeOnDisabledClick(btn, reasonEl) {
  btn.addEventListener("click", () => {
    if (btn.getAttribute("aria-disabled") !== "true") return;
    shake(btn);
    reasonEl.classList.remove("nudge");
    void reasonEl.offsetWidth;
    reasonEl.classList.add("nudge");
  });
}

/** A switch (role="switch") with a springy knob. onChange receives the new boolean. */
export function makeSwitch(btn, initial, onChange) {
  btn.setAttribute("role", "switch");
  btn.setAttribute("aria-checked", String(Boolean(initial)));
  btn.addEventListener("click", () => {
    const on = btn.getAttribute("aria-checked") !== "true";
    btn.setAttribute("aria-checked", String(on));
    onChange(on);
  });
}

/** Add a Copy button to every <pre> on a page (install and agent pages). */
export function addCopyToCodeBlocks(root = document) {
  for (const pre of root.querySelectorAll("pre")) {
    if (pre.parentElement?.classList.contains("codebox")) continue;
    const box = document.createElement("div");
    box.className = "codebox";
    pre.replaceWith(box);
    box.append(pre);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ghost copy";
    btn.textContent = "Copy";
    const status = document.createElement("span");
    status.className = "sr-only";
    status.setAttribute("aria-live", "polite");
    box.append(btn, status);
    copyButton(btn, () => pre.textContent.replace(/\n$/, ""), status);
  }
}
