export const $ = <T extends Element = HTMLElement>(q: string) => document.querySelector(q) as T;
/** Charts are drawn at their real pixel width, so labels stay readable on a phone. */
export const widthOf = (q: string, max: number) => Math.max(300, Math.min(max, document.querySelector(q)?.clientWidth || max));
export const esc = (s: unknown) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

export function tip(text: string | null, x = 0, y = 0): void {
  const t = $("#tip");
  t.hidden = !text;
  if (!text) return;
  t.textContent = text;
  const r = t.getBoundingClientRect();
  t.style.left = Math.max(8, Math.min(innerWidth - r.width - 8, x + 14)) + "px";
  t.style.top = (y + 18 + r.height > innerHeight ? y - r.height - 12 : y + 18) + "px";
}
/** Hover, focus and tap all show the same text, taken from data-tip. */
export function tips(root: Element): void {
  const show = (e: Event) => {
    const el = (e.target as Element).closest?.("[data-tip]");
    if (!el) return tip(null);
    const b = el.getBoundingClientRect(), p = e as PointerEvent;
    tip(el.getAttribute("data-tip"), p.clientX || b.right, p.clientY || b.top);
  };
  for (const n of ["pointermove", "pointerdown", "focusin"]) root.addEventListener(n, show);
  for (const n of ["pointerleave", "focusout"]) root.addEventListener(n, () => tip(null));
}
export function segmented(box: Element, name: string, items: [string, string][], value: string, on: (v: string) => void): void {
  box.querySelectorAll(".seg").forEach((n) => n.remove());
  for (const [v, label] of items) {
    const l = document.createElement("label");
    l.className = "seg";
    l.innerHTML = `<input type="radio" name="${name}" value="${v}" ${v === value ? "checked" : ""}><span>${esc(label)}</span>`;
    l.querySelector("input")!.addEventListener("change", () => on(v));
    box.append(l);
  }
}
