// Small SVG charts: lines with uncertainty bands, and columns. Every value is also in the table next to the chart.
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const tip = () => document.querySelector("#tip");
function showTip(text, x, y) {
  const t = tip(); t.textContent = text; t.hidden = false;
  const r = t.getBoundingClientRect();
  t.style.left = `${Math.max(8, Math.min(innerWidth - r.width - 8, x + 14))}px`; t.style.top = `${y - r.height - 14 < 8 ? y + 18 : y - r.height - 14}px`;
}
const hideTip = () => { tip().hidden = true; };

/** series: [{ name, color, points: [{ x, y, lo, hi } or null] }]; x is a distance factor on a log scale, null ends the line. */
export function lines(el, { series, ref, max = 1, ticks, xs, xName, pct, label }) {
  const W = Math.max(320, el.clientWidth || 900), H = W < 600 ? 300 : 360, narrow = W < 600, L = 46, R = narrow ? 14 : 150, T = 14, B = 30;
  const x0 = Math.log(xs[0]), x1 = Math.log(xs.at(-1)), X = (v) => L + (Math.log(v) - x0) / (x1 - x0) * (W - L - R), Y = (v) => H - B - v / max * (H - B - T);
  let s = "";
  for (let v = 0; v <= max + 1e-9; v += max / 4) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L - 9}" y="${Y(v) + 5}" text-anchor="end">${pct(v)}</text>`;
  for (const v of ticks) s += `<text x="${X(v)}" y="${H - 6}" text-anchor="middle">${esc(xName(v))}</text>`;
  if (ref) s += `<line x1="${L}" x2="${W - R}" y1="${Y(ref.y)}" y2="${Y(ref.y)}" stroke="var(--soft)" stroke-width="1.5" stroke-dasharray="6 4"/>`;
  const real = (q) => q.points.filter(Boolean);
  for (const q of series) if (real(q)[0].lo !== undefined)
    s += `<path d="M${real(q).map((p) => `${X(p.x)} ${Y(Math.min(max, p.hi))}`).join("L")}L${real(q).reverse().map((p) => `${X(p.x)} ${Y(p.lo)}`).join("L")}Z" fill="${q.color}" opacity=".12"/>`;
  for (const q of series) s += `<path d="M${real(q).map((p) => `${X(p.x)} ${Y(Math.min(max, p.y))}`).join("L")}" fill="none" stroke="${q.color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>`;
  for (const q of series) for (const p of real(q)) s += `<circle cx="${X(p.x)}" cy="${Y(Math.min(max, p.y))}" r="4.5" fill="${q.color}" stroke="var(--plate)" stroke-width="2"/>`;
  if (!narrow) {                       // names at the line ends, pushed apart if they would touch
    const all = [...series.map((q) => ({ x: X(real(q).at(-1).x), y: Y(Math.min(max, real(q).at(-1).y)), name: q.name })), ...(ref ? [{ x: W - R, y: Y(ref.y), name: ref.name }] : [])].sort((a, b) => a.y - b.y), ends = all.filter((e) => e.x > W - R - 1);
    for (const e of all) if (e.x <= W - R - 1) s += `<text class="name" x="${e.x + 12}" y="${e.y - 10}">${esc(e.name)}</text>`;
    const at = ends.map((e) => e.y); for (let i = 1; i < at.length; i++) at[i] = Math.max(at[i], at[i - 1] + 20);
    const over = at.at(-1) - (H - B); if (over > 0) for (let i = at.length - 1, lim = H - B; i >= 0; i--, lim -= 20) at[i] = Math.min(at[i], lim);
    ends.forEach((e, i) => { s += `<path d="M${W - R + 8} ${e.y}L${W - R + 18} ${at[i]}" stroke="var(--line)" fill="none"/><text class="name" x="${W - R + 22}" y="${at[i] + 5}">${esc(e.name)}</text>`; });
  }
  s += `<line id="cross" y1="${T}" y2="${H - B}" stroke="var(--ink)" visibility="hidden"/>`;
  const legend = `<div class="legend">${series.map((q) => `<span><i style="--c:${q.color}"></i>${esc(q.name)}</span>`).join("")}${ref ? `<span><i class="dash"></i>${esc(ref.name)}</span>` : ""}</div>`;
  el.innerHTML = legend + `<svg viewBox="0 0 ${W} ${H}" role="img" tabindex="0" aria-label="${esc(label)}">${s}</svg>`;
  const svg = el.querySelector("svg"), cross = svg.querySelector("#cross"); let k = -1;
  const show = (i) => {
    k = i; const px = X(xs[i]), box = svg.getBoundingClientRect(), z = box.width / W;
    cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
    showTip([xName(xs[i]), ...series.map((q) => { const p = q.points[i]; return !p ? `${q.name}: —` : `${q.name}: ${pct(p.y)}${p.lo !== undefined ? ` (${pct(p.lo)}–${pct(p.hi)})` : ""}`; }), ...(ref ? [`${ref.name}: ${pct(ref.y)}`] : [])].join("\n"), box.left + px * z, box.top + Y(Math.max(...series.map((q) => (q.points[i] ? Math.min(max, q.points[i].y) : 0)))) * z);
  };
  const hide = () => { cross.setAttribute("visibility", "hidden"); hideTip(); };
  svg.onpointermove = (e) => { const b = svg.getBoundingClientRect(), v = (e.clientX - b.left) / b.width * W; show(xs.reduce((a, q, i) => (Math.abs(X(q) - v) < Math.abs(X(xs[a]) - v) ? i : a), 0)); };
  svg.onpointerleave = svg.onblur = hide; svg.onfocus = () => svg.matches(":focus-visible") && show(0);
  svg.onkeydown = (e) => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); show(Math.max(0, Math.min(xs.length - 1, k + d))); } if (e.key === "Escape") hide(); };
}

/** bars: [{ name, y, lo, hi, tip }] */
export function columns(el, { bars, max, pct, label, color }) {
  const W = Math.max(320, el.clientWidth || 900), H = W < 600 ? 260 : 320, L = 46, T = 24, B = 30, step = (W - L) / bars.length, w = Math.min(24, step * 0.6), Y = (v) => H - B - v / max * (H - B - T);
  let s = "";
  for (let v = 0; v <= max + 1e-9; v += max / 4) s += `<line x1="${L}" x2="${W}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L - 9}" y="${Y(v) + 5}" text-anchor="end">${pct(v)}</text>`;
  bars.forEach((b, i) => {
    const x = L + step * (i + .5), h = Y(0) - Y(b.y), r = Math.min(4, h);
    s += `<g tabindex="0" data-tip="${esc(b.tip)}"><rect x="${x - step / 2}" y="${T}" width="${step}" height="${H - B - T}" fill="transparent"/><path d="M${x - w / 2} ${Y(0)}v${-(h - r)}q0 ${-r} ${r} ${-r}h${w - 2 * r}q${r} 0 ${r} ${r}v${h - r}z" fill="${color}"/></g>`;
    if (!i || i === bars.length - 1) s += `<text class="name" x="${x}" y="${Y(b.y) - 9}" text-anchor="middle">${pct(b.y)}</text>`;
    if (W > 600 || i % 2 === 0) s += `<text x="${x}" y="${H - 6}" text-anchor="middle">${esc(b.name)}</text>`;
  });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="${esc(label)}">${s}</svg>`;
  for (const g of el.querySelectorAll("g")) {
    g.onpointermove = (e) => showTip(g.dataset.tip, e.clientX, e.clientY);
    g.onfocus = () => { const b = g.querySelector("path").getBoundingClientRect(); showTip(g.dataset.tip, b.right, b.top); };
    g.onpointerleave = g.onblur = hideTip;
  }
}

export const table = (el, head, body) => { el.innerHTML = `<table><thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${body.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`; };
