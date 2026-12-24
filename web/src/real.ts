import { NET, SHOWN, type RealObject, type Site } from "./data";
import { locale, method, t, type Key } from "./i18n";
import { pct } from "./map";
import type { Method } from "./science";
import { $, esc, tips, widthOf } from "./ui";

const A = 0.02;
export const hit = (o: RealObject, m: Method) => o.far[m] <= A && o.ok[m];
const kinds: [Key, string][] = [["realBoth", "both"], ["realNet", "net"], ["realCl", "cl"], ["realNo", "no"]];
const kind = (o: RealObject) => { const n = hit(o, NET), c = hit(o, "classic"); return n && c ? 0 : n ? 1 : c ? 2 : 3; };

function glyph(k: number, x: number, y: number): string {
  if (k === 0) return `<circle cx="${x}" cy="${y}" r="5" fill="var(--ink)" stroke="#dce4e4" stroke-width="1.5"/>`;
  if (k === 1) return `<path d="M${x} ${y - 7}l6.5 11.5h-13z" fill="var(--net)" stroke="#dce4e4" stroke-width="1.5"/>`;
  if (k === 2) return `<rect x="${x - 5}" y="${y - 5}" width="10" height="10" fill="var(--bls)" stroke="#dce4e4" stroke-width="1.5"/>`;
  return `<circle cx="${x}" cy="${y}" r="4.5" fill="none" stroke="var(--ink-2)" stroke-width="1.75"/>`;
}

export function drawReal(site: Site): void {
  const all = site.real.filter((o) => o.role === "planet"), pl = all.filter((o) => o.radius > 0.5 && o.period > 0.3);
  $("#realP").textContent = t("realP", { n: all.length }) + " " + SHOWN.map((m) => `${method(m)}: ${pct(all.filter((o) => hit(o, m)).length / all.length)}`).join(", ") + ".";
  const W = widthOf("#realPlot", 1400), H = W < 600 ? 380 : 440, L = W < 600 ? 28 : 48, B = 46, T = 12, x0 = 0.4, x1 = Math.max(60, ...pl.map((o) => o.period)) * 1.1, y0 = 0.6, y1 = 26;
  const X = (v: number) => L + (Math.log(v / x0) / Math.log(x1 / x0)) * (W - L - 12), Y = (v: number) => H - B - (Math.log(v / y0) / Math.log(y1 / y0)) * (H - B - T);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(t("realH"))}">`;
  for (const v of [1, 2, 4, 8, 16]) s += `<line x1="${L}" x2="${W}" y1="${Y(v)}" y2="${Y(v)}" stroke="#c3cdd0"/><text x="${L - 8}" y="${Y(v) + 5}" text-anchor="end">${v}</text>`;
  for (const v of [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500].filter((q) => q < x1 && (W > 600 || ![0.5, 5, 50].includes(q)))) s += `<text x="${X(v)}" y="${H - B + 22}" text-anchor="middle">${v.toLocaleString(locale())}</text>`;
  s += `<text class="strong" x="${W - 4}" y="${H - 4}" text-anchor="end">${esc(t("realAxisX"))}</text>`;
  for (const o of [...pl].sort((a, b) => kind(b) - kind(a))) {
    const k = kind(o), x = X(o.period), y = Y(Math.min(o.radius, 25));
    s += `<g tabindex="0" data-tip="${esc(`TOI-${o.toi} (TIC ${o.tic})\n${o.period.toLocaleString(locale())} ${t("days")}, ${o.radius.toLocaleString(locale())} ${t("earths")}\n${t(kinds[k][0])}`)}"><circle cx="${x}" cy="${y}" r="12" fill="transparent"/>${glyph(k, x, y)}</g>`;
  }
  $("#realPlot").innerHTML = `<h3>${esc(t("realAxisY"))}</h3>` + s + "</svg>";
  $("#realKey").innerHTML = kinds.map(([n], k) => `<span><svg width="18" height="18" aria-hidden="true">${glyph(k, 9, 9)}</svg>${esc(t(n))}: ${pl.filter((o) => kind(o) === k).length}</span>`).join("");
  $("#realTable").innerHTML = `<table><thead><tr><th>TOI</th><th>TIC</th><th>${esc(t("realAxisX"))}</th><th>${esc(t("realAxisY"))}</th>${SHOWN.map((m) => `<th>${esc(method(m))}</th>`).join("")}</tr></thead><tbody>` +
    [...all].sort((a, b) => a.radius - b.radius).map((o) => `<tr><td>${o.toi}</td><td>${o.tic}</td><td>${o.period}</td><td>${o.radius || "?"}</td>${SHOWN.map((m) => `<td>${hit(o, m) ? "+" : "–"}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
}
export const setupRealTips = () => tips($("#realPlot"));
