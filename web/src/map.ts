import { NET, SHOWN, type MapKey, type Site } from "./data";
import { locale, method, t } from "./i18n";
import { $, esc, segmented, tips, widthOf } from "./ui";

const LOW = [236, 241, 242], HIGH = [35, 38, 79];           // blank plate -> full emulsion
const WARM = [217, 96, 31], COOL = [51, 85, 209], MID = [232, 236, 237];
const mix = (a: number[], b: number[], q: number) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * q)).join(",")})`;
export const state = { method: NET as MapKey | "diff", alpha: 1, rp: 0, period: 0 };
export const pct = (v: number) => `${Math.round(v * 100)}%`;

export function drawMap(site: Site): void {
  const { p, r, frac, n } = site.map, a = state.alpha, W = widthOf("#heat", 860), H = Math.round(Math.max(360, W * 0.6)), L = W < 500 ? 34 : 56, B = 44, T = 8;
  const lp = Math.log(p.at(-1)! / p[0]), lr = Math.log(r.at(-1)! / r[0]);
  const X = (v: number) => L + (Math.log(v / p[0]) / lp) * (W - L - 8), Y = (v: number) => H - B - (Math.log(v / r[0]) / lr) * (H - B - T);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(t("mapH"))}">`;
  for (let i = 0; i < p.length - 1; i++) for (let j = 0; j < r.length - 1; j++) {
    const diff = frac[NET][a][i][j] - frac[site.rival[a]][a][i][j];
    const v = state.method === "diff" ? diff : frac[state.method][a][i][j];
    const fill = state.method === "diff" ? mix(MID, v > 0 ? COOL : WARM, Math.min(1, Math.abs(v) / 0.35)) : mix(LOW, HIGH, v);
    const x = X(p[i]) + 1, y = Y(r[j + 1]) + 1, w = X(p[i + 1]) - X(p[i]) - 2, h = Y(r[j]) - Y(r[j + 1]) - 2;
    const dark = state.method === "diff" ? Math.abs(v) > 0.28 : v > 0.56;
    const whole = Math.round(v * 100), label = state.method === "diff" ? `${whole > 0 ? "+" : whole < 0 ? "−" : ""}${Math.abs(whole)}` : String(Math.round(v * 100));
    const text = `${p[i]}–${p[i + 1]} ${t("days")}, ${r[j]}–${r[j + 1]} ${t("earths")}\n` + [...SHOWN, "classic" as const, "both" as const].map((m) => `${method(m)}: ${pct(frac[m][a][i][j])}`).join("\n") + `\n${t("tried")}: ${n[i][j]}`;
    s += `<g data-tip="${esc(text)}" tabindex="0"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="2" fill="${fill}"/>` +
      `<text x="${x + w / 2}" y="${y + h / 2 + 5}" text-anchor="middle" style="fill:${dark ? "#f5f8f8" : "#23264f"}">${label}</text></g>`;
  }
  for (const v of p.filter((q) => W > 500 || q !== 13.5)) s += `<text x="${X(v)}" y="${H - B + 20}" text-anchor="middle">${v.toLocaleString(locale())}</text>`;
  for (const v of r) s += `<text x="${L - 8}" y="${Y(v) + 5}" text-anchor="end">${v.toLocaleString(locale())}</text>`;
  s += `<text class="strong" x="${W - 8}" y="${H - 3}" text-anchor="end">${esc(t("axisP"))}</text>`;
  const cx = X(Math.min(30, Math.max(0.5, state.period))), cy = Y(Math.min(16, Math.max(0.8, state.rp)));
  s += `<g pointer-events="none"><circle cx="${cx}" cy="${cy}" r="11" fill="none" stroke="#f5f8f8" stroke-width="7"/><circle cx="${cx}" cy="${cy}" r="11" fill="none" stroke="#b0338f" stroke-width="3"/></g></svg>`;
  $("#heat").innerHTML = `<h3>${esc(t("axisR"))}</h3>` + s;
  const ramp = state.method === "diff"
    ? `<span>${esc(t("classicWins"))}<i class="ramp" style="background:linear-gradient(90deg,${mix(WARM, WARM, 0)},${mix(MID, MID, 0)},${mix(COOL, COOL, 0)})"></i>${esc(t("netWins"))}</span>`
    : `<span>${esc(t("blind"))}<i class="ramp" style="background:linear-gradient(90deg,${mix(LOW, HIGH, 0)},${mix(LOW, HIGH, 1)})"></i>${esc(t("allFound"))}</span>`;
  $("#heatKey").innerHTML = ramp + `<span><svg width="20" height="20" aria-hidden="true"><circle cx="10" cy="10" r="7" fill="none" stroke="#b0338f" stroke-width="3"/></svg>${esc(t("yourPlanet"))}</span>`;
  let tb = `<table><thead><tr><th>${esc(t("axisP"))}</th><th>${esc(t("axisR"))}</th>${SHOWN.map((m) => `<th>${esc(method(m))}</th>`).join("")}<th>${esc(t("tried"))}</th></tr></thead><tbody>`;
  for (let i = 0; i < p.length - 1; i++) for (let j = 0; j < r.length - 1; j++)
    tb += `<tr><td>${p[i]}–${p[i + 1]}</td><td>${r[j]}–${r[j + 1]}</td>${SHOWN.map((m) => `<td>${pct(frac[m][a][i][j])}</td>`).join("")}<td>${n[i][j]}</td></tr>`;
  $("#heatTable").innerHTML = tb + "</tbody></table>";
}

export function drawByTransits(site: Site): void {
  const { groups, stat, n } = site.byTransits, a = state.alpha, W = widthOf("#byTransits", 520), H = 330, L = 44, B = 52, T = 12;
  const top = Math.min(1, Math.ceil(Math.max(...SHOWN.flatMap((m) => stat[m][a].map((v) => v[2]))) * 10 + 0.5) / 10);
  const X = (i: number, k: number) => L + ((i + 0.5) / groups.length) * (W - L) + (k - 1) * 20, Y = (v: number) => H - B - (v / top) * (H - B - T);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(t("byTransits"))}">`;
  for (let v = 0; v <= top + 1e-9; v += 0.2) s += `<line x1="${L}" x2="${W}" y1="${Y(v)}" y2="${Y(v)}" stroke="#c3cdd0"/><text x="${L - 8}" y="${Y(v) + 5}" text-anchor="end">${pct(v)}</text>`;
  groups.forEach((g, i) => {
    s += `<text class="strong" x="${X(i, 1)}" y="${H - B + 22}" text-anchor="middle">${esc(g)}</text>`;
    SHOWN.forEach((m, k) => {
      const [v, lo, hi] = stat[m][a][i], c = `var(--${m === NET ? "net" : m})`;
      s += `<g tabindex="0" data-tip="${esc(`${method(m)}: ${(v * 100).toFixed(1)}%\n95%: ${(lo * 100).toFixed(1)}–${(hi * 100).toFixed(1)}%\n${t("tried")}: ${n[i]}`)}"><rect x="${X(i, k) - 10}" y="${T}" width="20" height="${H - B - T}" fill="transparent"/>` +
        `<line x1="${X(i, k)}" x2="${X(i, k)}" y1="${Y(lo)}" y2="${Y(hi)}" stroke="${c}" stroke-width="2"/><circle cx="${X(i, k)}" cy="${Y(v)}" r="6" fill="${c}" stroke="#dce4e4" stroke-width="2"/></g>`;
    });
  });
  s += `<text x="${(W + L) / 2}" y="${H - 6}" text-anchor="middle">${esc(t("nTransits"))}</text></svg>`;
  $("#byTransits").innerHTML = s + legend();
}
export const legend = () => `<div class="key">${SHOWN.map((m) => `<span><i class="dot" style="background:var(--${m === NET ? "net" : m})"></i>${esc(method(m))}</span>`).join("")}</div>`;

export function setupMap(site: Site): void {
  const redraw = () => { drawMap(site); drawByTransits(site); };
  segmented($("#mapMethod"), "mm", [...SHOWN.map((m) => [m, method(m)] as [string, string]), ["both", method("both")], ["diff", t("diff")]], state.method, (v) => { state.method = v as MapKey | "diff"; redraw(); });
  segmented($("#mapFar"), "mf", site.map.alphas.map((v, i) => [String(i), `${v * 100}%`]), String(state.alpha), (v) => { state.alpha = +v; redraw(); });
  redraw();
}
export function setupMapTips(): void { tips($("#heat")); tips($("#byTransits")); }
