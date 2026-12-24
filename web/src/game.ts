import { curveOf, NET, SHOWN, type Loaded } from "./data";
import { method, num, t } from "./i18n";
import { CADENCE, detrend, durationDays, N, transitCurve, transitLabel } from "./science";
import { css, dayAt, drawStrip } from "./strip";
import { $, esc } from "./ui";

export function setupGame(l: Loaded): () => void {
  const box = $("#gameBox"), { game, stars } = l.site;
  let round = -1, right = 0, done = false, pick: number | null = null;

  function curveNow() {
    const g = game[round], s = stars[g.star], raw = curveOf(l, g.star), flux = Float64Array.from(raw);
    if (g.planet) transitCurve(g.planet, s).forEach((v, i) => { flux[i] *= v; });
    const d = detrend(flux), dur = g.planet ? durationDays(g.planet, s) : 0;
    return { ...d, dur, label: g.planet ? transitLabel(g.planet, dur, raw) : new Uint8Array(N) };
  }
  let cur: ReturnType<typeof curveNow> | null = null;

  function paint(): void {
    const c = box.querySelector("canvas");
    if (!c || !cur) return;
    const marks = [], g = game[round];
    if (done && g.planet) for (let k = Math.ceil(-g.planet.t0 / g.planet.period); g.planet.t0 + k * g.planet.period < N * CADENCE; k++)
      marks.push({ day: g.planet.t0 + k * g.planet.period, half: Math.max(cur.dur / 2, 0.12), color: css("--net") });
    drawStrip(c, { resid: cur.resid, sigma: cur.sigma, dayLabel: t("day"), marks, cursor: pick });
  }
  function answer(day: number | null): void {
    if (done) return;
    const g = game[round], i = day == null ? 0 : Math.round(day / CADENCE);
    const near = day != null && cur!.label.subarray(Math.max(0, i - 6), i + 7).some(Boolean);
    const ok = g.planet ? near : day == null;
    if (ok) right++;
    done = true; pick = day;
    const v: Record<string, string> = g.planet ? { r: num(g.planet.rp, 1), p: num(g.planet.period, 1) } : {};
    const text = g.planet ? t(ok ? "gYes" : day == null ? "gSkip" : "gNo", v) : t(ok ? "gEmptyOk" : "gEmptyNo");
    const who = SHOWN.filter((m) => g.right[m]).map((m) => method(m));
    bar(`<p aria-live="polite">${esc(text)} ${esc(t("gMach", { m: who.join(", ") || t("gNone") }))}</p><button class="solid" id="gn" type="button">${esc(t(round + 1 < game.length ? "gameNext" : "gameEnd"))}</button>`);
    $("#gn").addEventListener("click", next); $("#gn").focus({ preventScroll: true }); paint();
  }
  const bar = (h: string) => { box.querySelector(".game-bar")!.innerHTML = h; };
  function next(): void { round++; done = false; pick = null; render(); }

  function render(): void {
    if (round < 0) {
      box.innerHTML = `<button class="solid" id="gs" type="button">${esc(t("gameStart"))}</button>`;
      $("#gs").addEventListener("click", next); return;
    }
    if (round >= game.length) {
      const rows: [string, number, string][] = [[t("you"), right, "var(--you)"], ...SHOWN.map((m) => [method(m), game.filter((g) => g.right[m]).length, `var(--${m === NET ? "net" : m})`] as [string, number, string])];
      box.innerHTML = `<h3>${esc(t("gResult", { n: game.length }))}</h3><div class="bars">${rows.map(([a, v, c]) => `<span>${esc(a)}</span><i style="width:${(100 * v) / game.length}%;background:${c}"></i><b>${v}</b>`).join("")}</div><p class="note" style="margin-bottom:16px">${esc(t("gNote"))}</p><button id="ga" type="button">${esc(t("gameAgain"))}</button>`;
      $("#ga").addEventListener("click", () => { round = -1; right = 0; next(); }); return;
    }
    cur = curveNow();
    box.innerHTML = `<h3>${esc(t("round", { i: round + 1, n: game.length }))}</h3><canvas role="img" aria-label="${esc(t("gameP"))}"></canvas><div class="game-bar"><button id="ge" type="button">${esc(t("gameEmpty"))}</button></div>`;
    $("#ge").addEventListener("click", () => answer(null));
    const c = box.querySelector("canvas")!;
    c.addEventListener("pointermove", (e) => { if (!done) { pick = dayAt(c, e.clientX); paint(); } });
    c.addEventListener("pointerleave", () => { if (!done) { pick = null; paint(); } });
    c.addEventListener("click", (e) => answer(dayAt(c, e.clientX)));
    paint();
  }
  new ResizeObserver(paint).observe(box);
  render();
  return () => { if (round < 0 || round >= game.length || !done) render(); };
}
