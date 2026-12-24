import { curveOf, NET, SHOWN, type Loaded } from "./data";
import { drawDisc } from "./disc";
import { getLang, method, num, sizeName, t, times } from "./i18n";
import { state as mapState } from "./map";
import { CADENCE, claimedTimes, claimIsRight, durationDays, falseAlarmRate, N, radiusRatio, transitLabel, type Method, type Planet, type Star } from "./science";
import { DAYS, dayAt, drawStrip } from "./strip";
import { $, esc } from "./ui";
import type { Answer, Job } from "./worker";

const RP = [0.8, 16], PER = [0.5, 30], ALPHA = 0.02;
const log = (v: number, [a, b]: number[]) => Math.log(v / a) / Math.log(b / a), exp = (q: number, [a, b]: number[]) => a * (b / a) ** q;
const varOf = (m: Method) => `var(--${m === NET ? "net" : m})`;

export function setupLab(l: Loaded, onPlanet: () => void): () => void {
  const { site } = l, disc = $<HTMLCanvasElement>("#disc"), curve = $<HTMLCanvasElement>("#curve");
  const rpIn = $<HTMLInputElement>("#rp"), perIn = $<HTMLInputElement>("#per"), sel = $<HTMLSelectElement>("#star");
  const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  worker.postMessage({ meta: site.net, base: site.base, cal: site.cal });
  let si = Math.min(3, site.stars.length - 1), phase = 0.42, planet: Planet, id = 0, ans: Answer | null = null, cursor: number | null = null, timer = 0;
  let clock = 0, last = 0;
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const params = new URLSearchParams(location.hash.split("?")[1] ?? "");
  rpIn.value = String(log(+(params.get("r") ?? 3.2), RP)); perIn.value = String(log(+(params.get("p") ?? 9), PER));

  const star = (): Star => site.stars[si];
  const real = () => site.stars[si].kind === "real";
  const lane = (): [number, number] => (curve.clientWidth < 720 ? [52, 8] : [190, 170]);

  function readPlanet(): void {
    const q = real() ? site.stars[si].planets![0] : null;
    planet = q ? { t0: q.t0, period: q.period, rp: q.rp || 1, b: 0.3 }
      : { rp: exp(+rpIn.value, RP), period: exp(+perIn.value, PER), b: 0.3, t0: 0 };
    if (!q) planet.t0 = phase * planet.period;
    mapState.rp = planet.rp; mapState.period = planet.period;
  }
  function label(): Uint8Array {
    const flux = curveOf(l, si), s = site.stars[si];
    if (!real()) return transitLabel(planet, durationDays(planet, star()), flux);
    const out = new Uint8Array(N);
    for (const q of s.planets!) transitLabel({ ...q, b: 0 }, q.dur, flux).forEach((v, i) => { if (v) out[i] = 1; });
    return out;
  }
  function runs(lab: Uint8Array): number { let n = 0; for (let i = 0; i < N; i++) if (lab[i] && !lab[i - 1]) n++; return n; }

  function send(full: boolean): void {
    const job: Job = { id: ++id, flux: curveOf(l, si).slice(), star: { ...star() }, planet: real() ? null : planet, full };
    worker.postMessage(job);
  }
  function change(): void {
    readPlanet(); texts(); paint(); onPlanet();
    send(false); clearTimeout(timer); timer = window.setTimeout(() => send(true), 160);
    clock = planet.t0 - 0.3 * (durationDays(planet, star()) || 0);
  }
  worker.onmessage = (e: MessageEvent<Answer>) => {
    if (e.data.id !== id) return;
    ans = { ...e.data, det: e.data.det }; paint(); lanes();
  };

  function texts(): void {
    $("#rpOut").textContent = `${num(planet.rp, 1)}, ${sizeName(planet.rp)}`;
    $("#perOut").textContent = `${num(planet.period, 1)} ${t("days")}`;
    rpIn.disabled = perIn.disabled = $<HTMLButtonElement>("#shuffle").disabled = real();
    rpIn.setAttribute("aria-valuetext", $("#rpOut").textContent!); perIn.setAttribute("aria-valuetext", $("#perOut").textContent!);
    const s = site.stars[si], lab = label(), n = runs(lab);
    $("#starNote").textContent = `TIC ${s.tic}, ${t("sector")} ${s.sector}: ${t("tmag")} ${num(s.tmag, 1)}, ${t("rad")} ${num(s.rad, 2)} ${t("suns")}, ${t("teff")} ${num(s.teff)} K`;
    const depth = 100 * radiusRatio(planet.rp, star()) ** 2;
    const cap = real() ? t("capReal", { name: "TOI-" + s.planets![0].toi }) : n === 0 ? t("capNone")
      : t("capDepth", { d: `${num(depth, depth < 0.1 ? 3 : 2)}%`, n: times(n) });
    $("#labCaption").textContent = `${cap} ${n ? t("capRule") : ""}`;
    disc.setAttribute("aria-label", cap); curve.setAttribute("aria-label", cap);
  }
  function lanes(): void {
    const flux = curveOf(l, si), box = $("#lanes"), lab = label(), any = lab.some(Boolean), svg = (inner: string) => `<svg viewBox="0 0 1000 40" preserveAspectRatio="none" aria-hidden="true">${inner}</svg>`;
    const f = getLang() === "ru";
    let html = `<div class="lane"><span>${esc(t("hidden"))}</span>${svg(Array.from(lab, (v, i) => v && !lab[i - 1] ? `<rect x="${(i / N) * 1000 - 1}" y="8" width="${Math.max(4, ((lab.indexOf(0, i) - i) / N) * 1000)}" height="24" fill="var(--ink)"/>` : "").join(""))}<span></span></div>`;
    for (const m of SHOWN) {
      const c = ans?.det?.[m], her = f && m === NET;
      let verdict = t("thinking"), marks = "";
      if (c) {
        const over = falseAlarmRate(c.score, site.nulls[m]) <= ALPHA, right = claimIsRight(c, lab, (i) => !Number.isNaN(flux[i]));
        verdict = !over ? t(her ? "missedF" : "missed") : right && any ? t(her ? "foundF" : "found") : t(her ? "wrongF" : "wrong");
        if (over) marks = claimedTimes(c).map((d) => `<rect x="${(d / N) * 1000 - 3}" y="8" width="6" height="24" fill="${right ? varOf(m) : "none"}" stroke="${varOf(m)}" stroke-width="2" vector-effect="non-scaling-stroke"/>`).join("");
        if (over && right && any) verdict = `<b>${verdict}</b>`;
      }
      html += `<div class="lane" data-m="${m}"><span><i class="dot" style="background:${varOf(m)}"></i>${esc(method(m))}</span>${svg(marks)}<span>${verdict}</span></div>`;
    }
    box.innerHTML = html;
  }
  function paint(): void {
    if (ans) drawStrip(curve, { resid: ans.resid, sigma: ans.sigma, dayLabel: t("day"), cursor, lane: lane() });
  }
  function frame(now: number): void {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    const dur = durationDays(planet, star()) || 0.1, near = Math.abs(((clock - planet.t0 + planet.period * 1.5) % planet.period) - planet.period / 2) < dur * 0.9;
    if (cursor == null && !still.matches) clock += near ? (dt * dur) / 3.2 : dt * planet.period * 1.2; // linger on the crossing
    if (disc.getBoundingClientRect().bottom > 0) drawDisc(disc, star(), planet, cursor ?? (still.matches ? planet.t0 : clock));
    requestAnimationFrame(frame);
  }

  function options(): void {
    const opt = (i: number) => { const s = site.stars[i]; return `<option value="${i}" ${i === si ? "selected" : ""}>${s.kind === "real" ? "TOI-" + s.planets![0].toi : "TIC " + s.tic}, ${t("tmag")} ${num(s.tmag, 1)}</option>`; };
    const by = (k: string) => site.stars.map((s, i) => (s.kind === k ? opt(i) : "")).join("");
    sel.innerHTML = `<optgroup label="${esc(t("starsLab"))}">${by("lab")}</optgroup><optgroup label="${esc(t("starsReal"))}">${by("real")}</optgroup>`;
  }
  rpIn.addEventListener("input", change); perIn.addEventListener("input", change);
  sel.addEventListener("change", () => { si = +sel.value; ans = null; lanes(); change(); });
  $("#shuffle").addEventListener("click", () => { phase = Math.random(); change(); });
  curve.addEventListener("pointermove", (e) => { cursor = Math.max(0, Math.min(DAYS, dayAt(curve, e.clientX, lane()))); paint(); });
  curve.addEventListener("pointerleave", () => { cursor = null; paint(); });
  curve.addEventListener("keydown", (e) => {
    const s = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (s) { cursor = Math.max(0, Math.min(DAYS, (cursor ?? planet.t0) + s * CADENCE * 2)); paint(); e.preventDefault(); }
  });
  curve.addEventListener("blur", () => { cursor = null; paint(); });
  new ResizeObserver(paint).observe(curve);

  options(); readPlanet(); lanes(); change(); requestAnimationFrame(frame);
  return () => { options(); texts(); lanes(); paint(); };
}
