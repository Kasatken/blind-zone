import "@fontsource-variable/sofia-sans/wght.css";
import "@fontsource-variable/sofia-sans-extra-condensed/wght.css";
import "./style.css";
import { columns, lines, table } from "./chart.js";
import { move, SIDE, whiteNoise } from "./science.js";
import { english, prose } from "./text.js";

const $ = (s) => document.querySelector(s), KMAX = 7, STEPS = [1, 1.3, 1.6, 2, 2.5, 3, 3.6, 4.3, 5.2, 6, 7], NETS = ["plain", "hardened"];
const get = async (f) => { const r = await fetch(`${import.meta.env.BASE_URL}data/spirals/${f}`); if (!r.ok) throw new Error(`${f}: ${r.status}`); return r; };
const [meta, pics, plain, hardened] = await Promise.all([get("site.json").then((r) => r.json()), ...["galaxies.bin", "plain.bin", "hardened.bin"].map((f) => get(f).then((r) => r.arrayBuffer()))]);
const all = new Uint8Array(pics), picture = (i) => Float32Array.from(all.subarray(i * SIDE * SIDE, (i + 1) * SIDE * SIDE), (v) => v / 255), M = meta.measure;
const russian = Object.fromEntries([...document.querySelectorAll("[data-t]")].map((e) => [e.dataset.t, e.textContent]));
const state = { lang: "ru", galaxy: 0, k: 1, dim: 1, seed: 1, share: 0.35, who: "hardened", now: {}, walk: STEPS.map(() => null) };
try { state.lang = localStorage.getItem("lang") || (navigator.language.startsWith("ru") ? "ru" : "en"); } catch { /* private mode */ }

const loc = () => (state.lang === "ru" ? "ru-RU" : "en-GB"), num = (v, d = 1) => v.toLocaleString(loc(), { maximumFractionDigits: d }), pct = (v) => (state.lang === "ru" ? `${num(100 * v, 0)}%` : `${num(100 * v, 0)}%`);
const times = (k) => `×${num(k)}`, T = () => prose(state.lang, { M, num, pct, times }), color = (k) => getComputedStyle(document.documentElement).getPropertyValue(`--${k}`).trim();
const target = (k) => meta.galaxies[state.galaxy].sharp / k, isSpiral = () => meta.galaxies[state.galaxy].label >= 0.5;

// ---------- pictures: a negative, dark light on clear glass
const small = document.createElement("canvas"); small.width = small.height = SIDE;
function negative(img) {
  const c = small.getContext("2d"), d = c.createImageData(SIDE, SIDE);
  for (let i = 0; i < img.length; i++) { d.data[4 * i] = 35; d.data[4 * i + 1] = 38; d.data[4 * i + 2] = 79; d.data[4 * i + 3] = 255 * Math.min(1, Math.max(0, img[i] * 1.55 - 0.03)) ** 0.85; }
  c.putImageData(d, 0, 0); return small;
}
function drawPlate() {
  const g = meta.galaxies[state.galaxy], c = $("#plate"), side = Math.round(c.clientWidth * devicePixelRatio) || 512, x = c.getContext("2d");
  c.width = c.height = side; x.imageSmoothingQuality = "high";
  x.drawImage(negative(move(meta, picture(state.galaxy), g.sharp, target(state.k), state.dim, whiteNoise(state.seed))), 0, 0, side, side);
  c.setAttribute("aria-label", T().plate(state.k));
}
const inset = () => $("#strip").clientHeight / 2, place = (k, w) => inset() + Math.log(k) / Math.log(KMAX) * (w - 2 * inset());
function drawStrip() {
  const c = $("#strip"), w = c.clientWidth, h = c.clientHeight, x = c.getContext("2d"), n = negative(picture(state.galaxy));
  c.width = w * devicePixelRatio; c.height = h * devicePixelRatio; x.scale(devicePixelRatio, devicePixelRatio); x.imageSmoothingQuality = "high";
  for (const k of STEPS) { const s = h / k, p = place(k, w); if (w > 600 || STEPS.indexOf(k) % 2 === 0) x.drawImage(n, p - s / 2, (h - s) / 2, s, s); }
}

// ---------- answers
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let id = 0, busy = false, again = false, walkId = 0;
const sees = (k, v) => v > meta.nets[k].cut, sigmoid = (v) => 1 / (1 + Math.exp(-v));
const question = () => ({ id: ++id, galaxy: state.galaxy, sharp: meta.galaxies[state.galaxy].sharp, target: target(state.k), dim: state.dim, seed: state.seed });
function askNow() { if (busy) { again = true; return; } busy = true; worker.postMessage(question()); }
function askWalk() { state.walk = STEPS.map(() => null); drawDots(); const q = question(); walkId = q.id; worker.postMessage({ ...q, steps: STEPS.map(target) }); }
worker.onmessage = ({ data }) => {
  if (data.ready) { askNow(); askWalk(); return; }
  if (data.step !== undefined) { if (data.id === walkId) { state.walk[data.step] = data.scores; drawDots(); } return; }
  busy = false; state.now = data.scores; drawAnswers();
  if (again) { again = false; askNow(); }
};
function drawAnswers() {
  const t = T();
  $("#answers").innerHTML = NETS.map((k) => { const v = state.now[k], on = v !== undefined && sees(k, v);
    return `<div class="answer" style="--c:var(--${k})"><span class="mark${on ? " on" : ""}"></span><span>${t.net[k]}</span><strong>${v === undefined ? "…" : on ? t.yes : t.no}</strong><small>${t.taught[k]}. ${v === undefined ? "" : t.level(num(sigmoid(v), 2), num(sigmoid(meta.nets[k].cut), 2))}</small></div>`; }).join("");
}
function drawDots() {
  const t = T(), w = $("#strip").clientWidth;
  $("#dots").innerHTML = NETS.map((k) => `<p class="dotName">${t.net[k]}: ${t.walk(isSpiral(), state.walk.filter((v) => v && sees(k, v[k])).length, state.walk.every(Boolean), STEPS.length)}</p><div class="dotRow" style="--c:var(--${k})" aria-hidden="true">${STEPS.map((q, i) => { const v = state.walk[i]; return `<span class="mark${!v ? " wait" : sees(k, v[k]) ? " on" : ""}" style="left:${place(q, w)}px"></span>`; }).join("")}</div>`).join("");
}
function drawCaption() {
  const g = meta.galaxies[state.galaxy];
  $("#caption").innerHTML = `${T().caption(pct(g.label), isSpiral())} <a href="https://www.legacysurvey.org/viewer?ra=${g.ra}&dec=${g.dec}&layer=sdss&zoom=15">${T().sky}</a>`;
}

// ---------- measured curves
const FAR = M.sharpness.map((s) => M.sharpness[0] / s);
const chartBase = () => ({ xs: FAR, ticks: [1, 1.5, 2, 3, 4, 6], xName: times, pct });
function drawLost() {
  const t = T();
  lines($("#lostPlot"), { ...chartBase(), label: t.lostLabel, series: NETS.map((k) => ({ name: t.net[k], color: color(k), points: M.nets[k].hit.map((r, i) => ({ x: FAR[i], y: r[0][0], lo: r[0][1], hi: r[0][2] })) })) });
  table($("#lostTable"), t.lostHead, FAR.map((f, i) => [times(f), num(M.sharpness[i]), ...NETS.flatMap((k) => [pct(M.nets[k].hit[i][0][0]), pct(M.nets[k].false[i][0][0]), pct(M.nets[k].equal[i][0][0])])]));
}
function drawFix() {
  const t = T(), rows = M.nets[state.who].repair.filter((r) => r.share === state.share);
  lines($("#fixPlot"), { ...chartBase(), label: t.fixLabel, max: state.share > 0.5 ? 1 : state.share > 0.2 ? 0.6 : 0.4, ref: { y: state.share, name: t.truth }, series: [
    { name: t.naive, color: color("soft"), points: rows.map((r, i) => ({ x: FAR[i], y: r.naive })) },
    { name: t.repaired, color: color(state.who), points: rows.map((r, i) => (r.usable ? { x: FAR[i], y: r.repaired, lo: r.low, hi: r.high } : null)) }] });
  table($("#fixTable"), t.fixHead, rows.map((r, i) => [times(FAR[i]), pct(r.share), pct(r.naive), ...(r.usable ? [pct(r.repaired), `${pct(r.low)}–${pct(r.high)}`, pct(r.covered)] : [t.nothing, "", ""])]));
}
function drawPeople() {
  const t = T(), v = M.volunteers;
  columns($("#peoplePlot"), { max: 0.6, pct, label: t.peopleLabel, color: color("ink"), bars: v.map((b) => ({ name: num(b.sharpness), y: b.share[0], tip: t.peopleTip(num(b.sharpness), pct(b.share[0]), num(b.n, 0)) })) });
  table($("#peopleTable"), t.peopleHead, v.map((b) => [num(b.sharpness), num(b.n, 0), `${num(100 * b.share[0])}%`]));
}

// ---------- controls
function choice(el, items, now, pick) {
  el.innerHTML = items.map(([v, name]) => `<button type="button" aria-pressed="${v === now}">${name}</button>`).join("");
  [...el.children].forEach((b, i) => { b.onclick = () => { pick(items[i][0]); el.children[i].focus(); }; });
}
function drawChoices() {
  choice($("#share"), [0.1, 0.35, 0.6].map((v) => [v, pct(v)]), state.share, (v) => { state.share = v; drawChoices(); drawFix(); });
  choice($("#who"), NETS.map((k) => [k, T().net[k]]), state.who, (v) => { state.who = v; drawChoices(); drawFix(); });
}
function drawPick() {
  $("#pick").replaceChildren(...meta.galaxies.map((g, i) => {
    const b = document.createElement("button"), c = document.createElement("canvas"); b.type = "button"; c.width = c.height = 104;
    c.getContext("2d").drawImage(negative(picture(i)), 0, 0, 104, 104); b.append(c); b.setAttribute("aria-label", T().galaxy(i + 1, g.label >= 0.5)); b.setAttribute("aria-pressed", i === state.galaxy);
    b.onclick = () => { state.galaxy = i; [...$("#pick").children].forEach((q, j) => q.setAttribute("aria-pressed", j === i)); drawPlate(); drawStrip(); drawCaption(); askNow(); askWalk(); };
    return b;
  }));
}
function labels() { $("#farOut").textContent = times(state.k); $("#dimOut").textContent = times(state.dim); $("#far").setAttribute("aria-valuetext", times(state.k)); }
$("#far").oninput = (e) => { state.k = KMAX ** +e.target.value; labels(); drawPlate(); askNow(); };
$("#dim").oninput = (e) => { state.dim = +e.target.value; labels(); drawPlate(); askNow(); };
$("#dim").onchange = askWalk;
$("#again").onclick = () => { state.seed = (state.seed * 7919 + 13) % 1e6; drawPlate(); askNow(); askWalk(); };
$("#lang").onclick = () => { state.lang = state.lang === "ru" ? "en" : "ru"; try { localStorage.setItem("lang", state.lang); } catch { /* private mode */ } speak(); };

function speak() {
  const t = T(), dict = state.lang === "ru" ? russian : english;
  document.documentElement.lang = state.lang; document.title = t.title; $("#lang").textContent = state.lang === "ru" ? "English" : "Русский";
  document.querySelectorAll("[data-t]").forEach((e) => { e.textContent = dict[e.dataset.t] ?? russian[e.dataset.t]; });
  for (const k of ["lostP", "fixP", "stressP", "peopleP", "howP"]) $(`#${k}`).innerHTML = t[k];
  $("#credits").innerHTML = t.credits;
  labels(); drawPick(); drawChoices(); drawCaption(); drawAnswers(); draw();
}
function draw() { drawPlate(); drawStrip(); drawDots(); drawLost(); drawFix(); drawPeople(); }
let width = innerWidth, wait; addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; clearTimeout(wait); wait = setTimeout(draw, 120); } });
speak();
worker.postMessage({ meta, pics, nets: { plain, hardened } });
