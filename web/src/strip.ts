// The light curve, drawn like exposed grains on a plate.
import { num } from "./i18n";
import { CADENCE, N } from "./science";
export const DAYS = N * CADENCE;
export const css = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

export function fit(c: HTMLCanvasElement): [CanvasRenderingContext2D, number, number] {
  const r = c.getBoundingClientRect(), q = Math.min(devicePixelRatio || 1, 2);
  if (c.width !== Math.round(r.width * q) || c.height !== Math.round(r.height * q)) { c.width = Math.round(r.width * q); c.height = Math.round(r.height * q); }
  const g = c.getContext("2d")!;
  g.setTransform(q, 0, 0, q, 0, 0); g.clearRect(0, 0, r.width, r.height);
  return [g, r.width, r.height];
}

export interface StripOpts {
  resid: Float64Array; sigma: number; dayLabel: string;
  marks?: { day: number; half: number; color: string }[]; cursor?: number | null; lane?: [number, number];
}
/** Plot area is inset by `lane` so it lines up with the detector lanes underneath. */
export function drawStrip(c: HTMLCanvasElement, o: StripOpts): void {
  const [g, w, h] = fit(c), [l, r] = o.lane ?? [56, 16], top = 14, bot = h - 30;
  let lo = 0;
  for (const v of o.resid) if (v < lo) lo = v;
  const yMin = Math.max(lo * 1.1, -400), yMax = Math.max(5, -yMin * 0.18), y0 = Math.min(yMin, -7);
  const X = (d: number) => l + (d / DAYS) * (w - l - r), Y = (v: number) => top + ((yMax - Math.max(Math.min(v, yMax), y0)) / (yMax - y0)) * (bot - top);
  g.font = "14px 'Sofia Sans Variable', sans-serif"; g.textBaseline = "middle";
  const pct = o.sigma * 100, span = -y0 * pct;
  const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10].find((s) => span / s <= 4) ?? 20;
  g.strokeStyle = css("--line"); g.fillStyle = css("--ink-2"); g.lineWidth = 1; g.textAlign = "right";
  for (let v = 0; v <= span; v += step) {
    const y = Math.round(Y(-v / pct)) + 0.5;
    g.beginPath(); g.moveTo(l, y); g.lineTo(w - r, y); g.stroke();
    g.fillText(v === 0 ? "0" : `−${num(v, step < 0.1 ? 2 : step < 1 ? 1 : 0)}%`, l - 8, y);
  }
  for (const m of o.marks ?? []) {
    g.fillStyle = m.color; g.globalAlpha = 0.16;
    g.fillRect(X(m.day - m.half), top, Math.max(3, X(m.day + m.half) - X(m.day - m.half)), bot - top); g.globalAlpha = 1;
  }
  g.fillStyle = css("--ink");
  const s = w < 700 ? 1.8 : 2.4;
  for (let i = 0; i < N; i++) if (!Number.isNaN(o.resid[i])) g.fillRect(X(i * CADENCE) - s / 2, Y(o.resid[i]) - s / 2, s, s);
  g.fillStyle = css("--ink-2"); g.textAlign = "center"; g.textBaseline = "alphabetic";
  for (let d = 0; d <= 25; d += w < 700 ? 10 : 5) g.fillText(d === 0 ? o.dayLabel : String(d), X(d), h - 9);
  if (o.cursor != null) { g.strokeStyle = css("--ink"); g.beginPath(); g.moveTo(X(o.cursor), top); g.lineTo(X(o.cursor), bot); g.stroke(); }
}
export function dayAt(c: HTMLCanvasElement, clientX: number, lane: [number, number] = [56, 16]): number {
  const r = c.getBoundingClientRect();
  return ((clientX - r.left - lane[0]) / (r.width - lane[0] - lane[1])) * DAYS;
}
