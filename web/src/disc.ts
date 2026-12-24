// The star as it looks on a negative: a dark disc. The planet is a hole in it, drawn to scale.
import { limbDarkening, radiusRatio, scaledAxis, type Planet, type Star } from "./science";
import { css, fit } from "./strip";

export function drawDisc(c: HTMLCanvasElement, star: Star, p: Planet, day: number): void {
  const [g, w, h] = fit(c), R = Math.min(w, h) * 0.43, cx = w / 2, cy = h / 2, [u1, u2] = limbDarkening(star.teff);
  const grad = g.createRadialGradient(cx, cy, 0, cx, cy, R);
  for (let i = 0; i <= 12; i++) {
    const r = i / 12, mu = Math.sqrt(1 - r * r), v = 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2;
    grad.addColorStop(r, `rgba(35,38,79,${(0.42 + 0.58 * v).toFixed(3)})`); // exposure follows limb darkening
  }
  g.fillStyle = grad; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.fill();
  const a = scaledAxis(p.period, star), ph = (2 * Math.PI * (day - p.t0)) / p.period;
  if (Math.cos(ph) <= 0) return;
  const x = cx + a * Math.sin(ph) * R, y = cy + p.b * Math.cos(ph) * R, k = Math.max(radiusRatio(p.rp, star) * R, 0.8);
  if (x < -k || x > w + k) return;
  g.fillStyle = css("--plate"); g.beginPath(); g.arc(x, y, k, 0, 7); g.fill();
  g.strokeStyle = css("--you"); g.lineWidth = 2.5; g.beginPath(); g.arc(x, y, k + 9, 0, 7); g.stroke(); // same ring as on the map
}
