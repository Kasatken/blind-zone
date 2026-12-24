import { loadNet } from "./data";
import type { NetMeta, TransitNet } from "./net";
import { detectAll, detrend, features, transitCurve, type Calibration, type Detections, type Planet, type Star } from "./science";

export interface Job { id: number; flux: Float32Array; star: Star; planet: Planet | null; full: boolean }
export interface Answer { id: number; resid: Float64Array; sigma: number; det: Detections | null }

let net: Promise<TransitNet>, base = 0, cal: Calibration, latest = 0;
addEventListener("message", async (ev: MessageEvent<{ meta: NetMeta; base: number; cal: Calibration } | Job>) => {
  const m = ev.data;
  if ("meta" in m) { base = m.base; cal = m.cal; net = loadNet(m.meta); return; }
  latest = m.id;
  const flux = Float64Array.from(m.flux);
  if (m.planet) { const c = transitCurve(m.planet, m.star); for (let i = 0; i < flux.length; i++) flux[i] *= c[i]; }
  const d = detrend(flux);
  let det: Detections | null = null;
  if (m.full) {
    const n = await net;
    await new Promise((r) => setTimeout(r)); // let newer jobs overtake this one
    if (latest !== m.id) return;
    const f = features(d), { cad, star } = n.run(f);
    det = detectAll(d, f, cad, star, base, cal);
  }
  postMessage({ id: m.id, resid: d.resid, sigma: d.sigma, det } satisfies Answer);
});
