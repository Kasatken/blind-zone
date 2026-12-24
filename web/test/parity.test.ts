// The browser must reproduce the Python pipeline, from the raw curve to every detector's claim.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { Site } from "../src/data";
import { TransitNet } from "../src/net";
import { claimIsRight, detectAll, detrend, durationDays, features, N, transitCurve, transitLabel, type Method, type Planet } from "../src/science";

const read = (f: string) => { const b = readFileSync(new URL(f, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; };
const site: Site = JSON.parse(readFileSync(new URL("../public/data/site.json", import.meta.url), "utf8"));
const curves = new Float32Array(read("../public/data/curves.bin")), net = new TransitNet(site.net, read("../public/data/net.bin"));
interface Fixture { star: number; planet: Planet; resid: number[]; label: number[]; cad: number[]; starLogit: number; det: Record<Method, [number, number, number]>; ok: Record<Method, boolean> }
const fixtures: Fixture[] = JSON.parse(readFileSync(new URL("./fixtures.json", import.meta.url), "utf8"));

describe.each(fixtures.map((f, i) => [i, f] as const))("fixture %i", (_, f) => {
  const s = site.stars[f.star], raw = curves.subarray(f.star * N, (f.star + 1) * N), c = transitCurve(f.planet, s);
  const d = detrend(Float64Array.from(raw, (v, i) => v * c[i])), x = features(d), out = net.run(x);

  it("detrends to the same residuals", () => {
    const worst = Math.max(...f.resid.map((v, i) => (v === -999 ? (Number.isNaN(d.resid[i]) ? 0 : 99) : Math.abs(v - d.resid[i]))));
    expect(worst).toBeLessThan(0.02);
  });
  it("marks the same cadences as in transit", () => {
    const l = transitLabel(f.planet, durationDays(f.planet, s), raw);
    expect([...l.keys()].filter((i) => l[i])).toEqual(f.label);
  });
  it("runs the same network", () => {
    expect(Math.max(...f.cad.map((v, i) => (x[N + i] ? Math.abs(v - out.cad[i]) : 0)))).toBeLessThan(0.1);
    expect(Math.abs(out.star - f.starLogit)).toBeLessThan(0.1);
  });
  it("reaches the same conclusions", () => {
    const got = detectAll(d, x, out.cad, out.star, site.base, site.cal);
    for (const m of Object.keys(got) as Method[]) {
      const [score, epoch, period] = f.det[m];
      expect(Math.abs(got[m].score - score), m).toBeLessThan(0.1);
      expect(Math.abs(got[m].epoch - epoch), m).toBeLessThanOrEqual(1);
      expect(Math.abs(got[m].period - period) / (period || 1), m).toBeLessThan(0.002);
      const label = new Uint8Array(N); f.label.forEach((i) => { label[i] = 1; });
      expect(claimIsRight(got[m], label, (i) => x[N + i] > 0), m).toBe(f.ok[m]);
    }
  });
});

it("a full search is quick enough for a slider", () => {
  const s = site.stars[0], raw = curves.subarray(0, N), t = performance.now();
  const d = detrend(raw), x = features(d), o = net.run(x);
  detectAll(d, x, o.cad, o.star, site.base, site.cal);
  expect(performance.now() - t).toBeLessThan(3000);
  expect(s.tic).toBeGreaterThan(0);
});
