// The browser twin of blindspot/prep.py, transit.py, classical.py and detect.py.
// test/parity.test.ts checks every step against numbers exported from Python.

export const CADENCE = 1800 / 86400;
export const N = 1312;
const WINDOW = 24;
const R_EARTH = 0.0091577;
const NODES = 40;
const SUPERSAMPLE = 7;
const DURATIONS = [3, 5, 8, 13];

export interface Star { mass: number; rad: number; teff: number }
export interface Planet { t0: number; period: number; rp: number; b: number }

export function limbDarkening(teff: number): [number, number] {
  return [Math.min(0.45, Math.max(0.15, 0.25 + (5800 - teff) * 6e-5)), 0.28];
}

export function scaledAxis(period: number, s: Star): number {
  return (4.2083 * period ** (2 / 3) * s.mass ** (1 / 3)) / s.rad;
}

export function durationDays(p: Planet, s: Star): number {
  const a = scaledAxis(p.period, s), k = (p.rp * R_EARTH) / s.rad;
  const x = Math.sqrt(Math.max((1 + k) ** 2 - p.b * p.b, 0)) / a / Math.sqrt(Math.max(1 - (p.b / a) ** 2, 1e-9));
  return (p.period / Math.PI) * Math.asin(Math.min(x, 1));
}

export const radiusRatio = (rp: number, s: Star) => (rp * R_EARTH) / s.rad;

function blocked(z: number, k: number, u1: number, u2: number): number {
  if (z >= 1 + k) return 0;
  const lo = Math.abs(z - k), hi = Math.min(1, z + k);
  let total = 0;
  if (k > z) {
    const r2 = Math.min(k - z, 1) ** 2, c = 1 - (1 - r2) ** 1.5;
    total += Math.PI * ((1 - u1 - u2) * r2 + (((u1 + 2 * u2) * 2) / 3) * c - u2 * (r2 - (r2 * r2) / 2));
  }
  const mid = 0.5 * (hi + lo), half = 0.5 * (hi - lo);
  if (half > 0 && z > 0) {
    for (let i = 0; i < NODES; i++) {
      const th = (Math.PI * (i + 0.5)) / NODES, r = mid + half * Math.cos(th);
      const mu = Math.sqrt(Math.max(1 - r * r, 0));
      const inten = 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2;
      const c = (r * r + z * z - k * k) / (2 * r * z);
      total += ((inten * 2 * r * Math.acos(Math.min(1, Math.max(-1, c))) * Math.sin(th) * Math.PI) / NODES) * half;
    }
  }
  return total / (Math.PI * (1 - u1 / 3 - u2 / 6));
}

export function transitCurve(p: Planet, s: Star, n = N): Float64Array {
  const [u1, u2] = limbDarkening(s.teff);
  const k = radiusRatio(p.rp, s), a = scaledAxis(p.period, s), cosi = p.b / a;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let j = 0; j < SUPERSAMPLE; j++) {
      const t = i * CADENCE + ((j + 0.5) / SUPERSAMPLE - 0.5) * CADENCE;
      const ph = (2 * Math.PI * (t - p.t0)) / p.period;
      if (Math.cos(ph) <= 0) continue;
      sum += blocked(a * Math.sqrt(Math.sin(ph) ** 2 + (cosi * Math.cos(ph)) ** 2), k, u1, u2);
    }
    out[i] = 1 - sum / SUPERSAMPLE;
  }
  return out;
}

/** 1 where the middle of the exposure lies inside a transit and there is data. */
export function transitLabel(p: Planet, dur: number, flux: ArrayLike<number>, n = N): Uint8Array {
  const out = new Uint8Array(n);
  for (let k = Math.ceil((-dur - p.t0) / p.period); p.t0 + k * p.period < n * CADENCE + dur; k++) {
    const c = p.t0 + k * p.period;
    const a = Math.max(0, Math.ceil((c - dur / 2) / CADENCE - 0.25));
    const b = Math.min(n - 1, Math.floor((c + dur / 2) / CADENCE + 0.25));
    for (let i = a; i <= b; i++) if (!Number.isNaN(flux[i])) out[i] = 1;
  }
  return out;
}

function median(sorted: Float64Array, m: number): number {
  return m === 0 ? NaN : m % 2 ? sorted[m >> 1] : 0.5 * (sorted[(m >> 1) - 1] + sorted[m >> 1]);
}

function medianOf(v: Float64Array): number {
  return median(v.sort(), v.length);
}

function localTrend(x: Float64Array, half: number): Float64Array {
  const n = x.length, out = new Float64Array(n).fill(NaN), size = 2 * half + 1;
  const y = new Float64Array(size), u = new Float64Array(size), r = new Float64Array(size), tmp = new Float64Array(size);
  for (let i = 0; i < n; i++) {
    if (Number.isNaN(x[i])) continue;
    let m = 0;
    for (let j = Math.max(0, i - half); j < Math.min(n, i + half + 1); j++) {
      if (!Number.isNaN(x[j])) { y[m] = x[j]; u[m] = (j - i) / half; m++; }
    }
    tmp.set(y);
    let a = median(tmp.subarray(0, m).sort(), m), b = 0;
    for (let it = 0; it < 6; it++) {
      for (let k = 0; k < m; k++) { r[k] = y[k] - a - b * u[k]; tmp[k] = Math.abs(r[k]); }
      const c = 5 * 1.4826 * median(tmp.subarray(0, m).sort(), m);
      if (c <= 0) break;
      let w0 = 0, w1 = 0, w2 = 0, v0 = 0, v1 = 0;
      for (let k = 0; k < m; k++) {
        const q = r[k] / c;
        if (Math.abs(q) < 1) {
          const w = (1 - q * q) ** 2;
          w0 += w; w1 += w * u[k]; w2 += w * u[k] * u[k]; v0 += w * y[k]; v1 += w * y[k] * u[k];
        }
      }
      const det = w0 * w2 - w1 * w1;
      if (det < 1e-6 * w0 * w0) { if (w0 > 0) { a = v0 / w0; b = 0; } break; }
      a = (v0 * w2 - v1 * w1) / det; b = (v1 * w0 - v0 * w1) / det;
    }
    out[i] = a;
  }
  return out;
}

export interface Detrended { resid: Float64Array; trend: Float64Array; sigma: number }

export function detrend(flux: ArrayLike<number>): Detrended {
  const f = Float64Array.from(flux), trend = localTrend(f, WINDOW);
  const r = f.map((v, i) => v / trend[i] - 1);
  const med = medianOf(r.filter((v) => !Number.isNaN(v)));
  const sigma = 1.4826 * medianOf(r.filter((v) => !Number.isNaN(v)).map((v) => Math.abs(v - med)));
  return { resid: r.map((v) => v / sigma), trend, sigma };
}

/** Dips beyond 6 sigma are compressed, never cut: a deeper dip must always look deeper. */
export const squash = (x: number) => (x > -6 ? Math.min(x, 5) : -6 - 4 * Math.log1p((-x - 6) / 4));

/** Network input: compressed residual, data mask, compressed trend. Layout [channel][time]. */
export function features({ resid, trend, sigma }: Detrended): Float32Array {
  const n = resid.length, out = new Float32Array(3 * n);
  for (let j = 0; j < n; j++) {
    if (Number.isNaN(resid[j])) continue;
    out[j] = squash(resid[j]) / 3;
    out[n + j] = 1;
    out[2 * n + j] = Math.asinh((trend[j] - 1) / sigma) / 3;
  }
  return out;
}

export function periodGrid(): Float64Array {
  const lo = Math.log(24), hi = Math.log(1200), step = 1 / 1312;
  const m = Math.ceil((hi - lo) / step);
  return Float64Array.from({ length: m }, (_, i) => Math.exp(lo + i * step));
}

function singleEvents(x: Float64Array): Float64Array[] {
  const n = x.length, cs = new Float64Array(n + 1), cn = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    const ok = !Number.isNaN(x[i]);
    cs[i + 1] = cs[i] + (ok ? Math.min(x[i], 5) : 0);
    cn[i + 1] = cn[i] + (ok ? 1 : 0);
  }
  return DURATIONS.map((d) => {
    const h = d >> 1, row = new Float64Array(n).fill(NaN);
    for (let i = h; i < n - (d - h) + 1; i++) {
      const m = cn[i - h + d] - cn[i - h];
      if (m >= 0.6 * d) row[i] = -(cs[i - h + d] - cs[i - h]) / m;
    }
    const v = row.filter((q) => !Number.isNaN(q)).sort();
    if (v.length < 100) return new Float64Array(n).fill(NaN);
    const med = v[v.length >> 1];
    const mad = v.map((q) => Math.abs(q - med)).sort()[v.length >> 1] * 1.4826;
    return row.map((q) => (q - med) / mad);
  });
}

/** What a detector says: how sure it is and when it thinks the transits happen (cadences). */
export interface Claim { score: number; epoch: number; period: number }

function bestSingle(ses: Float64Array[]): Claim {
  const best = { score: -1e9, epoch: 0, period: 0 };
  for (const row of ses) for (let i = 0; i < row.length; i++) if (row[i] > best.score) { best.score = row[i]; best.epoch = i; }
  return best;
}

const S = new Float32Array(N + 1), M = new Float32Array(N + 1);
function splitNaN(row: Float64Array): [Float32Array, Float32Array] {
  return [Float32Array.from(row, (v) => (v === v ? v : 0)), Float32Array.from(row, (v) => (v === v ? 1 : 0))];
}
/** Sums and counts of a series folded at period p, for every integer epoch < p. */
function foldSums(val: Float32Array, ok: Float32Array, p: number): number {
  const n = val.length, m = Math.ceil(p);
  S.fill(0, 0, m); M.fill(0, 0, m);
  for (let k = 0; ; k++) {
    const off = Math.floor(k * p + 0.5);
    if (off >= n) return m;
    const c = Math.min(m, n - off);
    for (let e = 0; e < c; e++) { S[e] += val[off + e]; M[e] += ok[off + e]; }
  }
}
function foldOne(row: Float64Array, p: number, e: number): [number, number, number] {
  let s = 0, m = 0, top = -1e9;
  for (let k = 0; ; k++) {
    const i = Math.floor(k * p + 0.5) + e;
    if (i >= row.length) return [s, m, top];
    const v = row[i];
    if (v === v) { s += v; m++; if (v > top) top = v; }
  }
}

function bestFolded(ses: Float64Array[], periods: Float64Array): Claim {
  const best = { score: 0, epoch: 0, period: 0 };
  for (const row of ses) {
    const [val, ok] = splitNaN(row);
    for (const p of periods) {
      const m0 = foldSums(val, ok, p);
      for (let e = 0; e < m0; e++) {
        if (M[e] < 2 || S[e] <= 0 || S[e] * S[e] <= best.score * best.score * M[e]) continue;
        const [s, m, top] = foldOne(row, p, e), mes = s / Math.sqrt(m);
        if (mes <= best.score || (s - top) / (m - 1) < (0.5 * s) / m) continue;
        best.score = mes; best.epoch = e; best.period = p;
      }
    }
  }
  return best;
}

function smoothLogits(cad: Float32Array, mask: Float32Array): Float64Array {
  const n = cad.length, out = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i++) {
    let s = 0, m = 0;
    for (let j = Math.max(0, i - 1); j < Math.min(n, i + 2); j++) if (mask[j] > 0) { s += Math.min(Math.max(cad[j], -7), 7); m++; }
    if (m >= 2) out[i] = s / m;
  }
  return out;
}

function foldLogits(e: Float64Array, periods: Float64Array, base: number): Claim {
  const d = e.map((v) => v - base), best = { score: -Infinity, epoch: 0, period: 0 };
  d.forEach((v, i) => { if (v > best.score) { best.score = v; best.epoch = i; } });
  const [val, ok] = splitNaN(d);
  for (const p of periods) {
    const m0 = foldSums(val, ok, p);
    for (let k = 0; k < m0; k++) {
      if (M[k] < 2 || S[k] <= 0 || S[k] <= best.score * Math.sqrt(M[k])) continue;
      const [s, m] = foldOne(d, p, k), v = s / Math.sqrt(m);
      if (v > best.score) { best.score = v; best.epoch = k; best.period = p; }
    }
  }
  return best;
}

const METHODS = ["single", "bls", "net", "netfold", "classic", "neural"] as const;
export type Method = (typeof METHODS)[number];
export type Detections = Record<Method, Claim>;
/** Centre and spread of each basic score on quiet stars, in the order of METHODS. */
export type Calibration = [number, number][];

export function detectAll(d: Detrended, feats: Float32Array, cad: Float32Array, starLogit: number, base: number, cal: Calibration): Detections {
  const periods = periodGrid(), ses = singleEvents(d.resid), n = d.resid.length;
  const e = smoothLogits(cad, feats.subarray(n, 2 * n));
  let at = 0, top = -Infinity;
  for (let i = 0; i < n; i++) if (e[i] > top) { top = e[i]; at = i; }
  const four = { single: bestSingle(ses), bls: bestFolded(ses, periods), net: { score: starLogit, epoch: at, period: 0 }, netfold: foldLogits(e, periods, base) };
  // the member of each family that stands out most from quiet stars speaks for it
  const union = (a: 0 | 2): Claim => {
    const x = four[METHODS[a] as "single" | "net"], y = four[METHODS[a + 1] as "bls" | "netfold"];
    const zx = (x.score - cal[a][0]) / cal[a][1], zy = (y.score - cal[a + 1][0]) / cal[a + 1][1];
    return zx >= zy ? { ...x, score: zx } : { ...y, score: zy };
  };
  return { ...four, classic: union(0), neural: union(2) };
}

export function claimedTimes(c: Claim, n = N): number[] {
  if (c.period <= 0) return [c.epoch];
  const out: number[] = [];
  for (let t = c.epoch; t < n - 0.5; t += c.period) out.push(t);
  return out;
}

/** Same rule as in Python: claims without data are skipped; half of the rest, give or take one, must be right. */
export function claimIsRight(c: Claim, label: ArrayLike<number>, hasData: (i: number) => boolean, slack = 2): boolean {
  let hit = 0, seen = 0;
  for (const t of claimedTimes(c, label.length)) {
    const i = Math.floor(t + 0.5);
    let near = false, data = false;
    for (let j = Math.max(0, i - slack); j < Math.min(label.length, i + slack + 1); j++) { if (label[j]) near = true; if (hasData(j)) data = true; }
    hit += +near; seen += +data;
  }
  return hit >= 1 && hit >= 0.5 * (seen - 1);
}

/** Share of quiet stars that score at least this high. `sortedNull` is ascending. */
export function falseAlarmRate(score: number, sortedNull: ArrayLike<number>): number {
  let lo = 0, hi = sortedNull.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (sortedNull[m] < score) lo = m + 1; else hi = m; }
  return (sortedNull.length - lo + 1) / (sortedNull.length + 1);
}
