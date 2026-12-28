// The same distance model and network as in Python (spirals/far.py, spirals/net.py). site/test checks that they agree.
export const SIDE = 128;

/** Gaussian blur as an n x n matrix whose rows sum to one; with `unit` the rows keep the variance of white noise. */
export function rows(sigma, unit = false, n = SIDE) {
  const s = Math.max(sigma, 1e-3), K = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    let sum = 0, sq = 0;
    for (let j = 0; j < n; j++) sum += K[i * n + j] = Math.exp(-0.5 * ((i - j) / s) ** 2);
    for (let j = 0; j < n; j++) sq += (K[i * n + j] /= sum) ** 2;
    if (unit) for (let j = 0, r = Math.sqrt(sq); j < n; j++) K[i * n + j] /= r;
  }
  return K;
}

/** K * x * K^T, skipping the zeros far from the diagonal. */
export function spread(K, x, n = SIDE) {
  const half = (() => { let h = 0; const m = n >> 1; while (h < m - 1 && K[m * n + m + h + 1] > 1e-7) h++; return h; })();
  const t = new Float32Array(n * n), out = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let k = Math.max(0, i - half); k <= Math.min(n - 1, i + half); k++) {
    const w = K[i * n + k];
    for (let j = 0; j < n; j++) t[i * n + j] += w * x[k * n + j];
  }
  for (let j = 0; j < n; j++) for (let k = Math.max(0, j - half); k <= Math.min(n - 1, j + half); k++) {
    const w = K[j * n + k];
    for (let i = 0; i < n; i++) out[i * n + j] += w * t[i * n + k];
  }
  return out;
}

export const starSigma = (c, sharp) => c.unit / sharp / (2 * Math.sqrt(2 * Math.LN2));
export const grainSigma = (c, sharp) => c.unit / sharp / c.star / (2 * Math.sqrt(Math.LN2));

// mean over rows of the sum of squared weights: how much of white noise survives a blur
function kept(sigma, n = SIDE) {
  const K = rows(sigma); let s = 0;
  for (let i = 0; i < K.length; i++) s += K[i] * K[i];
  return s / n;
}

/** The galaxy `x` (0..1, sharpness `sharp`) at sharpness `target`, with the sky noise of the survey times `dim`. */
export function move(c, x, sharp, target, dim, white) {
  const add = Math.sqrt(Math.max(0, starSigma(c, target) ** 2 - starSigma(c, sharp) ** 2)), y = spread(rows(add), x);
  const g0 = grainSigma(c, sharp), left = kept(Math.hypot(add, g0)) / kept(g0), amp = c.noise * Math.sqrt(Math.max(0, dim * dim - left * left));
  const g = amp > 0 ? spread(rows(grainSigma(c, target), true), white) : null;
  for (let i = 0; i < y.length; i++) y[i] = Math.min(1, Math.max(0, y[i] + (g ? amp * g[i] : 0)));
  return y;
}

/** Repeatable white noise. */
export function whiteNoise(seed, n = SIDE * SIDE) {
  let a = seed >>> 0; const out = new Float32Array(n);
  const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  for (let i = 0; i < n; i += 2) { const r = Math.sqrt(-2 * Math.log(1 - u())), p = 2 * Math.PI * u(); out[i] = r * Math.cos(p); if (i + 1 < n) out[i + 1] = r * Math.sin(p); }
  return out;
}

export class SpiralNet {
  /** meta: { convs: [{ in, out, k, stride }], head }, bin: per layer int8 weights, then float32 scales and biases. */
  constructor(meta, bin) {
    let at = 0;
    this.convs = meta.convs.map((m) => {
      const n = m.in * m.out * m.k * m.k, q = new Int8Array(bin, at, n); at += n + ((4 - (n % 4)) % 4);
      const scale = new Float32Array(bin, at, m.out); at += 4 * m.out;
      const bias = new Float32Array(bin, at, m.out); at += 4 * m.out;
      const w = new Float32Array(n), per = n / m.out;
      for (let i = 0; i < n; i++) w[i] = q[i] * scale[(i / per) | 0];
      return { ...m, w, bias };
    });
    this.head = new Float32Array(bin, at, meta.head); at += 4 * meta.head;
    this.bias = new Float32Array(bin, at, 1)[0];
  }

  conv(m, x, n) {
    const { in: ci, out: co, k, stride: s, w, bias } = m, p = k >> 1, N = Math.ceil(n / s), P = n + 2 * p;
    const pad = new Float32Array(ci * P * P), out = new Float32Array(co * N * N);
    for (let c = 0; c < ci; c++) for (let y = 0; y < n; y++) pad.set(x.subarray((c * n + y) * n, (c * n + y + 1) * n), (c * P + y + p) * P + p);
    for (let o = 0; o < co; o++) {
      const O = out.subarray(o * N * N, (o + 1) * N * N).fill(bias[o]);
      for (let c = 0; c < ci; c++) for (let a = 0; a < k; a++) {
        const W = (((o * ci + c) * k) + a) * k;
        for (let y = 0; y < N; y++) {
          const from = (c * P + y * s + a) * P, to = y * N;
          if (k === 3) {
            const w0 = w[W], w1 = w[W + 1], w2 = w[W + 2];
            for (let i = 0, j = from; i < N; i++, j += s) O[to + i] += w0 * pad[j] + w1 * pad[j + 1] + w2 * pad[j + 2];
          } else for (let b = 0; b < k; b++) { const v = w[W + b]; for (let i = 0, j = from + b; i < N; i++, j += s) O[to + i] += v * pad[j]; }
        }
      }
    }
    return [out, N];
  }

  /** Picture 0..1 -> logit of "volunteers would see spiral arms". */
  score(img) {
    const relu = (v) => { for (let i = 0; i < v.length; i++) if (v[i] < 0) v[i] = 0; return v; };
    let x = Float32Array.from(img, (v) => 4 * v - 0.5), n = SIDE, i = 0;
    [x, n] = this.conv(this.convs[i++], x, n); relu(x);
    while (i < this.convs.length) {
      [x, n] = this.conv(this.convs[i++], x, n); relu(x);
      const a = relu(this.conv(this.convs[i++], x, n)[0]), b = this.conv(this.convs[i++], a, n)[0];
      for (let j = 0; j < x.length; j++) x[j] = Math.max(0, x[j] + b[j]);
    }
    let out = this.bias; const per = n * n;
    for (let c = 0; c < this.head.length; c++) { let s = 0; for (let j = c * per; j < (c + 1) * per; j++) s += x[j]; out += this.head[c] * s / per; }
    return out;
  }
}
