// The neural network, in full: dilated convolutions, ReLU and additions. Batch norm is folded
// into the convolution weights at export time (blindspot/export.py), so nothing else is needed.
import { N } from "./science";

export interface NetMeta { ch: number; k: number; dilations: number[]; layers: { name: string; shape: number[]; offset: number }[] }

/** IEEE half -> float; weights are shipped as float16 to halve the download. */
export function unpackHalf(buf: ArrayBuffer): Float32Array {
  const h = new Uint16Array(buf), out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const s = h[i] & 0x8000 ? -1 : 1, e = (h[i] >> 10) & 31, f = h[i] & 1023;
    out[i] = e === 0 ? s * f * 2 ** -24 : s * (1 + f / 1024) * 2 ** (e - 15);
  }
  return out;
}

export class TransitNet {
  private w = new Map<string, Float32Array>();
  constructor(private meta: NetMeta, buf: ArrayBuffer) {
    const all = unpackHalf(buf);
    for (const l of meta.layers) this.w.set(l.name, all.subarray(l.offset, l.offset + l.shape.reduce((a, b) => a * b, 1)));
  }

  private conv(x: Float32Array, name: string, inp: number, out: number, k: number, dil: number, relu: boolean): Float32Array {
    const w = this.w.get(name + ".weight")!, b = this.w.get(name + ".bias")!, y = new Float32Array(out * N), half = k >> 1;
    for (let o = 0; o < out; o++) {
      const row = y.subarray(o * N, (o + 1) * N).fill(b[o]);
      for (let c = 0; c < inp; c++) {
        const src = x.subarray(c * N, (c + 1) * N);
        for (let q = 0; q < k; q++) {
          const v = w[(o * inp + c) * k + q], shift = (q - half) * dil;
          const from = Math.max(0, -shift), to = Math.min(N, N - shift);
          for (let t = from; t < to; t++) row[t] += v * src[t + shift];
        }
      }
      if (relu) for (let t = 0; t < N; t++) if (row[t] < 0) row[t] = 0;
    }
    return y;
  }

  run(feats: Float32Array): { cad: Float32Array; star: number } {
    const { ch, k, dilations } = this.meta;
    let h = this.conv(feats, "stem", 3, ch, 7, 1, true);
    dilations.forEach((d, i) => {
      const r = this.conv(this.conv(h, `b${i}.a`, ch, ch, k, d, true), `b${i}.b`, ch, ch, 1, 1, false);
      for (let j = 0; j < r.length; j++) r[j] += h[j];
      h = r;
    });
    for (let j = 0; j < h.length; j++) if (h[j] < 0) h[j] = 0;
    const o = this.conv(h, "head", ch, 2, 1, 1, false), cad = o.slice(0, N);
    let top = -Infinity;
    for (let t = 0; t < N; t++) { if (!feats[N + t]) o[N + t] = -30; if (o[N + t] > top) top = o[N + t]; }
    let s = 0;
    for (let t = 0; t < N; t++) s += Math.exp(o[N + t] - top);
    return { cad, star: top + Math.log(s) - 3 };
  }
}
