// node --test test/spirals.check.mjs : the browser code must repeat what Python computed.
import { readFileSync } from "node:fs";
import test from "node:test";
import assert from "node:assert/strict";
import { move, SpiralNet, whiteNoise } from "../spirals/science.js";

const file = (p) => readFileSync(new URL(p, import.meta.url));
const buf = (p) => { const b = file(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const meta = JSON.parse(file("../public/data/spirals/site.json")), pics = new Uint8Array(buf("../public/data/spirals/galaxies.bin"));
const nets = Object.fromEntries(Object.entries(meta.nets).map(([k, m]) => [k, new SpiralNet(m, buf(`../public/data/spirals/${k}.bin`))]));
const unpack = (s) => new Float32Array(Uint8Array.from(Buffer.from(s, "base64")).buffer);
const fx = JSON.parse(file("spirals.json")).map((f) => ({ ...f, white: unpack(f.white), moved: unpack(f.moved) }));
const picture = (i) => Float32Array.from(pics.subarray(i * 16384, (i + 1) * 16384), (v) => v / 255);

test("a galaxy moved away looks the same as in Python", () => {
  for (const f of fx) {
    const y = move(meta, picture(f.galaxy), meta.galaxies[f.galaxy].sharp, f.target, f.dim, f.white);
    assert.ok(Math.max(...y.map((v, i) => Math.abs(v - f.moved[i]))) < 2e-3);
  }
});
test("both networks give the same answer as PyTorch", () => {
  for (const f of fx) for (const k in nets) assert.ok(Math.abs(nets[k].score(f.moved) - f.scores[k]) < 0.12, `${k}: ${nets[k].score(f.moved)} vs ${f.scores[k]}`);
});
test("noise is standard and repeatable", () => {
  const w = whiteNoise(7), m = w.reduce((a, b) => a + b) / w.length, s = Math.sqrt(w.reduce((a, b) => a + (b - m) ** 2, 0) / w.length);
  assert.ok(Math.abs(m) < 0.03 && Math.abs(s - 1) < 0.03);
  assert.deepEqual(whiteNoise(7).slice(0, 9), w.slice(0, 9));
});
test("one answer is quick enough for a slider", () => {
  const x = picture(0); nets.plain.score(x); const t = performance.now(); for (let i = 0; i < 5; i++) nets.plain.score(x);
  const ms = (performance.now() - t) / 5; console.log(`one picture: ${ms.toFixed(0)} ms`); assert.ok(ms < 400);
});
