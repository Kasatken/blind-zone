// The networks run here, so the slider never waits for them. A question with `steps` also walks the whole distance scale;
// a newer walk cancels the older one, single questions slip in between its steps.
import { move, SpiralNet, whiteNoise } from "./science.js";

let meta, nets, pics, walk = 0;
const picture = (i) => Float32Array.from(pics.subarray(i * 16384, (i + 1) * 16384), (v) => v / 255);
const bell = new MessageChannel();            // unlike a timer, not slowed down in a background tab
const pause = () => new Promise((r) => { bell.port1.onmessage = r; bell.port2.postMessage(0); });
const answer = (img) => Object.fromEntries(Object.entries(nets).map(([k, n]) => [k, n.score(img)]));

onmessage = async ({ data }) => {
  if (data.meta) {
    meta = data.meta; pics = new Uint8Array(data.pics);
    nets = Object.fromEntries(Object.entries(meta.nets).map(([k, m]) => [k, new SpiralNet(m, data.nets[k])]));
    return postMessage({ ready: true });
  }
  const { id, galaxy, sharp, target, dim, seed, steps } = data, x = picture(galaxy);
  if (!steps) return postMessage({ id, scores: answer(move(meta, x, sharp, target, dim, whiteNoise(seed))) });
  const me = ++walk;
  for (let i = 0; i < steps.length; i++) {
    await pause();
    if (me !== walk) return;
    postMessage({ id, step: i, scores: answer(move(meta, x, sharp, steps[i], dim, whiteNoise(seed))) });
  }
};
