import { TransitNet, type NetMeta } from "./net";
import { N, type Calibration, type Method, type Planet } from "./science";

export interface SiteStar {
  tic: number; sector: number; kind: "lab" | "real" | "game"; tmag: number; teff: number; rad: number; mass: number;
  planets?: { toi: string; period: number; dur: number; t0: number; rp: number }[];
}
export interface RealObject {
  tic: number; toi: string; role: "planet" | "false_positive"; period: number; radius: number; transits: number;
  far: Record<Method, number>; ok: Record<Method, boolean>;
  pixels?: "star" | "neighbour" | "unclear"; // second stage: who fades in the images, the star or something next to it
  shape?: "planet" | "binary" | "unclear"; // third stage: whose dip has this shape
}
export interface Signal { review: { period: number; phase: number; first: number; second: number; ctoi: boolean; source?: number; pixels?: "star"; shape?: "binary" } | null; tic: number; sector: number; day: number; hours: number; depth: number; radius: number; period: number; far: number; tmag: number; note: "gap" | "synchronous" | "binary" | "neighbour" | "open" | "disturbed" }
export interface Count {
  rehearsal: { size: string; usable: number; hidden: number; found: number; repaired: number | null; true: number | null; covered: number | null }[];
  sky: { stars: number; classes: Record<string, { found: number; really: number; per_100: number; interval: [number, number] }> };
}
export type Recipes = Record<string, Record<string, { neural: number; classic: number; gain: [number, number, number] }>>;
export type MapKey = Method | "both"; // both: network and classics sharing one false-alarm budget
export interface Head { both: number; bothGain: [number, number]; net: number; classic: number; netCi: [number, number]; classicCi: [number, number]; diff: number; diffCi: [number, number] }
export interface Site {
  net: NetMeta; base: number; cal: Calibration; stars: SiteStar[];
  game: { star: number; planet: Planet | null; right: Record<Method, boolean> }[];
  nulls: Record<Method, number[]>;
  map: { p: number[]; r: number[]; alphas: number[]; n: number[][]; frac: Record<MapKey, number[][][]> };
  byTransits: { groups: string[]; n: number[]; stat: Record<Method, [number, number, number][][]> };
  real: RealObject[]; signals: Signal[]; rival: Method[]; head: Record<"all" | "one" | "many" | "clean" | "neptunes" | "giants", Head>;
  totals: { injections: number; stars: number };
  count?: Count; recipes?: Recipes;
}
export interface Loaded { site: Site; curves: Float32Array }

export const NET: Method = "neural"; // star-level score and folded hints together
export const SHOWN: Method[] = ["net", "bls", "single"].map((m) => (m === "net" ? NET : (m as Method)));

const url = (f: string) => `${import.meta.env.BASE_URL}data/${f}`;
async function get(f: string): Promise<Response> {
  const r = await fetch(url(f));
  if (!r.ok) throw new Error(`${f}: ${r.status}`);
  return r;
}
export async function loadSite(): Promise<Loaded> {
  const [site, curves] = await Promise.all([get("site.json").then((r) => r.json()), get("curves.bin").then((r) => r.arrayBuffer())]);
  return { site, curves: new Float32Array(curves) };
}
export const loadNet = async (meta: NetMeta) => new TransitNet(meta, await (await get("net.bin")).arrayBuffer());
export const curveOf = (l: Loaded, i: number) => l.curves.subarray(i * N, (i + 1) * N);
