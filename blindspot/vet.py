"""Second stage on real stars: download target pixels, ask `pixels.vet` who fades, count what the check is worth.

  python -m blindspot.vet plan           # source, number of files and total size; downloads nothing
  python -m blindspot.vet download yes   # resumable; keeps a small extract of every file in cache/pixels
  python -m blindspot.vet catalogues yes # transit times (NASA Exoplanet Archive) and neighbours (Gaia DR3)
  python -m blindspot.vet signals        # the project's own signals -> artifacts/vet/signals.json
  python -m blindspot.vet real           # known planets and false positives -> artifacts/vet/real.json, result.json, table.md
"""
import csv, json, ssl, sys, tempfile, time, urllib.error, urllib.parse, urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from . import pixels
from .config import ARTIFACTS, CACHE, CADENCE, MAX_PIXEL_BYTES, SEED
from .prep import WINDOW, local_trend
from .synth import FOLDS

MIRROR = "https://stpubdata.s3.amazonaws.com/mast/hlsp/tess-spoc"
TAP_TOI = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TAP_GAIA = "https://dc.g-vo.org/tap/sync"          # Gaia DR3 at the GAVO data centre, Heidelberg
REACH = 120.0           # arcsec: neighbours looked up around every star
STAMPS, TOI, GAIA = CACHE / "pixels", CACHE / "toi_ephemeris.csv", CACHE / "gaia"
OUT = ARTIFACTS / "vet"
BINARY, MORE = 29986808, (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13)      # the suspected binary: every 30-minute sector


def url_for(tic, sector):
    t = f"{tic:016d}"
    return f"{MIRROR}/s{sector:04d}/target/{t[:4]}/{t[4:8]}/{t[8:12]}/{t[12:]}/hlsp_tess-spoc_tess_phot_{t}-s{sector:04d}_tess_v1_tp.fits"


def real_objects():
    return [o | dict(fold=k) for k in range(FOLDS) for o in json.loads((ARTIFACTS / f"real_fold{k}.json").read_text())]


def signals():
    return json.loads((ARTIFACTS / "signals.json").read_text())


def jobs():
    """(tic, sector) of every file needed: suspected binary and signals first."""
    out = [(BINARY, s) for s in MORE] + [(s["tic"], s["sector"]) for s in signals()] + [(o["tic"], o["sector"]) for o in real_objects()]
    return list(dict.fromkeys(out))


def ask(url, method="GET", data=None, timeout=60, tries=6):
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    why = ""
    for k in range(tries):
        try:
            q = urllib.request.Request(url, method=method, data=data, headers={"User-Agent": "blind-spot/0.1"})
            with urllib.request.urlopen(q, timeout=timeout, context=context) as r:
                return r.headers, r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, None
            why = f"HTTP {e.code} {e.read()[:600]}"
        except OSError as e:
            why = repr(e)
        time.sleep(min(2 ** k, 15))
    raise SystemExit(f"no answer from {urllib.parse.urlsplit(url).netloc}: {why}")


def stamp_path(tic, sector):
    return STAMPS / f"{tic}_s{sector:04d}.npz"


def plan():
    todo = [j for j in jobs() if not stamp_path(*j).exists()]
    with ThreadPoolExecutor(16) as ex:
        size = [int(h["Content-Length"]) for h, _ in ex.map(lambda j: ask(url_for(*j), "HEAD"), todo) if h]
    print(f"{MIRROR}\n{len(size)} files, {sum(size) / 1e9:.2f} GB to transfer; {len(todo) - len(size)} missing; extracts go to {STAMPS}")


def extract(tic, sector):
    """Keep what the check needs: good cadences, flux, aperture, sky coordinates and the header facts."""
    out = stamp_path(tic, sector)
    if out.exists():
        return "cached"
    head, body = ask(url_for(tic, sector))
    if body is None:
        return "404"
    if not body.startswith(b"SIMPLE") or len(body) % 2880:
        return "broken"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / f"x-s{sector:04d}_tp.fits"; p.write_bytes(body)
        s = pixels.read(p)
        with fits.open(p, memmap=False) as h:
            t, c, q = (np.asarray(h[1].data[k], float) for k in ("TIME", "CADENCENO", "QUALITY"))
            f = h[1].data["FLUX"].astype(float)
            info = {k: h[0].header.get(k) for k in ("RA_OBJ", "DEC_OBJ", "PMRA", "PMDEC", "TESSMAG")}
            sky = h[2].header.tostring()
    ok = np.isfinite(t) & (q == 0)
    t0 = float(np.median(t[ok] - (c[ok] - c[0]) * CADENCE))            # time of cadence 0, as in prep.load_fits
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(tmp, t=s["t"], flux=s["flux"].astype(np.float32), aperture=s["aperture"], sky=sky, t0=t0, sector=sector,
                        info=json.dumps({k: float(v) if isinstance(v, (int, float)) else None for k, v in info.items()}))
    tmp.rename(out)
    return "ok"


def load(tic, sector):
    z = np.load(stamp_path(tic, sector))
    return dict(t=z["t"], flux=z["flux"].astype(float), aperture=z["aperture"], wcs=WCS(fits.Header.fromstring(str(z["sky"]))),
                sector=sector, t0=float(z["t0"]), info=json.loads(str(z["info"])))


def catalogues(workers=4):
    """Transit times of the known objects and every Gaia star that could matter within 2 arcmin."""
    q = "select toi,tid,tfopwg_disp,ra,dec,st_tmag,pl_orbper,pl_orbpererr1,pl_tranmid,pl_tranmiderr1,pl_trandurh,pl_trandep,pl_rade from toi"
    if not TOI.exists():
        TOI.write_bytes(ask(TAP_TOI + "?" + urllib.parse.urlencode(dict(query=q, format="csv")))[1])
    GAIA.mkdir(parents=True, exist_ok=True)

    def one(job):
        p = GAIA / f"{job[0]}.csv"
        if p.exists():
            return
        i = load(*job)["info"]
        q = (f"SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag FROM gaia.dr3lite "
             f"WHERE DISTANCE(ra, dec, {i['RA_OBJ']:.6f}, {i['DEC_OBJ']:.6f}) < {REACH / 3600:.6f} AND phot_g_mean_mag < {min(20.0, i['TESSMAG'] + 10):.2f}")
        body = ask(TAP_GAIA, "POST", urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode())[1]
        if body.startswith(b"source_id"):
            p.write_bytes(body)
    first = {}
    for j in jobs():
        first.setdefault(j[0], j)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, first.values()))
    print("stars with Gaia neighbours:", len(list(GAIA.glob("*.csv"))), "of", len(first))


def toi_rows():
    with open(TOI) as f:
        return {r["toi"]: r for r in csv.DictReader(f)}


def tess_mag(g, rp, colour):
    """TESS magnitude from Gaia (Stassun et al. 2019); without a colour, a typical G - T."""
    if np.isfinite(colour):
        return g - 0.00522555 * colour ** 3 + 0.0891337 * colour ** 2 - 0.633923 * colour + 0.0324473
    return rp if np.isfinite(rp) else g - 0.43


def field(tic, stamp):
    """(star, neighbours) with coordinates moved to the date of the observation."""
    i, year = stamp["info"], 2000 + (np.median(stamp["t"]) + 2457000 - 2451545) / 365.25
    num = lambda v: float(v) if v not in ("", None, "null") else np.nan

    def moved(ra, dec, pmra, pmdec, epoch):
        k = (year - epoch) / 3.6e6
        return ra + np.nan_to_num(pmra) * k / np.cos(np.radians(dec)), dec + np.nan_to_num(pmdec) * k
    ra, dec = moved(i["RA_OBJ"], i["DEC_OBJ"], num(i["PMRA"]), num(i["PMDEC"]), 2000.0)     # TIC positions are for the year 2000
    star, near = dict(ra=ra, dec=dec, tmag=i["TESSMAG"], gaia=None), []
    if not (GAIA / f"{tic}.csv").exists():
        return star, near
    with open(GAIA / f"{tic}.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        a, d = moved(*(num(r[k]) for k in ("ra", "dec", "pmra", "pmdec")), 2016.0)
        g, bp, rp = (num(r[f"phot_{k}_mean_mag"]) for k in ("g", "bp", "rp"))
        near.append(dict(name=f"Gaia DR3 {r['source_id']}", ra=a, dec=d, tmag=float(tess_mag(g, rp, bp - rp))))
    same = [s for s in near if pixels.separation((s["ra"], s["dec"]), (ra, dec)) < 3 and abs(s["tmag"] - star["tmag"]) < 1]
    if same:
        me = min(same, key=lambda s: pixels.separation((s["ra"], s["dec"]), (ra, dec)))
        near.remove(me); star |= dict(ra=me["ra"], dec=me["dec"], gaia=me["name"])
    return star, near


def check(o, known):
    """Verdict for one catalogued object in the sector the project already uses."""
    r, s = known[o["toi"]], load(o["tic"], o["sector"])
    star, near = field(o["tic"], s)
    period, epoch, hours = float(r["pl_orbper"]), float(r["pl_tranmid"]) - 2457000, float(r["pl_trandurh"])
    v = pixels.vet(s, pixels.event_times(s["t"], period, epoch), hours / 24, star, near, period)
    maps = v.pop("_maps", None)
    return {k: o[k] for k in ("tic", "toi", "sector", "role", "fold", "period", "depth", "tmag")} | dict(
        flagged=bool(o["far"]["neural"] <= 0.02 and o["located"]["neural"]), hours=hours, neighbours=len(near)) | v, maps


def neat(v):
    """Short numbers for the JSON files."""
    if isinstance(v, dict):
        return {k: neat(x) for k, x in v.items() if k[0] != "_"}
    if isinstance(v, (list, tuple)):
        return [neat(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(f"{v:.6g}") if abs(v) < 1e6 else None
    return v.item() if isinstance(v, np.generic) else v


def aperture_curve(s):
    """Flattened light curve of the pipeline aperture: (time, relative dip)."""
    f = (s["flux"] * s["aperture"]).sum((1, 2))
    i = np.round((s["t"] - s["t"][0]) / CADENCE).astype(int)
    x = np.full(i[-1] + 1, np.nan); x[i] = f / np.median(f)
    y = (x / local_trend(x, WINDOW) - 1)[i]
    ok = np.isfinite(y)
    return s["t"][ok], y[ok]


def binary(period=2.1185, day=24.68, second=0.504, hours=2.0):
    """TIC 29986808 over 12 sectors: ephemeris, depth of both eclipses, and where the light is lost in each sector."""
    S = [load(BINARY, k) for k in MORE]
    t, y = (np.concatenate(v) for v in zip(*(aperture_curve(s) for s in S)))
    away = lambda p, e: np.abs((t - e + p / 2) % p - p / 2)

    def score(p, e):
        m = away(p, e) < 0.045
        return -y[m].mean() * m.sum() ** .5
    epoch = S[0]["t0"] + day
    for dp, de in ((5e-5, 0.01), (5e-6, 0.002)):
        _, period, epoch = max((score(p, e), p, e) for p in period + dp * np.arange(-12, 13) for e in epoch + de * np.arange(-6, 7))
    out = dict(tic=BINARY, period=period, epoch_btjd=epoch, second_phase=second, eclipses=[])
    for k in (0.0, second):
        m, rows = away(period, epoch + k * period) < 0.02, []
        for s in S:
            star, near = field(BINARY, s)
            v = pixels.vet(s, pixels.event_times(s["t"], period, epoch + k * period), hours / 24, star, near, period)
            v = {q: v[q] for q in ("verdict", "why", "events", "snr", "offset", "offset_err", "ra", "dec", "also") if q in v} | dict(sector=s["sector"])
            if v["offset"] is not None:
                v |= dict(east=(v["ra"] - star["ra"]) * np.cos(np.radians(star["dec"])) * 3600, north=(v["dec"] - star["dec"]) * 3600)
            rows.append(v)
        seen = np.array([(v["east"], v["north"]) for v in rows if "east" in v])
        depth = float(-y[m].mean())
        # a star fainter than this could not cause the dip even by vanishing completely
        faintest = star["tmag"] - 2.5 * np.log10(depth)
        able = sorted((pixels.separation((q["ra"], q["dec"]), (star["ra"], star["dec"])), q["tmag"], q["name"]) for q in near if q["tmag"] < faintest)
        out["eclipses"].append(dict(phase=k, depth=depth, depth_err=float(y[m].std() / m.sum() ** .5), verdicts=dict(Counter(v["verdict"] for v in rows)),
                                    mean_east=seen[:, 0].mean(), mean_north=seen[:, 1].mean(), error=seen.std(0, ddof=1).max() / len(seen) ** .5,
                                    faintest=faintest, nearest_able=able[0] if able else None, sectors=rows))
    return out


def check_signals():
    """Every signal of the project: its deepest dip alone, and folded when the network claimed a period."""
    out = []
    for g in signals():
        s = load(g["tic"], g["sector"]); star, near = field(g["tic"], s)
        when, hours = s["t0"] + g["day"], max(g["hours"], 1.0)
        row = dict(tic=g["tic"], sector=g["sector"], note=g["note"], hours=hours, neighbours=len(near), single=pixels.vet(s, [when], hours / 24, star, near))
        period = (g["review"] or {}).get("period") or g["period"]
        if period > 0:
            row["period"] = period
            row["folded"] = pixels.vet(s, pixels.event_times(s["t"], period, when), hours / 24, star, near, period)
        out.append(row)
        for k in ("single", "folded"):
            if k in row:
                v = row[k]; print(g["tic"], g["note"], k, v["verdict"], v["why"], f"snr {v['snr']:.1f}", "offset", v["offset"] and round(v["offset"], 1), v["culprit"], len(v["also"]))
    b = binary()
    print(f"TIC {BINARY}: P = {b['period']:.5f} d")
    for e in b["eclipses"]:
        print(f"  phase {e['phase']}: {e['depth'] * 100:.2f}%, {e['verdicts']}, mean offset {e['mean_east']:+.1f} {e['mean_north']:+.1f} +- {e['error']:.1f} arcsec, "
              f"nearest star bright enough: {e['nearest_able']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signals.json").write_text(json.dumps(neat(dict(signals=out, binary=b)), indent=1))


def wilson(k, n, z=1.96):
    """95% interval of a share."""
    if n == 0:
        return 0.0, 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (p + z * z / (2 * n) - h) / d, (p + z * z / (2 * n) + h) / d


def _one(o, known):
    return check(o, known)[0]


def real(workers=6):
    known, objs = toi_rows(), real_objects()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(partial(_one, known=known), objs, chunksize=8))
    pc = lambda v: f"{100 * v:.1f}%".replace(".", ",")
    cell = lambda k, n: "{} из {}: {} ({}–{})".format(k, n, *map(pc, wilson(k, n)))
    groups = {"Все объекты": lambda r: True, "Только фолды 1 и 2, нетронутые при настройке": lambda r: r["fold"] > 0,
              "Отмеченные нейросетью": lambda r: r["flagged"], "Отмеченные нейросетью, фолды 1 и 2": lambda r: r["flagged"] and r["fold"] > 0}
    result, lines = {}, ["| | Отсеяно ложных сигналов | Потеряно планет |", "|---|---|---|"]
    for name, pick in groups.items():
        n = {role: Counter(r["verdict"] for r in rows if pick(r) and r["role"] == role) for role in ("false_positive", "planet")}
        result[name] = {k: dict(v) | dict(total=v.total(), rejected=wilson(v[pixels.NEIGHBOUR], v.total())) for k, v in n.items()}
        lines.append(f"| {name} | " + " | ".join(cell(v[pixels.NEIGHBOUR], v.total()) for v in n.values()) + " |")
    lines += ["", "| Доля, прошедшая отбор | Известные планеты | Известные ложные сигналы | Разница, пункты (95%) |", "|---|---|---|---|"]
    rng = np.random.default_rng(SEED)
    for name, passed in (("Только нейросеть", lambda r: r["flagged"]), ("Нейросеть и проверка пикселей", lambda r: r["flagged"] and r["verdict"] != pixels.NEIGHBOUR)):
        a, b = (np.array([passed(r) for r in rows if r["role"] == role]) for role in ("planet", "false_positive"))
        d = rng.binomial(len(a), a.mean(), 20000) / len(a) - rng.binomial(len(b), b.mean(), 20000) / len(b)
        lo, hi = np.percentile(d, [2.5, 97.5])
        result[name] = dict(planet=wilson(a.sum(), len(a)), false_positive=wilson(b.sum(), len(b)), difference=[a.mean() - b.mean(), lo, hi])
        pt = lambda v: f"{100 * v:+.1f}".replace(".", ",").replace("-", "−")
        lines.append(f"| {name} | {cell(a.sum(), len(a))} | {cell(b.sum(), len(b))} | {pt(a.mean() - b.mean())} ({pt(lo)} … {pt(hi)}) |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "real.json").write_text(json.dumps(neat(rows), indent=1)); (OUT / "result.json").write_text(json.dumps(neat(result), indent=1, ensure_ascii=False))
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def download(workers=8):
    STAMPS.mkdir(parents=True, exist_ok=True)
    todo, stats = jobs(), Counter()
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(todo), 32):                             # small batches so the cap is respected
            if sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file()) > MAX_PIXEL_BYTES:
                print("size cap reached"); break
            stats.update(ex.map(lambda j: extract(*j), todo[i:i + 32]))
            print(f"{sum(stats.values())}/{len(todo)} {dict(stats)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        plan()
    elif sys.argv[1:] == ["download", "yes"]:
        download()
    elif sys.argv[1:] == ["catalogues", "yes"]:
        catalogues()
    elif sys.argv[1:] in (["signals"], ["real"]):
        {"signals": check_signals, "real": real}[sys.argv[1]]()
    else:
        raise SystemExit(__doc__)
