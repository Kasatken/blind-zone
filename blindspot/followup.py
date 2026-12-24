"""Second look: does an unexplained dip come back when TESS returned to the same star?

  python -m blindspot.followup          # ask the archive which sectors exist (slow), download, search
  python -m blindspot.followup cached   # only sectors already known and downloaded
"""
import json, sys, warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits

from . import fetch
from .classical import single_events
from .config import ARTIFACTS, CADENCE, DATA, MAX_DOWNLOAD_BYTES
from .hunt import measure
from .prep import detrend

SECTORS = range(1, 97)
OUT = DATA / "followup"


def observed(tic, sector, tries=6):
    """Sectors in which TESS saw this star, from the TESScut service; None if it does not answer."""
    h = fits.getheader(fetch.path_for(tic, sector))
    import certifi, ssl, urllib.request
    url = f"https://mast.stsci.edu/tesscut/api/v0.1/sector?ra={h['RA_OBJ']}&dec={h['DEC_OBJ']}"
    for _ in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=10, context=ssl.create_default_context(cafile=certifi.where())) as r:
                return sorted({int(q["sector"]) for q in json.load(r)["results"]})
        except Exception:
            fetch.time.sleep(2)
    return None


def available(tic, sector, tries=12):
    """True / False, or None when the archive never answered."""
    for _ in range(tries):
        try:
            conn = getattr(fetch._local, "head", None) or fetch.http.client.HTTPSConnection(fetch.HOST, timeout=6, context=fetch._tls)
            fetch._local.head = conn
            conn.request("HEAD", fetch.url_for(tic, sector).split(fetch.HOST, 1)[1])
            r = conn.getresponse(); r.read()
            if r.status in (200, 404):
                return r.status == 200
        except Exception:
            conn.close(); fetch._local.head = None
        fetch.time.sleep(0.5)
    return None


def load_binned(path):
    """Any cadence -> 30-minute means, same quality cuts as the main sample."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(path, memmap=False) as h:
            d = h[1].data
            t, f, q = (np.asarray(d[c], float) for c in ("TIME", "PDCSAP_FLUX", "QUALITY"))
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
    t, f = t[ok], f[ok] / np.median(f[ok])
    i = ((t - t[0]) / CADENCE).astype(int)
    n = np.bincount(i)
    with np.errstate(invalid="ignore"):
        x = np.bincount(i, f) / n
    x[n < 0.5 * np.median(n[n > 0])] = np.nan
    return t[0], x


def look(sig, pool, cached=False):
    tic, seen, dips = sig["tic"], [], []
    memo = OUT / f"{tic}_sectors.json"                    # the archive is slow: ask once
    status = {int(k): v for k, v in json.loads(memo.read_text()).items()} if memo.exists() else {}
    ask = []
    if not cached:
        seen_by_tess = observed(tic, sig["sector"]) if not memo.exists() or None in status.values() else None
        ask = [s for s in (seen_by_tess or SECTORS) if status.get(s) is None]
    status.update(zip(ask, pool.map(lambda s: available(tic, s), ask)))
    OUT.mkdir(parents=True, exist_ok=True); memo.write_text(json.dumps(status))
    for s in [s for s, v in status.items() if v]:
        p = OUT / f"{tic}_s{s:04d}.fits"
        if not p.exists():
            if fetch.disk_usage() > MAX_DOWNLOAD_BYTES - 3_000_000:
                print("size cap reached"); break
            p.parent.mkdir(parents=True, exist_ok=True)
            for _ in range(25):
                try:
                    code, body = fetch._get(fetch.url_for(tic, s))
                    if code == 200 and body.startswith(b"SIMPLE"):
                        p.write_bytes(body); break
                except Exception:
                    fetch.time.sleep(1)
        if not p.exists():
            continue
        t0, x = load_binned(p)
        r, _, sigma = detrend(x)
        ses = np.nanmax(np.where(np.isnan(e := single_events(r)), -np.inf, e), axis=0)
        found, left = [], ses.copy()
        while (c := int(np.argmax(left))) >= 0 and left[c] > 6 and len(found) < 6:
            i, depth, hours, edge, disturbed = measure(r, sigma, c)
            found.append(dict(time=round(float(t0 + i * CADENCE), 3), ses=round(float(left[c]), 1), depth=round(float(depth), 6),
                              hours=round(float(hours), 1), edge=edge, disturbed=disturbed,
                              alike=bool(0.6 * sig["depth"] < depth < 1.6 * sig["depth"] and not edge and not disturbed)))
            left[max(0, c - 16):c + 17] = -np.inf
        seen.append(s); dips.append(dict(sector=s, noise_ppm=round(sigma * 1e6), dips=found))
    return dict(tic=tic, sectors=seen, unanswered=[s for s in SECTORS if status.get(s) is None], detail=dips)


def main():
    signals = [s for s in json.loads((ARTIFACTS / "signals.json").read_text()) if s["note"] == "open"]
    with ThreadPoolExecutor(3) as pool:
        out = [look(s, pool, "cached" in sys.argv[1:]) for s in signals]
    (ARTIFACTS / "followup.json").write_text(json.dumps(out, indent=1))
    for o in out:
        print("TIC", o["tic"], "sectors", o["sectors"], "unanswered", len(o["unanswered"]))
        for d in o["detail"]:
            print("  s", d["sector"], "noise", d["noise_ppm"], "ppm", d["dips"])


if __name__ == "__main__":
    main()
