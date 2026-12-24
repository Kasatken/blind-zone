"""Choose stars and download their TESS-SPOC light curves from MAST.

  python -m blindspot.fetch select     # write data/catalogs/selection.csv
  python -m blindspot.fetch download   # resumable, stops at the size cap
"""
import csv, http.client, random, ssl, sys, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import certifi

from .config import CATALOGS, DATA, MAX_DOWNLOAD_BYTES, RAW, SECTORS, SEED

HOST = "archive.stsci.edu"
BASE = f"https://{HOST}/hlsps/tess-spoc"
FILE_BYTES = 165_000            # typical size of a 30-minute light curve


def url_for(tic, sector):
    t = f"{tic:016d}"
    return (f"{BASE}/s{sector:04d}/target/{t[:4]}/{t[4:8]}/{t[8:12]}/{t[12:]}/"
            f"hlsp_tess-spoc_tess_phot_{t}-s{sector:04d}_tess_v1_lc.fits")


def path_for(tic, sector):
    return RAW / f"s{sector:04d}" / f"{tic}.fits"


def sector_ids(sector):
    with open(CATALOGS / f"targets_s{sector:04d}.csv") as f:
        next(f)
        return {int(line.split(",", 1)[0]) for line in f}


def bright_ids(sector, lo=7.0, hi=11.5):
    with open(CATALOGS / f"mit_2min_S{sector:03d}.csv", errors="replace") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return [int(r["TICID"]) for r in rows if lo <= float(r["Tmag"]) <= hi]


def disk_usage():
    return sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())


def select():
    """Real planets / false positives first, then random quiet stars up to the size cap."""
    rng = random.Random(SEED)
    toi = {}
    with open(CATALOGS / "toi.csv") as f:
        for r in csv.DictReader(f):
            toi.setdefault(int(r["tid"]), set()).add(r["tfopwg_disp"])
    with open(CATALOGS / "tess_eb.csv") as f:
        ebs = {int(r["tess_id"]) for r in csv.DictReader(f)}

    rows, used = [], set()
    for s in SECTORS:
        available = sector_ids(s)
        for tic in sorted(set(toi) & available - used):
            d = toi[tic]
            if d & {"KP", "CP"}:
                role = "planet"
            elif d <= {"FP"}:
                role = "false_positive"
            else:
                continue
            rows.append((tic, s, role)); used.add(tic)
    budget = int((MAX_DOWNLOAD_BYTES * 0.985 - disk_usage()) / FILE_BYTES) - len(rows)
    share = budget // len(SECTORS)
    for s in SECTORS:
        pool = sorted(set(bright_ids(s)) & sector_ids(s) - set(toi) - ebs - used)
        for tic in rng.sample(pool, share):
            rows.append((tic, s, "quiet")); used.add(tic)
    with open(CATALOGS / "selection.csv", "w", newline="") as f:
        csv.writer(f).writerows([("tic", "sector", "role"), *rows])
    print(Counter((s, r) for _, s, r in rows), "total", len(rows))


_tls = ssl.create_default_context(cafile=certifi.where())
_local = threading.local()       # one keep-alive connection per worker
errors = Counter()


def _get(url):
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = _local.conn = http.client.HTTPSConnection(HOST, timeout=20, context=_tls)
    try:
        conn.request("GET", url.split(HOST, 1)[1], headers={"User-Agent": "blind-spot/0.1"})
        r = conn.getresponse()
        return r.status, r.read()        # raises IncompleteRead on truncated bodies
    except Exception:
        conn.close(); _local.conn = None
        raise


def fetch_one(tic, sector, tries=10):
    p = path_for(tic, sector)
    if p.exists():
        return "cached"
    p.parent.mkdir(parents=True, exist_ok=True)
    for k in range(tries):               # the archive drops a share of connections
        try:
            status, body = _get(url_for(tic, sector))
            if status == 404:
                return "404"
            if status == 200 and body.startswith(b"SIMPLE") and len(body) % 2880 == 0:
                tmp = p.with_suffix(".part"); tmp.write_bytes(body); tmp.rename(p)
                return "ok"
            errors[f"HTTP {status}"] += 1
        except Exception as e:
            errors[type(e).__name__] += 1
        time.sleep(min(0.3 * 2 ** k, 6))
    return "failed"


def download(workers=8):
    with open(CATALOGS / "selection.csv") as f:
        jobs = [(int(r["tic"]), int(r["sector"])) for r in csv.DictReader(f)]
    t0, stats, used = time.time(), Counter(), disk_usage()
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(jobs), 64):               # small batches so the cap is respected
            if used + 64 * FILE_BYTES * 1.1 > MAX_DOWNLOAD_BYTES:
                print("size cap reached"); break
            for fut in as_completed([ex.submit(fetch_one, *j) for j in jobs[i:i + 64]]):
                stats[fut.result()] += 1
            used = disk_usage()
            print(f"{sum(stats.values())}/{len(jobs)} {dict(stats)} retries {dict(errors)} {used / 1e6:.0f} MB {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    {"select": select, "download": download}[sys.argv[1]]()
