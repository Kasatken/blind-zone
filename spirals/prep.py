"""Galaxy Zoo 2 files -> small grey pictures, labels and sharpness.

  python -m spirals.prep

Sharpness = galaxy radius / width of a star in the same picture. It is the number of details that fit into a galaxy, and
it falls as 1 / distance when the telescope stays the same.
"""
import io
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy import ndimage as nd

from .config import CROP, DATA, R90, RAW, SIDE, STAR

Q = {"featured": "smooth-or-featured-gz2_featured-or-disk", "face_on": "disk-edge-on-gz2_no", "arms": "has-spiral-arms-gz2_yes",
     "tight": "spiral-winding-gz2_tight", "loose": "spiral-winding-gz2_loose"}


def grain(g):
    """Half-width of the sky noise correlation, pixels: small pictures were enlarged more, so their noise is coarser."""
    out = []
    for y in (0, 296):
        for x in (0, 296):
            c = g[y:y + 128, x:x + 128]
            c = c - nd.gaussian_filter(c, 20)
            keep = np.abs(c) < 4 * 1.4826 * np.median(np.abs(c)) + 1e-6          # no stars or neighbours
            a = np.fft.irfft2(np.abs(np.fft.rfft2(np.where(keep, c, 0))) ** 2)
            if a[0, 0] > 0:
                r = (a[0, :24] + a[:24, 0]) / 2 / a[0, 0]
                if (r < 0.5).any():
                    k = int(np.argmax(r < 0.5))
                    out.append(k - 1 + (r[k - 1] - 0.5) / (r[k - 1] - r[k]))
    return np.median(out) if len(out) >= 3 else np.nan


def picture(im):
    a = (im.width - CROP) // 2
    return np.asarray(im.crop((a, a, a + CROP, a + CROP)).resize((SIDE, SIDE), Image.Resampling.BILINEAR), np.uint8)


def _group(job):
    path, k = job
    out = []
    for r in pq.ParquetFile(path).read_row_group(k, columns=["image"]).column(0).to_pylist():
        im = Image.open(io.BytesIO(r["bytes"])).convert("L")
        out.append((picture(im), grain(np.asarray(im, float)) if im.size == (424, 424) else np.nan))
    return np.stack([p for p, _ in out]), np.array([w for _, w in out])


def build(workers=8):
    files = sorted(RAW.glob("*.parquet"))
    jobs = [(p, k) for p in files for k in range(pq.ParquetFile(p).metadata.num_row_groups)]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_group, jobs, chunksize=4))
    im, w = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    cols = {}
    for name, c in [("id", "id_str"), ("ra", "ra"), ("dec", "dec"), ("votes", "smooth-or-featured-gz2_total-votes")] + \
            [(k, v + "_fraction") for k, v in Q.items()]:
        cols[name] = np.concatenate([pq.ParquetFile(p).read(columns=[c]).column(0).to_numpy(zero_copy_only=False) for p in files])
    q = {k: np.nan_to_num(cols[k].astype(float)) for k in Q}
    label = q["featured"] * q["face_on"] * q["arms"]                    # share of volunteers who got as far as "yes, spiral arms"
    ok = np.isfinite(w)
    sharp = R90 / (STAR * w)
    # the same patch of sky never lands on both sides of a split
    cell = (np.floor(cols["ra"] * 20).astype(np.int64) * 7919 + np.floor(cols["dec"] * 20).astype(np.int64)) * 2654435761 % 2 ** 32 % 100
    split = np.where(cell < 60, 0, np.where(cell < 72, 1, 2))            # 0 train, 1 calibration, 2 test
    np.save(DATA / "pictures.npy", im[ok])
    np.savez(DATA / "table.npz", label=label[ok], sharp=sharp[ok], split=split[ok], votes=cols["votes"][ok].astype(int), id=cols["id"][ok].astype(str),
             ra=cols["ra"][ok].astype(float), dec=cols["dec"][ok].astype(float), tight=q["tight"][ok], loose=q["loose"][ok])
    print("pictures", ok.sum(), "of", len(ok), "| train, calibration, test:", np.bincount(split[ok]))


if __name__ == "__main__":
    build()
