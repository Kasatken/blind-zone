"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CATALOGS = DATA / "catalogs"
RAW = DATA / "raw"
ARTIFACTS = ROOT / "artifacts"

SECTORS = (1, 5, 14)          # 30-minute FFI sectors: south, south/equator, north
SEED = 20261224
MAX_DOWNLOAD_BYTES = 400_000_000   # hard cap for everything under data/

CADENCE = 1800.0 / 86400.0    # days
N_CADENCES = 1312             # fixed grid length, one TESS sector at 30 min (multiple of 32)
