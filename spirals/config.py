"""Second part of the project: paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "spirals" / "data"         # not under data/: blindspot.fetch counts everything there against its own limit
RAW, ARTIFACTS = DATA / "raw", ROOT / "artifacts" / "spirals"
SITE, FIXTURES = ROOT / "web" / "public" / "data" / "spirals", ROOT / "web" / "test" / "spirals.json"
SEED = 20261228

SIDE = 128              # network input, pixels
CROP = 192              # central part of the 424-pixel Galaxy Zoo picture that is kept
R90 = 50.0              # every Galaxy Zoo 2 picture is scaled so that the galaxy's radius (90% of light) is 50 pixels
STAR = 3.2              # width of a star (FWHM) / correlation half-width of the sky noise, both in picture pixels;
                        # measured on 4135 field stars, constant from the sharpest pictures to the most blurred
NOISE = 3.5 / 255       # sky noise of a typical picture
SHARP, FAIR = 7.8, 6.5  # sharpness needed to trust volunteers' labels when testing / when training
MIN_SHARP = 1.3         # the end of the scale: a galaxy barely larger than a star
