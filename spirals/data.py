"""Pictures and labels in memory."""
import numpy as np

from .config import DATA

TRAIN, CALIBRATE, TEST = 0, 1, 2


class Galaxies:
    def __init__(self):
        z = np.load(DATA / "table.npz")
        self.pictures = np.load(DATA / "pictures.npy", mmap_mode="r")
        self.label, self.sharp, self.split = z["label"].astype(np.float32), z["sharp"].astype(np.float32), z["split"]
        self.tight, self.loose, self.id, self.ra, self.dec = z["tight"], z["loose"], z["id"], z["ra"], z["dec"]
        self.spiral = self.label >= 0.5                 # most volunteers went all the way to "spiral arms: yes"

    def pick(self, split, least=0.0):
        return np.flatnonzero((self.split == split) & (self.sharp >= least))
