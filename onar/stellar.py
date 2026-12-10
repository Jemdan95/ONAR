"""Linear CK04 grid interpolation for photon-weighted passband contrasts."""
from itertools import product
from pathlib import Path

from astropy.io import fits
import numpy as np


def ck04_photons(root, temperature, metallicity, gravity):
    """Return native wavelengths (Å) and relative photons per unit wavelength."""
    grid = Path(root) / "grid/ck04models"
    catalog = fits.getdata(grid / "catalog.fits", 1)
    entries = {tuple(map(float, row["INDEX"].split(","))): row["FILENAME"].strip()
               for row in catalog}
    coordinates = np.asarray(list(entries))
    axes = []
    for axis, target in zip(coordinates.T, (temperature, metallicity, gravity)):
        ticks = np.unique(axis)
        if not ticks[0] <= target <= ticks[-1]:
            raise ValueError(f"Stellar parameter {target} outside the CK04 grid.")
        lo, hi = ticks[ticks <= target][-1], ticks[ticks >= target][0]
        if lo == hi:
            axes.append([(lo, 1.0)])
        else:
            ratio = (target - lo) / (hi - lo)
            axes.append([(lo, 1 - ratio), (hi, ratio)])
    wave, flux = None, None
    for corner in product(*axes):
        point, weights = zip(*corner)
        if point not in entries:
            raise ValueError(f"Missing CK04 interpolation corner {point}.")
        filename, column = entries[point].rstrip("]").split("[")
        table = fits.getdata(grid / filename, 1)
        if wave is None:
            wave = np.asarray(table["WAVELENGTH"], dtype=float)
            flux = np.zeros_like(wave)
        elif not np.array_equal(wave, table["WAVELENGTH"]):
            raise ValueError("CK04 corner spectra must share their wavelength grid.")
        values = table[column]
        if not np.any(values > 0):
            raise ValueError(f"Empty CK04 spectrum at {point}.")
        flux += np.prod(weights) * values
    # F_lambda * lambda / (hc); the constant cancels in the contrast integral.
    return wave, flux * wave
