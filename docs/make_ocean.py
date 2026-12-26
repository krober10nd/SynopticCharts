"""Make the ocean under the storms, synoptic_charts/base/ocean.npz, from the World Ocean Atlas 2023.

    python docs/make_ocean.py            # downloads 12 files of about 5 MB; needs netCDF4

For each month and square degree from 50 S to 50 N, from the mean temperature at each depth:

- ``layer``: depth of the mixed layer in m, where the water is 0.5 C colder than at 10 m;
- ``cooling``: how fast it cools over the 100 m below that, K per 100 m.
"""

import re
import sys
from pathlib import Path

import numpy as np
import requests

SOURCE = "https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/temperature/netcdf/decav91C0/1.00/"
OUT = Path(__file__).parent.parent / "synoptic_charts" / "base" / "ocean.npz"
REACH = 50


def measure(depth: np.ndarray, t: np.ndarray):
    """Layer and cooling for profiles (depth, ...); NaN where the water is too shallow or unknown."""
    shape = t.shape[1:]
    t = t.reshape(len(depth), -1)
    fine = np.arange(0, 401.0, 1.0)
    layer, cooling = np.full(t.shape[1], np.nan), np.full(t.shape[1], np.nan)
    for n in range(t.shape[1]):
        good = np.isfinite(t[:, n])
        if good.sum() < 3 or not good[0]:
            continue
        bottom = depth[good][-1]
        line = np.interp(fine, depth[good], t[good, n])
        colder = np.flatnonzero((line < line[10] - 0.5) & (fine > 10))
        h = fine[colder[0]] if colder.size and fine[colder[0]] <= bottom else bottom
        layer[n] = h
        if bottom >= h + 20:
            below = min(h + 100, bottom)
            cooling[n] = 100 * (np.interp(h, fine, line) - np.interp(below, fine, line)) / (below - h)
    return layer.reshape(shape), cooling.reshape(shape)


def fill(field: np.ndarray) -> np.ndarray:
    """Coasts and land take the nearest value, the date line being no edge."""
    from scipy.ndimage import distance_transform_edt

    wide = np.concatenate([field] * 3, axis=1)
    nearest = distance_transform_edt(np.isnan(wide), return_distances=False, return_indices=True)
    return wide[tuple(nearest)][:, field.shape[1] : 2 * field.shape[1]]


def main():
    import netCDF4

    names = sorted(set(re.findall(r"woa23_decav91C0_t(?:0[1-9]|1[0-2])_01\.nc", requests.get(SOURCE, timeout=60).text)))
    if len(names) != 12:
        sys.exit(f"Expected 12 files, found {names}")
    layers, coolings = [], []
    for name in names:
        reply = requests.get(SOURCE + name, timeout=300)
        reply.raise_for_status()
        with netCDF4.Dataset(name, memory=reply.content) as file:
            depth = np.array(file["depth"][:], dtype=float)
            keep = depth <= 400
            t = np.ma.filled(np.ma.masked_invalid(file["t_an"][0][keep]).astype(float), np.nan)
            lat, lon = np.array(file["lat"][:], dtype=float), np.array(file["lon"][:], dtype=float)
        rows = np.abs(lat) < REACH
        layer, cooling = measure(depth[keep], np.where(np.abs(t) > 60, np.nan, t)[:, rows])
        print(name, "median layer", np.nanmedian(layer), "median cooling", round(float(np.nanmedian(cooling)), 2), flush=True)
        layers.append(np.clip(np.rint(fill(layer)), 1, 255))
        coolings.append(np.clip(np.rint(10 * fill(cooling)), 1, 255))
    np.savez_compressed(OUT, layer=np.array(layers, np.uint8), cooling=np.array(coolings, np.uint8), south=lat[rows][0], west=lon[0])
    print("wrote", OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
