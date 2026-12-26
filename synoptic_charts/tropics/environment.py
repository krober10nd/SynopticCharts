"""What surrounds a cyclone in the numerical models, and where they put its center.

Two sets of fields: the sea-level pressure and 10 m wind of the American and European models at 0.25 degrees, for
the storm itself; and the American model at 1 degree, for the sea and air around it.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from ..data import fields
from ..data.fields import DataFetchError
from .potential import Potential, potential_intensity
from .storms import Track
from .vortex import KM, polar

logger = logging.getLogger("synoptic_charts.tropics.environment")

LEVELS = [1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300, 250, 200, 150, 100, 70, 50]
RING_KM = (200.0, 800.0)  # far enough from the core to leave the storm's own wind out, near enough to matter
SEA_KM = 200.0
INSTANT = r"(?:anl|\d+ hour fcst)"


@dataclass
class Grid:
    """Fields on a regular grid, both axes increasing. ``west`` may lie past the date line."""

    lat: np.ndarray
    lon: np.ndarray
    values: Dict[str, np.ndarray]

    def sample(self, name: str, lat, lon, order: int = 1) -> np.ndarray:
        """Values between the grid points; NaN outside."""
        i = (np.asarray(lat, dtype=float) - self.lat[0]) / (self.lat[1] - self.lat[0])
        j = (np.asarray(lon, dtype=float) - self.lon[0]) / (self.lon[1] - self.lon[0])
        if self.lon[-1] - self.lon[0] > 358:  # the whole way round
            padded = np.concatenate([self.values[name], self.values[name][:, :1]], axis=1)
            return map_coordinates(padded, [i, j % self.lon.size], order=order, cval=np.nan)
        return map_coordinates(self.values[name], [i, j], order=order, cval=np.nan)


def cut(whole: Grid, box: Sequence[float]) -> Grid:
    """Part of a global grid, west, east, south, north; east may pass 180."""
    west, east, south, north = box
    step = whole.lon[1] - whole.lon[0]
    j = np.arange(int(np.floor((west - whole.lon[0]) / step)), int(np.ceil((east - whole.lon[0]) / step)) + 1)
    i = np.flatnonzero((whole.lat >= south - 1e-6) & (whole.lat <= north + 1e-6))
    return Grid(whole.lat[i], whole.lon[0] + step * j,
                {k: v[np.ix_(i, j % whole.lon.size)].astype(np.float32) for k, v in whole.values.items()})


# ---- Fetching

def _gather(data: bytes) -> Grid:
    out: Dict[str, np.ndarray] = {}
    lat = lon = None
    for r in fields.decode(data, None):
        lat, lon = r.lat, r.lon
        out.setdefault(f"{r.name}{r.level}" if r.level in LEVELS and r.name in ("t", "q", "u", "v") else r.name, r.values)
    if lat is None:
        raise DataFetchError("The model file held none of the fields")
    return Grid(lat, lon, out)


def fetch_surface(model: str, cycle: datetime, lead: int, config, land: bool = False) -> Grid:
    """Sea-level pressure in hPa and 10 m wind over the whole world, and the land if asked for."""
    if model == "GFS":
        search = f":(?:PRMSL:mean sea level|[UV]GRD:10 m above ground{'|LAND:surface' if land else ''}):{INSTANT}"
    else:
        search = ":(?:msl|10u|10v):sfc:"
    found = _gather(fields._ranges(fields._source(model, cycle, lead, config), search))
    v = found.values
    try:
        kept = {"pressure": v.get("prmsl", v.get("msl")) / 100, "east": v["10u"], "north": v["10v"]}
    except (KeyError, TypeError):
        raise DataFetchError(f"{model} has no wind or pressure at {lead} hours yet") from None
    if land and "lsm" in v:
        kept["land"] = v["lsm"]
    return Grid(found.lat, found.lon, kept)


def fetch_around(cycle: datetime, lead: int, config) -> Grid:
    """Sea, temperature, humidity and wind of the American model at 1 degree, over the whole world."""
    from herbie import Herbie

    levels = "|".join(map(str, LEVELS))
    search = (f":(?:(?:TMP|SPFH):(?:{levels}) mb|[UV]GRD:(?:850|250) mb|TMP:surface|LAND:surface|PRMSL:mean sea level):{INSTANT}")
    source = Herbie(cycle, model="gfs", product="pgrb2.1p00", fxx=lead, save_dir=str(config.cache_dir), verbose=False)
    v = _gather(fields._ranges(source, search))
    missing = [k for k in ("t1000", "t600", "u850", "u250", "prmsl", "lsm") if k not in v.values]
    surface = v.values.get("t") if "t" in v.values else v.values.get("t0", v.values.get("skt"))
    if missing or surface is None:
        raise DataFetchError(f"The GFS at 1 degree has no {', '.join(missing) or 'surface temperature'} at {lead} hours yet")
    values = {"sea": np.where(v.values["lsm"] > 0.5, np.nan, surface), "pressure": v.values["prmsl"] / 100}
    for p in LEVELS:
        if f"t{p}" in v.values:
            values[f"t{p}"] = v.values[f"t{p}"]
            # Humidity is not given at the highest levels in every version; there is next to none there.
            q = np.clip(v.values.get(f"q{p}", np.zeros_like(surface)), 0, 0.05)
            values[f"r{p}"] = q / (1 - q)
    for p in (850, 250):
        values[f"u{p}"], values[f"v{p}"] = v.values[f"u{p}"], v.values[f"v{p}"]
    return Grid(v.lat, v.lon, values)


def fetch_many(work, leads: Sequence[int], workers: int = 3) -> Dict[int, object]:
    """Results by lead. A run still being published ends where its files do.

    Raises:
        DataFetchError: If not even the first is there.
    """
    def one(lead):
        for last in (False, True):
            try:
                return work(lead)
            except DataFetchError as error:
                logger.info(f"{lead} h: {error}")
                return error
            except OSError as error:  # a dropped connection
                if last:
                    return DataFetchError(f"Download failed: {type(error).__name__}")

    with ThreadPoolExecutor(workers) as pool:
        found = dict(zip(leads, pool.map(one, leads)))
    if isinstance(found[leads[0]], DataFetchError):
        raise found[leads[0]]
    out = {}
    for lead in leads:
        if isinstance(found[lead], DataFetchError):
            break
        out[lead] = found[lead]
    return out


# ---- Where a model has the storm

@dataclass
class Center:
    lat: float
    lon: float
    pressure: float
    wind: float  # strongest at 10 m within 300 km, m/s
    radius: float  # where that is, km


def find_center(grid: Grid, lat: float, lon: float, within: float = 250.0) -> Optional[Center]:
    """The low nearest to a first guess, if it is still a closed one with some wind around it."""
    y, x = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    away, _ = polar(y, x, (lat, lon))
    p = grid.values["pressure"]
    soft = gaussian_filter(p, 1.0, mode="nearest")
    # Farther from the guess, a low must be deeper to be taken for the same storm.
    cost = np.where(away <= within, soft + 2.0 * (away / within) ** 2, np.inf)
    if not np.isfinite(cost).any():
        return None
    i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
    center = float(grid.lat[i]), float(grid.lon[j])
    for _ in range(3):  # between the grid points: the middle of the deepest part
        r, _ = polar(y, x, center)
        near = r <= 100
        weight = np.where(near, np.clip(p[near].max() - p, 0, None), 0) ** 2
        if weight.sum() <= 0:
            return None
        center = float((weight * y).sum() / weight.sum()), float((weight * x).sum() / weight.sum())
    r, _ = polar(y, x, center)
    speed = np.hypot(grid.values["east"], grid.values["north"])
    ring, inner = (r > 350) & (r < 450), r <= 300
    if not ring.any() or float(p[ring].mean() - p[r <= 100].min()) < 1.5 or float(speed[inner].max()) < 7:
        return None
    k = np.where(inner, speed, -1).argmax()
    return Center(*center, float(p[r <= 100].min()), float(speed.ravel()[k]), float(r.ravel()[k]))


def follow(grids: Dict[int, Grid], start: Tuple[float, float], motion: Tuple[float, float], offset: float = 0.0) -> Dict[int, Center]:
    """The storm through a run, from where it is seen now, until it is lost.

    Args:
        motion: East and north, m/s, for the first guess at the second time.
        offset: Hours from the first position to the first grid.
    """
    out: Dict[int, Center] = {}
    lat, lon, before = start[0], start[1], None
    speed = motion
    for lead in sorted(grids):
        hours = offset if before is None else lead - before
        guess = lat + speed[1] * hours * 3.6 / KM, lon + speed[0] * hours * 3.6 / (KM * np.cos(np.radians(lat)))
        found = find_center(grids[lead], *guess, within=300.0 if before is None else 100 + 30.0 * hours)
        if found is None:
            break
        if before is not None and hours:
            step = 3.6 * hours / KM
            new = (found.lon - lon) * np.cos(np.radians(lat)) / step, (found.lat - lat) / step
            speed = tuple(0.5 * (a + b) for a, b in zip(speed, new))
        out[lead], lat, lon, before = found, found.lat, found.lon, lead
    return out


# ---- What the intensity model needs

@dataclass
class Surroundings:
    """At each asked point: potential intensity, sea temperature, shear and humidity."""

    potential: np.ndarray  # m/s
    sea: np.ndarray  # K
    outflow: np.ndarray  # K
    shear: np.ndarray  # m/s
    shear_toward: np.ndarray  # degrees clockwise from north
    humidity: np.ndarray  # relative, at 600 mb, 0 to 1
    pressure: np.ndarray  # hPa
    deficit: np.ndarray  # how dry the air at 600 mb is, against how much the sea can add: 0 is saturated


def entropy_deficit(sea, near_t, near_r, middle_t, middle_r, pressure) -> np.ndarray:
    """Tang and Emanuel (2012): (saturated less actual entropy at 600 mb) / (saturated at the sea less that of the air just above)."""
    from .potential import entropy, mixing_ratio, saturation

    dry = entropy(middle_t, mixing_ratio(saturation(middle_t), 600.0), 600.0) - entropy(middle_t, middle_r, 600.0)
    gain = entropy(sea, mixing_ratio(saturation(sea), pressure), pressure) - entropy(near_t, near_r, 950.0)
    return np.clip(dry / np.maximum(gain, 1.0), 0, 10)


def surroundings(grids: Dict[int, Grid], points: Sequence[Tuple[int, float, float]]) -> Surroundings:
    """Means in a ring around each (lead, latitude, longitude). NaN potential where there is no sea near."""
    from .potential import EPSILON, saturation

    rows = []
    levels = [p for p in LEVELS if f"t{p}" in next(iter(grids.values())).values]
    for lead, lat, lon in points:
        g = grids[lead]
        i = np.flatnonzero(np.abs(g.lat - lat) <= RING_KM[1] / KM + 1)
        wide = RING_KM[1] / KM / np.cos(np.radians(min(abs(lat) + 7, 80))) + 1
        j = np.flatnonzero(np.abs((g.lon - lon + 180) % 360 - 180) <= wide)
        y, x = np.meshgrid(g.lat[i], g.lon[j], indexing="ij")
        r, _ = polar(y, x, (lat, lon))
        area = np.cos(np.radians(y))
        part = lambda name: g.values[name][np.ix_(i, j)]  # noqa: E731
        sea = part("sea")
        ring = (r >= RING_KM[0]) & (r <= RING_KM[1])

        def mean(name, where):
            values = part(name)
            good = where & np.isfinite(values)
            return float((values * area)[good].sum() / area[good].sum()) if good.any() else np.nan

        # Air over land is no guide to what the storm draws on.
        wet = ring & np.isfinite(sea)
        over = wet if wet.sum() >= 10 else ring
        rows.append([mean("sea", r <= SEA_KM), mean("pressure", over), *(mean(f"t{p}", over) for p in levels), *(mean(f"r{p}", over) for p in levels),
                     *(mean(k, ring) for k in ("u850", "v850", "u250", "v250"))])
    a = np.array(rows).T
    n = len(levels)
    t, ratio = a[2 : 2 + n], a[2 + n : 2 + 2 * n]
    limit: Potential = potential_intensity(a[0], a[1], levels, t, ratio)
    k = levels.index(600)
    humidity = 600 * ratio[k] / (EPSILON + ratio[k]) / saturation(t[k])
    east, north = a[-2] - a[-4], a[-1] - a[-3]
    return Surroundings(limit.wind, a[0], limit.outflow, np.hypot(east, north), np.degrees(np.arctan2(east, north)) % 360, np.clip(humidity, 0, 1), a[1],
                        entropy_deficit(a[0], t[levels.index(950)], ratio[levels.index(950)], t[k], ratio[k], a[1]))


@lru_cache(maxsize=1)
def _ocean() -> Tuple[np.ndarray, np.ndarray, float, float]:
    with np.load(Path(__file__).parent.parent / "base" / "ocean.npz") as file:
        return file["layer"].astype(float), file["cooling"] / 10.0, float(file["south"]), float(file["west"])


def ocean_along(lat, lon, month: int) -> Tuple[np.ndarray, np.ndarray]:
    """Usual depth of the mixed layer (m), and cooling below it (K per 100 m), in a month: World Ocean Atlas 2023."""
    layer, cooling, south, west = _ocean()
    i = np.clip(np.atleast_1d(np.asarray(lat, dtype=float)) - south, 0, layer.shape[1] - 1)
    j = (np.atleast_1d(np.asarray(lon, dtype=float)) - west) % 360
    return tuple(map_coordinates(np.concatenate([v[month - 1], v[month - 1][:, :1]], axis=1), [i, j], order=1) for v in (layer, cooling))


def land_share(land: Grid, lat, lon, km: float = 30.0) -> np.ndarray:
    """Share of land within a distance of each point: the center and eight points around it."""
    lat, lon = np.atleast_1d(np.asarray(lat, dtype=float)), np.atleast_1d(np.asarray(lon, dtype=float))
    total = land.sample("land", lat, lon)
    for a in np.radians(np.arange(0, 360, 45)):
        total = total + land.sample("land", lat + km / KM * np.cos(a), lon + km / KM * np.sin(a) / np.cos(np.radians(lat)))
    return np.clip(np.nan_to_num(total / 9), 0, 1)


def maps_of(grid: Grid, box: Sequence[float]) -> Grid:
    """Potential intensity and shear over an area, for the map; shear is smoothed to leave out the storm's own wind."""
    g = cut(grid, box)
    levels = [p for p in LEVELS if f"t{p}" in g.values]
    limit = potential_intensity(g.values["sea"], g.values["pressure"], levels, np.stack([g.values[f"t{p}"] for p in levels]),
                                np.stack([g.values[f"r{p}"] for p in levels]))
    soft = lambda k: gaussian_filter(g.values[k].astype(float), 3.0, mode="nearest")  # noqa: E731
    east, north = soft("u250") - soft("u850"), soft("v250") - soft("v850")
    return Grid(g.lat, g.lon, {"potential": limit.wind, "shear": np.hypot(east, north), "shear_east": east, "shear_north": north})


def track_of(centers: Dict[int, Center]) -> Track:
    hours = sorted(centers)
    return Track(np.array(hours, dtype=float), np.array([centers[h].lat for h in hours]), np.array([centers[h].lon for h in hours]),
                 np.array([centers[h].wind for h in hours]))
