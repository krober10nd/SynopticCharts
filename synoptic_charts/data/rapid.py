"""Air near the ground from the Rapid Refresh (RAP), NOAA's hourly 13 km model.

It is out within the hour, takes in airport, aircraft and radar data every hour, and its
profiles have a level every 25 mb. The HRRR, which starts from it, has the same at 3 km,
but at ten times the size.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from ..below import FIELDS, Air, Column, examine, humidity_of, make_air
from ..exceptions import DataFetchError
from ..mixing import saturation_vapor_pressure

logger = logging.getLogger("synoptic_charts.data.rapid")

LEVELS = (1000, 975, 950, 925, 900, 875, 850, 825, 800, 750, 700, 650, 600, 500)
ROWS, COLUMNS, SPACING_M = 337, 451, 13545.087
LATE = timedelta(minutes=55)  # after its hour, a run is out


def cells(lat, lon) -> Tuple[np.ndarray, np.ndarray]:
    """Row and column, with fractions, of points on the RAP's Lambert grid (true at 25 N, upright at 95 W)."""
    n, radius = np.sin(np.radians(25.0)), 6371229.0
    scale = radius * np.cos(np.radians(25.0)) * np.tan(np.pi / 4 + np.radians(25.0) / 2) ** n / n

    def project(lat, lon):
        rho = scale / np.tan(np.pi / 4 + np.radians(lat) / 2) ** n
        turn = n * np.radians(np.asarray(lon) + 95.0)
        return rho * np.sin(turn), -rho * np.cos(turn)

    x0, y0 = project(16.281, -126.138)
    x, y = project(np.asarray(lat, dtype=float), lon)
    return (y - y0) / SPACING_M, (x - x0) / SPACING_M


@dataclass
class Profiles:
    """One time of a run, on the RAP's own grid."""

    kelvin: np.ndarray  # (level, row, column)
    humidity: np.ndarray  # percent, over water
    surface_hpa: np.ndarray
    surface_kelvin: np.ndarray  # 2 m
    surface_dew: np.ndarray  # 2 m, K

    def at(self, lat, lon) -> Dict[str, np.ndarray]:
        """Bilinear, at any points; NaN outside the grid."""
        where = cells(lat, lon)
        pick = lambda a: map_coordinates(a.astype(float), where, order=1, cval=np.nan)  # noqa: E731
        return {"kelvin": np.stack([pick(a) for a in self.kelvin]), "humidity": np.stack([pick(a) for a in self.humidity]),
                "surface_hpa": pick(self.surface_hpa), "surface_kelvin": pick(self.surface_kelvin), "surface_dew": pick(self.surface_dew)}


def columns(found: Dict[str, np.ndarray]) -> Air:
    q = humidity_of(saturation_vapor_pressure(found["surface_dew"]), found["surface_hpa"])
    return make_air(LEVELS, found["kelvin"], found["humidity"], found["surface_hpa"], found["surface_kelvin"], q)


def newest_run(when: datetime) -> datetime:
    return (when - LATE).replace(minute=0, second=0, microsecond=0)


def fetch(run: datetime, lead: int) -> Profiles:
    """About 1.6 MB."""
    from herbie import Herbie

    import eccodes as ec

    from .fields import _ranges, split_messages

    source = Herbie(run, model="rap", product="awp130pgrb", fxx=lead, priority=["aws", "nomads", "google"], verbose=False)
    data = _ranges(source, rf":(?:TMP|RH):(?:{'|'.join(map(str, LEVELS))}) mb:|:(?:TMP|DPT):2 m above ground:|:PRES:surface:")
    found = {}
    for message in split_messages(data):
        handle = ec.codes_new_from_message(message)
        try:
            if (ec.codes_get(handle, "Nj"), ec.codes_get(handle, "Ni")) != (ROWS, COLUMNS) or not ec.codes_get(handle, "jScansPositively"):
                raise DataFetchError("The RAP is on an unexpected grid")
            found[ec.codes_get(handle, "shortName"), ec.codes_get(handle, "level")] = ec.codes_get_values(handle).reshape(ROWS, COLUMNS).astype(np.float32)
        finally:
            ec.codes_release(handle)
    try:
        return Profiles(np.stack([found["t", p] for p in LEVELS]), np.stack([found["r", p] for p in LEVELS]),
                        found["sp", 0] / 100, found["2t", 2], found["2d", 2])
    except KeyError as error:
        raise DataFetchError(f"RAP {run:%d %b %H} UTC lacks {error}") from None


def fetch_column(run: datetime, lead: int, kept: Optional[Path] = None) -> Column:
    """What the air does to precipitation at one time, on the RAP's own grid. Kept in ``kept`` if given."""
    path = kept / f"rap-{run:%Y%m%d%H}-{lead}.npz" if kept else None
    if path and path.exists():
        try:
            with np.load(path) as file:
                return Column(*(file[f] for f in FIELDS))
        except Exception:  # cut short when the app was stopped
            path.unlink(missing_ok=True)
    p = fetch(run, lead)
    flat = {k: v.reshape(*v.shape[:-2], -1) for k, v in vars(p).items()}
    # In parts, since the sums over many thin layers need room.
    parts = [examine(columns({k: v[..., n : n + 8000].astype(float) for k, v in flat.items()})) for n in range(0, ROWS * COLUMNS, 8000)]
    whole = [np.concatenate([getattr(c, f) for c in parts], axis=-1) for f in FIELDS]
    column = Column(*(a.reshape(*a.shape[:-1], ROWS, COLUMNS).astype(np.float32) for a in whole))
    if path:
        partial = path.with_suffix(".partial")
        with open(partial, "wb") as file:
            np.savez_compressed(file, **vars(column))
        partial.replace(path)
    return column


def spread_out(column: Column, lat: np.ndarray, lon: np.ndarray) -> Column:
    """From the RAP's grid to any points, by straight lines; NaN outside it."""
    i, j = cells(lat, lon)
    a, b = np.clip(i.astype(int), 0, ROWS - 2), np.clip(j.astype(int), 0, COLUMNS - 2)
    s, t = (i - a).astype(np.float32), (j - b).astype(np.float32)
    outside = (i < 0) | (j < 0) | (i > ROWS - 1) | (j > COLUMNS - 1)

    def one(f):
        out = (f[..., a, b] * (1 - s) + f[..., a + 1, b] * s) * (1 - t) + (f[..., a, b + 1] * (1 - s) + f[..., a + 1, b + 1] * s) * t
        return np.where(outside, np.nan, out)

    return Column(*(one(getattr(column, f)).astype(np.float32) for f in FIELDS))
