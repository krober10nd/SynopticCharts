"""Radar mosaics over the lower 48, from NOAA's Multi-Radar Multi-Sensor system (MRMS).

Composite reflectivity, the strongest echo in each column, after quality control.
A new mosaic comes out every 2 minutes on a 0.01 degree grid, about 1.5 MB each.
It is kept here on a 0.02 degree grid, in whole dBZ.
"""

import gzip
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..exceptions import DataFetchError
from .fields import _get

logger = logging.getLogger("synoptic_charts.data.mrms")

BUCKET = "https://noaa-mrms-pds.s3.amazonaws.com"
PRODUCT = "CONUS/MergedReflectivityQCComposite_00.50"
LOWEST = "CONUS/ReflectivityAtLowestAltitude_00.50"  # from the lowest beam that sees each point, about 0.5 to 3 km up
ROWS, COLUMNS = 3500, 7000  # of the source, 0.01 degree, from 55 to 20 N and 130 to 60 W
STEP = 0.02
LAT = 20 + STEP * (np.arange(1750) + 0.5)
LON = -130 + STEP * (np.arange(3500) + 0.5)
UNSEEN, CLEAR = -128, -32  # no radar covers it; no echo
APART = timedelta(minutes=4)  # farthest a mosaic may be from the time asked for


def _names(hour: datetime, product: str = PRODUCT) -> List[Tuple[datetime, str]]:
    """Mosaics that start in one hour."""
    prefix = f"{product}/{hour:%Y%m%d}/MRMS_{product.partition('/')[2]}_{hour:%Y%m%d-%H}"
    text = _get(f"{BUCKET}/?list-type=2&prefix={prefix}").decode()
    return [(datetime.strptime(stamp, "%Y%m%d-%H%M%S"), key)
            for key, stamp in re.findall(r"<Key>([^<]*_(\d{8}-\d{6})\.grib2\.gz)</Key>", text)]


def available(start: datetime, end: datetime, product: str = PRODUCT) -> List[Tuple[datetime, str]]:
    """Times and names of the mosaics between two times, oldest first."""
    first = start.replace(minute=0, second=0, microsecond=0)
    hours = [first + timedelta(hours=n) for n in range(int((end - first) / timedelta(hours=1)) + 1)]
    with ThreadPoolExecutor(4) as pool:
        found = sorted(f for names in pool.map(lambda hour: _names(hour, product), hours) for f in names)
    return [f for f in found if start <= f[0] <= end]


def nearest(found: Sequence[Tuple[datetime, str]], when: datetime) -> Optional[Tuple[datetime, str]]:
    best = min(found, key=lambda f: abs(f[0] - when), default=None)
    return best if best and abs(best[0] - when) <= APART else None


def reduce(values: np.ndarray) -> np.ndarray:
    """Source rows (north first) to the grid used here: the strongest of each four, in whole dBZ.

    The source marks no coverage as -999 and no echo as -99.
    """
    blocks = values.reshape(values.shape[0] // 2, 2, values.shape[1] // 2, 2).max(axis=(1, 3))[::-1]
    return np.where(blocks <= -900, UNSEEN, np.clip(np.rint(blocks), CLEAR, 80)).astype(np.int8)


def decode(data: bytes) -> np.ndarray:
    import eccodes as ec

    handle = ec.codes_new_from_message(data)
    try:
        if (ec.codes_get(handle, "Nj"), ec.codes_get(handle, "Ni")) != (ROWS, COLUMNS) or ec.codes_get(handle, "jScansPositively"):
            raise DataFetchError("The radar mosaic is on an unexpected grid")
        return reduce(ec.codes_get_values(handle).astype(np.float32).reshape(ROWS, COLUMNS))
    finally:
        ec.codes_release(handle)


def fetch(key: str, cache: Optional[Path] = None) -> np.ndarray:
    """One mosaic, (latitude, longitude), both increasing. Kept in ``cache`` if given."""
    kept = cache / (re.search(r"\d{8}-\d{6}", key).group() + ".npz") if cache else None
    if kept and kept.exists():
        try:
            with np.load(kept) as file:
                return file["echo"]
        except Exception:  # cut short when the app was stopped
            kept.unlink(missing_ok=True)
    echo = decode(gzip.decompress(_get(f"{BUCKET}/{key}")))
    if kept:
        partial = kept.with_suffix(".partial")
        with open(partial, "wb") as file:
            np.savez_compressed(file, echo=echo)
        partial.replace(kept)
    return echo


def tidy(cache: Path, before: datetime) -> None:
    for path in cache.glob("*.npz"):
        if path.stem < f"{before:%Y%m%d-%H%M%S}":
            path.unlink(missing_ok=True)
