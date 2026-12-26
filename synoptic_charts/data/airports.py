"""Temperature and wet bulb at airports, and how far a model is off around them.

The newest report of every airport comes in one small file from NOAA's Aviation Weather
Center. Past ones come from the Iowa Environmental Mesonet.
"""

import csv
import gzip
import io
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Tuple
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from scipy.spatial import cKDTree

from ..below import FREEZING, humidity_of, wet_bulb
from ..exceptions import DataFetchError
from ..mixing import saturation_vapor_pressure

logger = logging.getLogger("synoptic_charts.data.airports")

NEWEST = "https://aviationweather.gov/data/cache/metars.cache.csv.gz"
PAST = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
STATIONS = "https://mesonet.agron.iastate.edu/geojson/network/AZOS.geojson"
OLDEST = timedelta(minutes=75)  # most airports report once an hour
# A model's error at one airport is best guessed from others with weights exp(-distance / REACH_KM). A little weight for
# "no error" (NONE) keeps far ones from counting fully. Chosen on winter dates before July 2024, each airport left out in turn.
REACH_KM, NONE, NEIGHBORS = 35.0, 0.1, 40
ODD = 6.0  # C: a reading this far from what its neighbors say is dropped


@dataclass
class Readings:
    lat: np.ndarray
    lon: np.ndarray
    time: np.ndarray  # datetime64[s], UTC
    celsius: np.ndarray
    wet: np.ndarray  # wet bulb, C

    def __len__(self) -> int:
        return len(self.lat)


def make_readings(rows, when: datetime) -> Readings:
    """From (lat, lon, height in m, time, temperature and dew point in C), the newest for each airport by ``when``."""
    newest = {}
    for lat, lon, height, at, celsius, dew in rows:
        if not (15 < lat < 60 and -140 < lon < -50 and -60 < celsius < 55 and -80 < dew <= celsius + 0.6 and when - OLDEST <= at <= when):
            continue
        if (lat, lon) not in newest or newest[lat, lon][1] < at:
            newest[lat, lon] = height, at, celsius, min(dew, celsius)
    if not newest:
        raise DataFetchError(f"No airport readings for {when:%d %b %H:%M} UTC")
    place, found = np.array(list(newest)), list(newest.values())
    height, celsius, dew = (np.array([f[k] for f in found], dtype=float) for k in (0, 2, 3))
    hpa = 1013.25 * (1 - np.clip(height, -100, 5000) / 44331) ** 5.255
    wet = wet_bulb(celsius + FREEZING, humidity_of(saturation_vapor_pressure(dew + FREEZING), hpa), hpa) - FREEZING
    return Readings(place[:, 0], place[:, 1], np.array([f[1] for f in found], dtype="datetime64[s]"), celsius, wet)


def _read(url: str, timeout: int = 60) -> bytes:
    with urlopen(Request(url, headers={"User-Agent": "SynopticCharts"}), timeout=timeout) as reply:
        return reply.read()


def parse_newest(text: str) -> list:
    lines = text.splitlines()
    start = next((n for n, line in enumerate(lines) if line.startswith("raw_text,")), None)
    if start is None:
        raise DataFetchError("Unexpected reply from the Aviation Weather Center")
    names = lines[start].split(",")
    lat, lon, at, celsius, dew = (names.index(k) for k in ("latitude", "longitude", "observation_time", "temp_c", "dewpoint_c"))
    out = []
    for row in csv.reader(lines[start + 1 :]):
        try:
            # Height is the last column, and may be missing.
            height = float(row[-1]) if row[-1] else 0.0
            out.append((float(row[lat]), float(row[lon]), height if height < 9000 else 0.0,
                        datetime.fromisoformat(row[at][:19]), float(row[celsius]), float(row[dew])))
        except (ValueError, IndexError):
            continue
    return out


def newest(when: datetime) -> Readings:
    """The latest report of every airport, 0.3 MB."""
    try:
        return make_readings(parse_newest(gzip.decompress(_read(NEWEST)).decode("utf-8", "replace")), when)
    except OSError as error:
        raise DataFetchError(f"Airport readings could not be read: {error}") from None


def past(when: datetime) -> Readings:
    """The latest reports at some time in the past, for airports in the lower 48. Takes half a minute, since the archive is slow to give many."""
    try:
        places = {}
        for f in json.loads(_read(STATIONS))["features"]:
            lon, lat = f["geometry"]["coordinates"][:2]
            if f["properties"].get("country") == "US" and 24.5 < lat < 49.5 and -125 < lon < -66.5:
                places[f["properties"]["sid"]] = lat, lon, float(f["properties"].get("elevation") or 0)
        rows, names, start = [], sorted(places), when - OLDEST
        for k in range(0, len(names), 550):
            query = [("station", s) for s in names[k : k + 550]] + [("data", "tmpf"), ("data", "dwpf")]
            for n, t in ((1, start), (2, when + timedelta(minutes=1))):
                query += [(f"{a}{n}", getattr(t, a)) for a in ("year", "month", "day", "hour", "minute")]
            query += [("tz", "Etc/UTC"), ("format", "onlycomma"), ("missing", "M"), ("direct", "no"), ("report_type", 3), ("report_type", 4)]
            for row in csv.DictReader(line for line in io.StringIO(_read(f"{PAST}?{urlencode(query)}", 120).decode("utf-8")) if not line.startswith("#")):
                try:
                    rows.append((*places[row["station"]], datetime.strptime(row["valid"], "%Y-%m-%d %H:%M"),
                                 (float(row["tmpf"]) - 32) / 1.8, (float(row["dwpf"]) - 32) / 1.8))
                except (KeyError, TypeError, ValueError):
                    continue
            time.sleep(3)
        return make_readings(rows, when)
    except (OSError, ValueError) as error:
        raise DataFetchError(f"Past airport readings could not be read: {error}") from None


def _on_sphere(lat, lon) -> np.ndarray:
    lat, lon = np.radians(lat), np.radians(lon)
    return 6371.0 * np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def spread(lat, lon, values: np.ndarray, to_lat, to_lon, but_itself: bool = False) -> np.ndarray:
    """Weighted mean of values (point, ...) around other points.

    Args:
        but_itself: Leave out values given at the very same point, to see what its neighbors alone say.
    """
    far, which = cKDTree(_on_sphere(lat, lon)).query(_on_sphere(to_lat, to_lon), k=NEIGHBORS, distance_upper_bound=6 * REACH_KM)
    weight = np.where(np.isfinite(far) & ~(but_itself & (far < 0.5)), np.exp(-np.where(np.isfinite(far), far, 0) / REACH_KM), 0)
    padded = np.concatenate([values, np.zeros((1, *values.shape[1:]))])
    return np.einsum("...k,...kv->...v", weight, padded[np.minimum(which, len(values))]) / (weight.sum(axis=-1) + NONE)[..., None]


def sensible(lat, lon, off: np.ndarray) -> np.ndarray:
    """Which of the model's errors (point, 2) are known, and near what the neighbors have."""
    good = np.isfinite(off).all(axis=1)
    good[good] = (np.abs(off[good]) < 12).all(axis=1)
    if good.sum() > 1:
        around = spread(lat[good], lon[good], off[good], lat[good], lon[good], but_itself=True)
        good[good] = (np.abs(off[good] - around) <= ODD).all(axis=1)
    return good


def errors(readings: Readings, celsius, wet) -> Tuple[np.ndarray, np.ndarray]:
    """Airport less model, C, (airport, 2) for temperature and wet bulb, and which of them to use."""
    off = np.stack([readings.celsius - celsius, readings.wet - wet], axis=-1)
    return off, sensible(readings.lat, readings.lon, off)
