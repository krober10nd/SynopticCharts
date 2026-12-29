"""Fetch everything one forecast time needs, together.

A map set needs about 65 GFS records or 39 ECMWF ones. Asking for them one at a
time took most of the wait, so they are fetched together:

- GFS from NOAA's grib filter, which cuts the area out before sending: one
  request, about 8 MB, where the same global records are 60 MB. Its limit is 120
  requests a minute, so requests are spaced (``PAUSE_S``).
- ECMWF, and GFS when the filter cannot serve a run, as byte ranges of the global
  file, several at once.

Records are decoded in memory with ecCodes and cut to ``DOMAIN``.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ..config import Config
from ..constants import MODELS
from ..exceptions import DataFetchError
from ..mixing import LEVELS, saturation_vapor_pressure
from ..severe import UPPER

logger = logging.getLogger("synoptic_charts.data.fields")

DOMAIN = (-137.0, -56.0, 14.0, 60.0)  # west, east, south, north
PAUSE_S = 2.5  # between requests to the grib filter, in each of up to four processes
# The grib filter usually takes 2 to 3 s, but sometimes hangs, or trickles, for minutes.
PATIENCE_S = 15  # without a word
FILTER_LIMIT_S = 45  # in all
REST_S = 300  # then the global file is used for this long
MISSING = 9.999e20
Key = Tuple[str, Optional[int]]

_FILTER = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
_INSTANT = r"(?:anl|\d+ (?:hour|day) fcst)"
# ecCodes short names for each field near the ground, either model.
_NEAR = {
    "temperature": ("2t",), "q": ("2sh", "2d"), "u": ("10u",), "v": ("10v",),
    "gust": ("gust", "10fg"), "cape": ("cape", "mucape"),
    "cloud": ("tcc",), "low cloud": ("lcc",), "middle cloud": ("mcc",), "high cloud": ("hcc",),
}
_ALOFT = {"height": "gh", "temperature": "t", "q": "q", "u": "u", "v": "v"}
_last_request = 0.0
_filter_rests_until = 0.0


class ServerSlow(DataFetchError):
    """The server failed or hung, which says nothing about whether the data exist."""


@dataclass
class TimeFields:
    """Fields for one time on one grid, latitude and longitude increasing.

    ``aloft`` is keyed by (name, level in hPa), in m, K, kg/kg and m/s. ``near``
    holds 2 m temperature and humidity, 10 m wind, gust, CAPE of surface air, "unstable cape"
    and "inhibition" (J/kg) of the most unstable air below 180 mb above ground, cloud
    (percent) and surface "pressure" (Pa); "mslp" is in hPa.
    """

    lat: np.ndarray
    lon: np.ndarray
    aloft: Dict[Key, np.ndarray] = field(default_factory=dict)
    near: Dict[str, np.ndarray] = field(default_factory=dict)
    precipitation: Optional[np.ndarray] = None  # mm, over the last `hours`
    hours: int = 0


@dataclass
class Record:
    name: str
    level: int
    steps: Tuple[int, int]
    values: np.ndarray
    lat: np.ndarray
    lon: np.ndarray


def levels_needed(model: str) -> List[int]:
    return sorted(set(LEVELS[model]) | {1000, 850, 700, 500} | set(UPPER[model]))


def only_wind(model: str) -> List[int]:
    """Levels needed for height and wind alone."""
    return [500] + UPPER[model]


def split_messages(data: bytes) -> Iterator[bytes]:
    """The GRIB2 messages in a block of bytes."""
    at = data.find(b"GRIB")
    while at >= 0:
        size = int.from_bytes(data[at + 8 : at + 16], "big")
        message = data[at : at + size]
        if size < 16 or not message.endswith(b"7777"):
            raise DataFetchError("A download was cut short")
        yield message
        at = data.find(b"GRIB", at + size)


def cut_axes(first_lat, lat_step, rows, first_lon, lon_step, columns, domain=DOMAIN):
    """Rows and columns of a grid inside the domain, in increasing order; all of them if it is None."""
    west, east, south, north = domain or (-180, 180, -90, 90)
    lat = first_lat + lat_step * np.arange(rows)
    lon = (first_lon + lon_step * np.arange(columns) + 180) % 360 - 180
    i = np.flatnonzero((lat >= south - 1e-6) & (lat <= north + 1e-6))
    j = np.flatnonzero((lon >= west - 1e-6) & (lon <= east + 1e-6))
    i, j = i[np.argsort(lat[i])], j[np.argsort(lon[j])]
    return i, j, lat[i], lon[j]


def decode(data: bytes, domain=DOMAIN) -> Iterator[Record]:
    import eccodes as ec

    for message in split_messages(data):
        handle = ec.codes_new_from_message(message)
        try:
            get = lambda key, kind=None: ec.codes_get(handle, key, kind)  # noqa: E731
            rows, columns = get("Nj"), get("Ni")
            lat_step = get("jDirectionIncrementInDegrees", float) * (1 if get("jScansPositively") else -1)
            i, j, lat, lon = cut_axes(get("latitudeOfFirstGridPointInDegrees", float), lat_step, rows,
                                      get("longitudeOfFirstGridPointInDegrees", float),
                                      get("iDirectionIncrementInDegrees", float), columns, domain)
            ec.codes_set(handle, "missingValue", MISSING)
            values = ec.codes_get_values(handle).reshape(rows, columns)[np.ix_(i, j)]
            values = np.where(values == MISSING, np.nan, values)
            start, _, end = str(get("stepRange", str)).partition("-")
            yield Record(get("shortName", str), get("level"), (int(start), int(end or start)), values, lat, lon)
        finally:
            ec.codes_release(handle)


def _get(url: str, headers: Optional[dict] = None, tries: int = 3, patience: float = 60, limit: float = 240) -> bytes:
    import requests

    for attempt in range(tries):
        try:
            begun = time.monotonic()
            with requests.get(url, headers=headers, timeout=patience, stream=True) as reply:
                if reply.status_code in (403, 404):
                    raise DataFetchError(f"Not available ({reply.status_code})")
                if reply.status_code in (200, 206):
                    parts = []
                    for part in reply.iter_content(1 << 16):
                        parts.append(part)
                        if time.monotonic() - begun > limit:
                            raise requests.Timeout("The server is too slow")
                    return b"".join(parts)
                problem = f"the server answered {reply.status_code}"
        except requests.RequestException as error:
            problem = type(error).__name__
        if attempt + 1 < tries:
            time.sleep(2 * 2**attempt)
    raise ServerSlow(f"Download failed: {problem}")


def _filtered(cycle: datetime, lead: int, names: Optional[List[str]] = None, places: Optional[List[str]] = None) -> bytes:
    """GFS records for the domain, cut out by NOAA's server: those the maps need, unless named."""
    global _last_request
    west, east, south, north = DOMAIN
    if names is None or places is None:
        names = ["HGT", "TMP", "SPFH", "UGRD", "VGRD", "PRMSL", "PRES", "GUST", "CAPE", "CIN", "APCP", "LCDC", "MCDC", "HCDC"]
        places = [f"{p}_mb" for p in levels_needed("GFS")]
        places += ["mean_sea_level", "surface", "180-0_mb_above_ground", "2_m_above_ground", "10_m_above_ground",
                   "low_cloud_layer", "middle_cloud_layer", "high_cloud_layer"]
    url = (
        f"{_FILTER}?dir=%2Fgfs.{cycle:%Y%m%d}%2F{cycle:%H}%2Fatmos&file=gfs.t{cycle:%H}z.pgrb2.0p25.f{lead:03d}"
        + "".join(f"&var_{n}=on" for n in names) + "".join(f"&lev_{p}=on" for p in places)
        + f"&subregion=&toplat={north:g}&leftlon={west % 360:g}&rightlon={east % 360:g}&bottomlat={south:g}"
    )
    time.sleep(max(0.0, _last_request + PAUSE_S - time.monotonic()))
    _last_request = time.monotonic()
    data = _get(url, tries=1, patience=PATIENCE_S, limit=FILTER_LIMIT_S)
    if not data.startswith(b"GRIB"):
        raise DataFetchError("The grib filter sent no data")
    return data


def _ranges(source, search: str) -> bytes:
    """Matching records of a Herbie file, as parallel byte ranges."""
    if source.grib is None:
        raise DataFetchError("The file is not published")
    found = source.inventory(search)
    spans: List[list] = []
    for start, end in sorted(zip(found["start_byte"], found["end_byte"])):
        end = None if end is None or end != end else int(end)  # the last record has no end
        if spans and spans[-1][1] is not None and start - spans[-1][1] < 100_000:
            spans[-1][1] = end
        else:
            spans.append([int(start), end])
    if not spans:
        return b""
    url = str(source.grib)
    if not url.startswith("http"):
        with open(url, "rb") as file:
            parts = []
            for start, end in spans:
                file.seek(start)
                parts.append(file.read() if end is None else file.read(end - start + 1))
        return b"".join(parts)
    with ThreadPoolExecutor(1 if "nomads" in url else 8) as pool:
        return b"".join(pool.map(
            lambda s: _get(url, {"Range": f"bytes={s[0]}-{'' if s[1] is None else s[1]}"}), spans))


def _search(model: str) -> str:
    levels = "|".join(str(p) for p in levels_needed(model) if p not in only_wind(model))
    high = "|".join(map(str, only_wind(model)))
    if model == "GFS":
        return (rf":(?:(?:HGT|TMP|SPFH|UGRD|VGRD):(?:{levels}) mb|(?:HGT|UGRD|VGRD):(?:{high}) mb|PRMSL:mean sea level|(?:PRES|GUST|CAPE):surface"
                rf"|(?:CAPE|CIN):180-0 mb above ground"
                rf"|(?:TMP|SPFH):2 m above ground|(?:UGRD|VGRD):10 m above ground"
                rf"|LCDC:low cloud layer|MCDC:middle cloud layer|HCDC:high cloud layer):{_INSTANT}|:APCP:surface:")
    return rf":(?:gh|t|q|u|v):(?:{levels}):pl:|:(?:gh|u|v):(?:{high}):pl:|:(?:msl|sp|2t|2d|10u|10v|10fg|mucape|tcc|tp):sfc:"


def _source(model: str, cycle: datetime, lead: int, config: Config):
    from .downloader import ModelDownloader

    return ModelDownloader(model, cycle, config, lead)._herbie


def fetch_records(cycle: datetime, lead: int, wanted: Dict[str, Sequence[int]], config: Config) -> List[Record]:
    """A few GFS records, given as the levels in mb of each GRIB name: {"UGRD": [850, 700]}."""
    global _filter_rests_until
    data = None
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if now - cycle < timedelta(days=9) and time.monotonic() >= _filter_rests_until:
        try:
            data = _filtered(cycle, lead, list(wanted), [f"{p}_mb" for p in sorted({p for levels in wanted.values() for p in levels})])
        except DataFetchError as error:
            logger.info(f"Using the global file for {lead} h: {error}")
            if isinstance(error, ServerSlow):
                _filter_rests_until = time.monotonic() + REST_S
    if data is None:
        each = "|".join(f"{name}:(?:{'|'.join(map(str, levels))}) mb" for name, levels in wanted.items())
        data = _ranges(_source("GFS", cycle, lead, config), f":(?:{each}):{_INSTANT}")
    records = list(decode(data))
    if not records:
        raise DataFetchError(f"GFS {cycle:%d %b %H} UTC has no data at {lead} hours yet")
    return records


def _run_total(records: List[Record], model: str, lead: int) -> Optional[np.ndarray]:
    """Precipitation since the start of the run, mm."""
    for r in records:
        if r.name == "tp" and r.steps == (0, lead):
            return r.values * (1000 if model == "ECMWF" else 1)
    return None


def fetch_time(model: str, cycle: datetime, lead: int, config: Config) -> TimeFields:
    """Download and decode one forecast time.

    Raises:
        DataFetchError: If a required field is missing.
    """
    global _filter_rests_until
    data = None
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if model == "GFS" and now - cycle < timedelta(days=9) and time.monotonic() >= _filter_rests_until:
        try:
            data = _filtered(cycle, lead)
        except DataFetchError as error:
            logger.info(f"Using the global file for {lead} h: {error}")
            if isinstance(error, ServerSlow):
                _filter_rests_until = time.monotonic() + REST_S
    if data is None:
        data = _ranges(_source(model, cycle, lead, config), _search(model))
    records = list(decode(data))
    if not records:
        raise DataFetchError(f"{model} {cycle:%d %b %H} UTC has no data at {lead} hours yet")
    out = collect(records, model, cycle, lead)

    earlier = [t for t in MODELS[model]["forecast_hours"] if t < lead]
    total = _run_total(records, model, lead)
    if earlier and total is not None:
        before = 0.0
        if earlier[-1] > 0:
            try:
                search = ":APCP:surface:" if model == "GFS" else ":tp:sfc:"
                data = _ranges(_source(model, cycle, earlier[-1], config), search)
                before = _run_total(list(decode(data)), model, earlier[-1])
            except DataFetchError as error:
                logger.warning(f"No precipitation at {lead} h: {error}")
                before = None
        if before is not None:
            # Packing can leave tiny negative differences.
            out.precipitation, out.hours = np.maximum(total - before, 0), lead - earlier[-1]
    return out


def collect(records: List[Record], model: str, cycle: datetime, lead: int) -> TimeFields:
    """Sort decoded records into fields, checking that the required ones are there."""
    first = records[0]
    found = {}
    # GFS gives cloud both at this time and averaged over hours; this time comes first.
    for r in sorted(records, key=lambda r: r.steps[0] != r.steps[1]):
        if r.values.shape != first.values.shape:
            raise DataFetchError(f"{model} {r.name} at {r.level} is on a different grid")
        found.setdefault((r.name, r.level), r.values)
    # Instability comes for surface air and for the most unstable air of a layer; the lower "level" is the surface.
    by_name = {name: found[name, level] for name, level in sorted(found, key=lambda k: -k[1])}

    def need(value, what):
        if value is None:
            raise DataFetchError(f"{model} {cycle:%d %b %H} UTC has no {what} for {lead} hours. "
                                 "The run may not be published yet.")
        return value

    out = TimeFields(first.lat, first.lon)
    for name, short in _ALOFT.items():
        for level in levels_needed(model):
            values = found.get((short, level))
            if values is not None:
                out.aloft[(name, level)] = values
    out.near["pressure"] = need(by_name.get("sp"), "surface pressure")
    out.near["mslp"] = need(by_name.get("prmsl", by_name.get("msl")), "sea-level pressure") / 100
    for name, shorts in _NEAR.items():
        for short in shorts:
            if short in by_name:
                out.near[name] = by_name[short]
    layer = {name: values for (name, level), values in found.items() if name in ("cape", "cin") and level >= 1000}
    for name, values in (("unstable cape", layer.get("cape", by_name.get("mucape"))), ("inhibition", layer.get("cin"))):
        if values is not None:
            out.near[name] = values
    if "low cloud" in out.near:
        # Layers overlap at random. High cloud counts half: much of it is thin enough to see through.
        low, middle, high = (out.near.pop(f"{k} cloud", np.zeros(first.values.shape)) / 100 for k in ("low", "middle", "high"))
        out.near["cloud"] = 100 * (1 - (1 - low) * (1 - middle) * (1 - 0.5 * high))
    if "cloud" in out.near and np.nanmax(out.near["cloud"]) <= 1:  # a fraction, not percent
        out.near["cloud"] = out.near["cloud"] * 100
    if "2d" in by_name:  # ECMWF gives the dew point rather than the humidity
        vapor = saturation_vapor_pressure(by_name["2d"])
        out.near["q"] = 0.622 * vapor / (out.near["pressure"] / 100 - 0.378 * vapor)
    for name, level in [("height", 500), ("u", 500), ("v", 500), ("height", 700), ("temperature", 700),
                        ("height", 850), ("temperature", 850), ("u", 850), ("v", 850), ("height", 1000)]:
        need(out.aloft.get((name, level)), f"{name} at {level} mb")
    return out
