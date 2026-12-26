"""Cyclones everywhere in the world, and what each center and model expects of them.

Forecasts are read from the files of the Automated Tropical Cyclone Forecasting system: one file for each
storm, with a line for each forecast, hour and wind radius. NCAR's Tropical Cyclone Guidance Project publishes
them for all basins; the National Hurricane Center's own files, for the Atlantic and the eastern and central
Pacific, stand in when it cannot be reached.
"""

import gzip
import logging
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..exceptions import DataFetchError, InvalidParameterError
from ..mixing import KNOTS

logger = logging.getLogger("synoptic_charts.tropics.storms")

EVERYWHERE = "https://hurricanes.ral.ucar.edu/repository/data/adecks_open/"
AMERICAN = "https://ftp.nhc.noaa.gov/atcf/aid_public/"
MILE = 1.852  # km in a nautical mile
RECENT = timedelta(hours=30)  # a storm without a newer position is over
BASINS = {"AL": "North Atlantic", "EP": "Eastern Pacific", "CP": "Central Pacific", "WP": "Western Pacific",
          "IO": "North Indian Ocean", "SH": "Southern Hemisphere", "SL": "South Atlantic"}
# The official forecast first, then what the page can name. The other lines are not used. The Joint Typhoon Warning
# Center's forecasts are not in the public files, so outside American waters there is usually no official one.
OFFICIAL = {"OFCL": "National Hurricane Center", "JTWC": "Joint Typhoon Warning Center"}
MODELS = {
    "CHIPS": ("CHIP",), "GFS": ("AVNO", "AVNX", "GFSO", "AVNI"), "ECMWF": ("ECMO", "ECMF", "EMX", "EMXI"), "HAFS-A": ("HFSA", "HFAI"), "HAFS-B": ("HFSB", "HFBI"),
    "COAMPS-TC": ("CTCX", "COTC", "CTCI"), "SHIPS with land": ("DSHP",), "LGEM": ("LGEM",), "UK Met Office": ("EGRR", "UKX", "UKM"),
    "Canadian": ("CMC",),
}
TRACKLESS = ("CHIPS", "SHIPS with land", "LGEM")  # these forecast strength along a track that they are given
MEMBERS = ["AC00"] + [f"AP{n:02d}" for n in range(1, 31)]
OLD = timedelta(hours=18)  # forecasts older than this against the newest are left out


@dataclass
class Fix:
    """Where and how strong a storm is, or is expected to be."""

    time: datetime
    lat: float
    lon: float
    wind: Optional[float] = None  # strongest 1-minute wind, m/s
    pressure: Optional[float] = None  # hPa
    radii: Dict[int, Tuple[float, ...]] = field(default_factory=dict)  # {34: (NE, SE, SW, NW) in km}
    radius: Optional[float] = None  # of maximum wind, km
    around: Optional[float] = None  # pressure of the last closed isobar, hPa
    kind: str = ""


@dataclass
class Storm:
    """One cyclone: its past, and the newest forecast by each source, as fixes at the times they are for."""

    code: str  # as WP282026
    name: str
    history: List[Fix]
    official: Tuple[str, List[Fix]]  # who issued it, and the forecast; empty if nobody did
    models: Dict[str, List[Fix]]
    members: Dict[str, List[Fix]]  # tracks of the American ensemble
    issued: Dict[str, datetime] = field(default_factory=dict)

    @property
    def now(self) -> Fix:
        return self.history[-1]

    @property
    def basin(self) -> str:
        return BASINS.get(self.code[:2], "")


def _number(text: str) -> Optional[int]:
    try:
        return int(text)
    except ValueError:
        return None


def _degrees(text: str) -> Optional[float]:
    found = re.fullmatch(r"(\d+)([NSEW])", text)
    return int(found[1]) / 10 * (-1 if found[2] in "SW" else 1) if found else None


def read_lines(text: str) -> Dict[Tuple[datetime, str, int], Fix]:
    """Every forecast in a file, by run, source and hour. Lines for one hour differ only in the wind radius."""
    out: Dict[Tuple[datetime, str, int], Fix] = {}
    for line in text.splitlines():
        part = [p.strip() for p in line.split(",")]
        if len(part) < 9:
            continue
        part += [""] * (28 - len(part))
        lat, lon, tau = _degrees(part[6]), _degrees(part[7]), _number(part[5])
        try:
            run = datetime.strptime(part[2], "%Y%m%d%H")
        except ValueError:
            continue
        if lat is None or lon is None or tau is None or (lat == 0 and lon == 0):
            continue
        key = (run, part[4], tau)
        fix = out.get(key)
        if fix is None:
            wind, pressure, radius, around = (_number(part[k]) or None for k in (8, 9, 19, 17))
            fix = out[key] = Fix(run + timedelta(hours=tau), lat, lon, wind and wind / KNOTS, pressure if pressure and pressure > 800 else None,
                                 {}, radius and radius * MILE, around if around and around > 900 else None, part[10])
        level = _number(part[11])
        if level in (34, 50, 64):
            radii = [(_number(p) or 0) * MILE for p in part[13:17]]
            if part[12] == "AAA":
                radii = [radii[0]] * 4
            if any(radii):
                fix.radii[level] = tuple(radii)
    return out


def read_name(text: str) -> str:
    names = [p[27].strip().upper() for p in (line.split(",") for line in text.splitlines()) if len(p) > 27 and p[27].strip()]
    real = [n for n in names if re.fullmatch(r"[A-Z][A-Z-]+", n) and n not in ("INVEST", "NONAME", "NAMELESS", "UNNAMED")]
    return real[-1].title() if real else ""


def read_storm(code: str, text: str, now: Optional[datetime] = None) -> Storm:
    """Make a storm from its file, using only what was out by ``now``.

    Raises:
        DataFetchError: If the file has no position that can be used.
    """
    return storm_at(code, read_name(text), read_lines(text), now)


def storm_at(code: str, called: str, lines: Dict[Tuple[datetime, str, int], Fix], now: Optional[datetime] = None) -> Storm:
    """The same from lines already read."""
    rows = {k: f for k, f in lines.items() if now is None or k[0] <= now}
    # Positions as analyzed; without them, where the newest forecasts begin.
    known: Dict[datetime, Fix] = {}
    for sources in (("CARQ", "BEST"), (*OFFICIAL, *MODELS["GFS"])):
        for (run, source, tau), fix in sorted(rows.items(), key=lambda r: r[0][0]):
            # The analysis of a time beats what later runs repeat about it.
            if source in sources and tau <= 0 and fix.wind and (tau == 0 or fix.time not in known):
                known[fix.time] = fix
        if known:
            break
    if not known:
        raise DataFetchError(f"The file of {code} holds no position")
    history = [known[t] for t in sorted(known)]
    newest = max(run for run, _, _ in rows)

    def latest(names, least: int = 2) -> Tuple[Optional[datetime], str, List[Fix]]:
        for run in sorted({r for r, s, _ in rows if s in names and newest - r <= OLD}, reverse=True):
            for name in names:
                found = [f for (r, s, tau), f in sorted(rows.items(), key=lambda q: q[0][2]) if r == run and s == name and tau >= 0]
                if len(found) >= least and found[-1].time > history[-1].time:
                    return run, name, found
        return None, "", []

    issued: Dict[str, datetime] = {}
    models, members = {}, {}
    run, name, official = latest(tuple(OFFICIAL))
    if run:
        issued["official"] = run
    for label, names in MODELS.items():
        when, _, found = latest(names)
        if when:
            models[label], issued[label] = found, when
    for n in MEMBERS:
        when, _, found = latest((n,), 3)
        if when:
            members[n], issued["members"] = found, when
    return Storm(code.upper(), called, history, (OFFICIAL.get(name, ""), official), models, members, issued)


def _listed(page: str) -> List[Tuple[str, datetime]]:
    """Storm files in a folder's web page, with when each last changed."""
    rows = re.findall(r'href="a((?:al|ep|cp|wp|io|sh|sl)\d{6})\.dat(?:\.gz)?"[^\n]*?(\d{4}-\d\d-\d\d \d\d:\d\d)', page)
    return [(code.upper(), datetime.strptime(when, "%Y-%m-%d %H:%M")) for code, when in rows]


def _read(address: str) -> str:
    from ..data.fields import _get

    data = _get(address, tries=2, patience=30, limit=120)
    return (gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data).decode("latin-1")


_over: set = set()  # storms that will not come back, so that they are asked about once


def newest_run(address: str) -> Optional[datetime]:
    """The last run in a file, from its last lines only: the files are long, and in order of time.

    None if those lines tell nothing.
    """
    from ..data.fields import _get

    data = _get(address, {"Range": "bytes=-2000"}, tries=2, patience=20, limit=60)
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    runs = re.findall(r"^\w\w, *\d+, *(\d{10}),", data.decode("latin-1"), re.M)
    return datetime.strptime(max(runs), "%Y%m%d%H") if runs else None


def _still_going(address: str, code: str, now: datetime) -> bool:
    """Whether a file has forecasts from the last day or so. In doubt it is read in full."""
    if code in _over:
        return False
    if address.endswith(".gz"):
        return True
    last = newest_run(address)
    # Numbers from 90 are used again and again; a numbered storm that has been over for 10 days is done.
    if last and now - last > timedelta(days=10) and int(code[2:4]) < 50:
        _over.add(code)
    return last is None or now - last <= RECENT


def fetch_file(code: str, now: datetime) -> str:
    """The forecasts of one storm, from wherever they are to be had.

    Raises:
        InvalidParameterError: If the code is not like AL142024.
        DataFetchError: If no server has it.
    """
    code = code.lower()
    if not re.fullmatch(r"(al|ep|cp|wp|io|sh|sl)\d{6}", code):
        raise InvalidParameterError("A storm is given by basin, number and year, such as AL142024")
    places = [f"{EVERYWHERE}a{code}.dat", f"{EVERYWHERE}{code[4:]}/a{code}.dat", f"{AMERICAN}a{code}.dat.gz", f"{AMERICAN}a{code}.dat"]
    if int(code[4:]) < now.year:
        places = [places[1], places[0]]
    problem: Optional[Exception] = None
    for address in places:
        try:
            return _read(address)
        except DataFetchError as error:
            problem = error
    raise DataFetchError(f"No forecasts could be fetched for {code.upper()}: {problem}")


def find_active(now: datetime) -> Tuple[List[Storm], str]:
    """Every storm there is now, strongest first, and what to say if some oceans could not be checked.

    Raises:
        DataFetchError: If no server can be reached.
    """
    from concurrent.futures import ThreadPoolExecutor

    note, folder, ending = "", EVERYWHERE, ".dat"
    try:
        listed = _listed(_read(EVERYWHERE))
    except DataFetchError as error:
        logger.warning(f"Only American waters can be checked: {error}")
        listed, folder, ending = _listed(_read(AMERICAN)), AMERICAN, ".dat.gz"
        note = "Only the Atlantic and the eastern and central Pacific could be checked."
    # 50 to 89 are for exercises. The server's clock may not be in UTC, and some files are stamped anew every day,
    # so a recent change does not mean that there is anything new in them.
    changed = sorted({code for code, when in listed if not 50 <= int(code[2:4]) < 90 and now - when <= RECENT + timedelta(hours=12)})

    def look(code):
        try:
            if _still_going(f"{folder}a{code.lower()}{ending}", code, now):
                return fetch_file(code, now)
        except DataFetchError as error:
            return error

    with ThreadPoolExecutor(4) as pool:
        files = dict(zip(changed, pool.map(look, changed)))
    storms, unread = [], [code for code, found in files.items() if isinstance(found, DataFetchError)]
    for code, text in files.items():
        if not isinstance(text, str):
            continue
        try:
            storm = read_storm(code, text, now)
        except DataFetchError as error:
            logger.warning(f"{code}: {error}")
            continue
        if now - storm.now.time <= RECENT:
            storms.append(storm)
    if unread:
        note = f"{note} The files of {', '.join(unread)} could not be read, so a storm may be missing.".strip()
    # A disturbance that has been given a number is listed under both for a while.
    named = [s for s in storms if int(s.code[2:4]) < 50]
    storms = named + [s for s in storms if s not in named and not any(_near(s.now, o.now) for o in named)]
    return sorted(storms, key=lambda s: (int(s.code[2:4]) >= 90, -(s.now.wind or 0))), note


def _near(a: Fix, b: Fix) -> bool:
    return bool(np.hypot(a.lat - b.lat, ((a.lon - b.lon + 180) % 360 - 180) * np.cos(np.radians(a.lat))) < 2.5)


# ---- Along a track

@dataclass
class Track:
    """Positions by hour from a base time. Longitudes run on past the date line rather than jump."""

    hours: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    wind: np.ndarray  # m/s, NaN where not known

    def at(self, hour) -> Tuple[np.ndarray, np.ndarray]:
        return np.interp(hour, self.hours, self.lat), np.interp(hour, self.hours, self.lon)

    def motion(self, hour: float) -> Tuple[float, float]:
        """East and north, m/s, over 6 hours around a time."""
        a, b = max(hour - 3, self.hours[0]), min(hour + 3, self.hours[-1])
        if b - a < 0.5:
            return 0.0, 0.0
        (y0, x0), (y1, x1) = self.at(a), self.at(b)
        scale = 111195.0 / ((b - a) * 3600)
        return float((x1 - x0) * scale * np.cos(np.radians((y0 + y1) / 2))), float((y1 - y0) * scale)


def make_track(fixes: List[Fix], base: datetime, near: Optional[float] = None) -> Track:
    fixes = sorted({f.time: f for f in fixes}.values(), key=lambda f: f.time)
    lon = np.degrees(np.unwrap(np.radians([f.lon for f in fixes])))
    if near is not None:
        lon = lon + 360 * np.round((near - lon[0]) / 360)
    return Track(np.array([(f.time - base).total_seconds() / 3600 for f in fixes]), np.array([f.lat for f in fixes]), lon,
                 np.array([f.wind or np.nan for f in fixes], dtype=float))


def join(now: Fix, ahead: List[Fix]) -> List[Fix]:
    """A forecast from where the storm is now on, moved to start there if its run is older."""
    later = [f for f in ahead if f.time > now.time]
    if not later:
        return [now]
    track = make_track(ahead, now.time, now.lon)
    if track.hours[0] > 0:
        return [now, *later]
    lat, lon = track.at(0.0)
    # The offset at the start fades over two days.
    fade = lambda f: max(0.0, 1 - (f.time - now.time).total_seconds() / 172800)  # noqa: E731
    wrap = lambda x: (x + 180) % 360 - 180  # noqa: E731
    return [now, *(replace(f, lat=f.lat + (now.lat - float(lat)) * fade(f), lon=wrap(f.lon + (now.lon - float(lon)) * fade(f))) for f in later)]
