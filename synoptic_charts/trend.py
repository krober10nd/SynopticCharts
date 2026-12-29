"""Compare successive runs valid at the same time: d(prog)/dt.

Three systems are followed: the American and European global models, and the
mean of the American ensemble, whose spread says how large a change should
surprise. The page does the map arithmetic itself (``trend.js``). This module
downloads the runs, puts them on one grid, follows lows and troughs from run to
run, and prepares the differences between the two newest runs at earlier times,
so that a change can be followed back to where it began.
"""

import base64
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from string import Template
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calculations.features import find_closed_minima
from .dynamics import SphereGrid
from .dynamics.sphere import EARTH_RADIUS_M
from .uncertainty import DOMAIN, KNOTS, QUANTITIES, SMOOTHING_KM, STATES

logger = logging.getLogger("synoptic_charts.trend")

STEP_HOURS = 6  # between runs
SPACING = 0.5  # degrees, common grid
SYSTEMS = {
    "GFS": "Global Forecast System",
    "ECMWF": "European Centre",
    "GEFS": "Global Ensemble mean",
}
LINK_KM = 350.0  # farthest a center may move between runs and still be the same one
TRAVEL_KM = 600.0  # farthest it may travel in 6 hours of one run
WEAKEST_TROUGH = 3.0  # vorticity, 1e-5 per second; below this it is hard to follow
MIN_SPEED = 4.0  # m/s; slower systems have no useful direction of travel

# What people feel comes first, then the pattern behind it. Same layout as ``uncertainty.QUANTITIES``.
GROUND = {
    "wind10": ("10 m wind", "kt", 0, 10, None),
    "t2m": ("2 m temperature", "°C", 1, 5, None),
    "precip": ("precipitation", "mm", 1, 10, None),
}
SHOWN = {**GROUND, **{k: v for k, v in QUANTITIES.items() if k in (*STATES, "wind925") and k not in GROUND}}

# Names in the files, by the name used here.
_NAMES = {"gh": "z", "prmsl": "mslp", "msl": "mslp", "t": "t", "pwat": "pwat", "tcwv": "pwat",
          "u": "u", "v": "v", "t2m": "t2m", "u10": "u10", "v10": "v10", "sp": "surface", "tp": "precip"}
_INSTANT = r"(?:anl|\d+ (?:hour|day) fcst)"
_STATE = {
    "NCEP": rf":(?:HGT:500 mb|PRMSL:mean sea level|TMP:850 mb|PWAT:entire atmosphere[^:]*|UGRD:925 mb|VGRD:925 mb|PRES:surface"
            rf"|TMP:2 m above ground|UGRD:10 m above ground|VGRD:10 m above ground):{_INSTANT}",
    "ECMWF": r":(?:gh:500|t:850|u:925|v:925):pl:|:(?:msl|tcwv|sp|2t|10u|10v):sfc:",
}
_PATTERN = {
    "NCEP": rf":(?:HGT:500 mb|PRMSL:mean sea level):{_INSTANT}",
    "ECMWF": r":gh:500:pl:|:msl:sfc:",
}


@dataclass
class Feature:
    """A surface low or a 500 mb trough. Strength in hPa or 1e-5 per second."""

    kind: str
    lat: float
    lon: float
    strength: float


@dataclass
class Origin:
    """Newest run minus the one before, at every time up to the valid time."""

    times: List[datetime]
    height: np.ndarray  # newest run, dam, (time, lat, lon)
    change: np.ndarray  # dam


@dataclass
class Runs:
    """One system's forecasts for the valid time, oldest run first."""

    system: str
    runs: List[datetime]
    fields: Dict[str, np.ndarray]  # (run, lat, lon)
    spread: Dict[str, np.ndarray] = field(default_factory=dict)
    around: Dict[int, Dict[str, np.ndarray]] = field(default_factory=dict)  # newest run, 6 h either side
    origin: Optional[Origin] = None


@dataclass
class Chain:
    """One low or trough followed through the runs, oldest first."""

    kind: str
    places: List[Optional[Feature]]
    motion: Optional[Tuple[float, float]] = None  # east and north, m/s, in the newest run


def precipitation_window(lead: int) -> int:
    """Hours of precipitation every run can supply: a day, or less if the newest is shorter."""
    return min(24, lead)


# ---------------------------------------------------------------- features


def _refine(values: np.ndarray, i: int, j: int) -> Tuple[float, float, float]:
    """Position between grid points, and value, from a parabola in each direction.

    Without this, a shift from run to run would come in whole grid steps.
    """
    def offset(a, b, c):
        bend = a - 2 * b + c
        return 0.0 if abs(bend) < 1e-12 else float(np.clip(0.5 * (a - c) / bend, -0.5, 0.5))

    n, m = values.shape
    if not (0 < i < n - 1 and 0 < j < m - 1):
        return float(i), float(j), float(values[i, j])
    a, b = values[i - 1:i + 2, j], values[i, j - 1:j + 2]
    di, dj = offset(*a), offset(*b)
    best = values[i, j] - 0.25 * (a[0] - a[2]) * di - 0.25 * (b[0] - b[2]) * dj
    return i + di, j + dj, float(best)


def find_systems(grid: SphereGrid, z500: np.ndarray, mslp: np.ndarray) -> List[Feature]:
    """Surface lows and 500 mb troughs in one forecast."""
    found = []

    def add(kind, values, depth, sign, scale):
        for i, j in find_closed_minima(sign * values, grid.lat, grid.lon, depth):
            y, x, best = _refine(sign * values, i, j)
            found.append(Feature(kind, float(np.interp(y, np.arange(grid.lat.size), grid.lat)),
                                 float(np.interp(x, np.arange(grid.lon.size), grid.lon)), sign * best * scale))

    add("low", mslp, 2.0, 1, 1.0)
    # An open trough has no closed contour in height, but does in vorticity.
    u, v = grid.geostrophic_wind(grid.smooth(z500, 250) * 10)
    add("trough", grid.smooth(grid.vorticity(u, v), 100), 1.0e-5, -1, 1e5)
    return [f for f in found if f.kind == "low" or f.strength >= WEAKEST_TROUGH]


def distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.subtract(lon2, lon1)) / 2) ** 2
    return 2 * EARTH_RADIUS_M / 1e3 * np.arcsin(np.sqrt(h))


def displacement_km(a: Feature, b: Feature) -> Tuple[float, float]:
    """East and north components from a to b."""
    km = np.pi / 180 * EARTH_RADIUS_M / 1e3
    return (b.lon - a.lon) * km * np.cos(np.radians((a.lat + b.lat) / 2)), (b.lat - a.lat) * km


def _pair(old: Sequence[Feature], new: Sequence[Feature], limit: float) -> Dict[int, int]:
    """Match closest pairs first, each feature used once. Maps new to old."""
    pairs = sorted((distance_km(a.lat, a.lon, b.lat, b.lon), i, j)
                   for i, a in enumerate(old) for j, b in enumerate(new) if a.kind == b.kind)
    used, out = set(), {}
    for km, i, j in pairs:
        if km <= limit and i not in used and j not in out:
            used.add(i)
            out[j] = i
    return out


def follow(by_run: Sequence[Sequence[Feature]]) -> List[Chain]:
    """Link the newest run's features back through the older runs.

    A feature may be absent from one run in between. Only those found in at
    least three runs are returned (or in both, when there are just two).
    """
    count = len(by_run)
    chains = [Chain(f.kind, [None] * (count - 1) + [f]) for f in by_run[-1]]
    for run in range(count - 2, -1, -1):
        # Where each was last seen, unless that was more than two runs ago.
        last = [(c, next((p for p in c.places[run + 1:run + 3] if p is not None), None)) for c in chains]
        live = [(c, p) for c, p in last if p is not None]
        for n, o in _pair(by_run[run], [p for _, p in live], LINK_KM).items():
            live[n][0].places[run] = by_run[run][o]
    kept = [c for c in chains if sum(p is not None for p in c.places) >= min(3, count)]
    return sorted(kept, key=lambda c: (c.kind, c.places[-1].strength * (1 if c.kind == "low" else -1)))


def add_motion(chains: Sequence[Chain], before: Sequence[Feature], after: Sequence[Feature]) -> None:
    """Direction and speed of travel in the newest run, from 6 h either side."""
    now = [c.places[-1] for c in chains]
    links = {-1: _pair(before, now, TRAVEL_KM), 1: _pair(after, now, TRAVEL_KM)}
    for k, chain in enumerate(chains):
        a = before[links[-1][k]] if k in links[-1] else now[k]
        b = after[links[1][k]] if k in links[1] else now[k]
        hours = STEP_HOURS * ((k in links[-1]) + (k in links[1]))
        if hours:
            east, north = displacement_km(a, b)
            chain.motion = (east / hours / 3.6, north / hours / 3.6)


def summarize(chain: Chain) -> dict:
    """How the newest run differs from the oldest one that has this feature.

    ``ahead`` and ``left`` split the shift along and across the direction of
    travel, which separates a timing change from a track change.
    """
    first = next(k for k, p in enumerate(chain.places) if p is not None)
    old, new = chain.places[first], chain.places[-1]
    east, north = displacement_km(old, new)
    out = {"first": first, "km": round(float(np.hypot(east, north))), "east": round(float(east)), "north": round(float(north)),
           "strength": round(new.strength - old.strength, 1)}
    if chain.motion is not None and np.hypot(*chain.motion) >= MIN_SPEED:
        speed = float(np.hypot(*chain.motion))
        x, y = chain.motion[0] / speed, chain.motion[1] / speed
        ahead = east * x + north * y
        out.update(ahead=round(float(ahead)), left=round(float(north * x - east * y)),
                   hours=round(float(ahead / (speed * 3.6)), 1), speed=round(speed / 0.514444))
    return out


# ---------------------------------------------------------------- download


def common_grid() -> Tuple[np.ndarray, np.ndarray]:
    west, east, south, north = DOMAIN
    return np.arange(south, north + SPACING / 2, SPACING), np.arange(west, east + SPACING / 2, SPACING)


def _to_common(values: np.ndarray, lat: np.ndarray, lon: np.ndarray, smoothing: float = SMOOTHING_KM) -> np.ndarray:
    """Smooth on the model's own grid, then keep the points shared by all systems."""
    lats, lons = common_grid()
    rows, cols = np.searchsorted(lat, lats - 1e-3), np.searchsorted(lon, lons - 1e-3)
    if rows.max() >= lat.size or cols.max() >= lon.size or not (np.allclose(lat[rows], lats, atol=1e-2) and np.allclose(lon[cols], lons, atol=1e-2)):
        raise ValueError("The file is not on a grid that includes the common one")
    return SphereGrid(lat, lon).smooth(values, smoothing)[np.ix_(rows, cols)]


class Files:
    """Downloads several files at once, and decodes them one at a time."""

    def __init__(self, cache_dir, workers: int = 8):
        self.cache_dir = str(cache_dir)
        self.pool = ThreadPoolExecutor(workers)
        self.jobs: Dict[tuple, object] = {}

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _download(self, system, run, lead, search, member):
        from herbie import Herbie

        options = {"GFS": dict(model="gfs"), "ECMWF": dict(model="ecmwf"),
                   "GEFS": dict(model="gefs", product="atmos.5", member=member)}[system]
        if system == "ECMWF" and run >= datetime(2024, 2, 1):
            options["resolution"] = "0p25"
        source = Herbie(run, fxx=lead, save_dir=self.cache_dir, verbose=False, **options)
        source.download(search, verbose=False)
        return source

    def ask(self, system: str, run: datetime, lead: int, search: str, member: Optional[str] = None) -> None:
        """Start a download, unless it was asked for already."""
        key = (system, run, lead, search, member)
        if key not in self.jobs:
            self.jobs[key] = self.pool.submit(self._download, *key)

    def read(self, system, run, lead, search, member=None, smoothing: float = SMOOTHING_KM) -> Dict[str, np.ndarray]:
        """Fields on the common grid, in the files' units except precipitation (mm)."""
        self.ask(system, run, lead, search, member)
        west, east, south, north = DOMAIN
        out = {}
        opened = self.jobs[(system, run, lead, search, member)].result().xarray(search, remove_grib=False)
        for dataset in opened if isinstance(opened, list) else [opened]:
            for name, data in dataset.data_vars.items():
                if name not in _NAMES:
                    continue
                data = data.assign_coords(longitude=(data.longitude + 180) % 360 - 180).sortby("longitude").sortby(
                    "latitude").sel(latitude=slice(south, north), longitude=slice(west, east))
                values = np.asarray(data.values, dtype=float)
                if name == "tp" and str(data.attrs.get("units", "")).strip().lower() in ("m", "metre", "meter"):
                    values = values * 1000
                out[_NAMES[name]] = _to_common(values, data.latitude.values, data.longitude.values, smoothing)
        return out


def _center(system: str) -> str:
    return "ECMWF" if system == "ECMWF" else "NCEP"


def _precipitation_parts(system: str, lead: int, window: int) -> List[Tuple[int, str, int]]:
    """(lead, search, sign) of the records that add up to the window."""
    from .data.accumulation import window_search_string

    if system == "GEFS":  # only 6-hour amounts
        return [(end, window_search_string((end - 6, end)), 1) for end in range(lead - window + 6, lead + 1, 6)]
    ends = [(lead, 1)] + ([(lead - window, -1)] if lead > window else [])
    return [(end, ":tp:sfc:" if system == "ECMWF" else window_search_string((0, end)), sign) for end, sign in ends]


def _derive(raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {"z500": raw["z"] / 10, "mslp": raw["mslp"] / 100, "t850": raw["t"] - 273.15, "pwat": raw["pwat"],
            "wind925": np.hypot(raw["u"], raw["v"]) * KNOTS, "wind10": np.hypot(raw["u10"], raw["v10"]) * KNOTS,
            "t2m": raw["t2m"] - 273.15, "surface": raw["surface"] / 100}


def _derive_spread(raw: Dict[str, np.ndarray], mean: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    def along(u, v):
        # Spread along the mean wind, taking the two components as independent.
        speed = np.maximum(np.hypot(mean[u], mean[v]), 1.0)
        return np.hypot(mean[u] * raw[u], mean[v] * raw[v]) / speed * KNOTS

    return {"z500": raw["z"] / 10, "mslp": raw["mslp"] / 100, "t850": raw["t"], "t2m": raw["t2m"], "pwat": raw["pwat"],
            "wind925": along("u", "v"), "wind10": along("u10", "v10")}


def fetch_runs(system: str, newest: datetime, valid: datetime, count: int, files: Files) -> Optional[Runs]:
    """Download up to ``count`` runs of one system. Runs that are missing are left out."""
    kind = _center(system)
    window = precipitation_window(hours_between(newest, valid))
    runs = [newest - timedelta(hours=STEP_HOURS * k) for k in range(count)][::-1]
    members = {"GEFS": ["avg", "spr"]}.get(system, [None])
    for run in runs:
        lead = hours_between(run, valid)
        for member in members:
            files.ask(system, run, lead, _STATE[kind], member)
        for end, search, _ in _precipitation_parts(system, lead, window):
            files.ask(system, run, end, search, members[0])

    have, fields, spreads = [], [], []
    for run in runs:
        lead = hours_between(run, valid)
        try:
            raw = files.read(system, run, lead, _STATE[kind], members[0])
            values = _derive(raw)
            spread = _derive_spread(files.read(system, run, lead, _STATE[kind], "spr"), raw) if system == "GEFS" else {}
            values["precip"] = np.maximum(0, sum(
                sign * files.read(system, run, end, search, members[0])["precip"]
                for end, search, sign in _precipitation_parts(system, lead, window)))
        except Exception as error:
            logger.warning(f"Leaving out the {system} run of {run:%d %b %H} UTC: {error}")
            continue
        have.append(run)
        fields.append(values)
        spreads.append(spread)
    if len(have) < 2:
        logger.warning(f"{system} has fewer than two runs for this time")
        return None
    out = Runs(system, have, {k: np.stack([f[k] for f in fields]) for k in fields[0]},
               {k: np.stack([s[k] for s in spreads]) for k in spreads[0]})
    lead = hours_between(have[-1], valid)
    for side in (-STEP_HOURS, STEP_HOURS):
        try:
            raw = files.read(system, have[-1], lead + side, _PATTERN[kind], members[0])
            out.around[side] = {"z500": raw["z"] / 10, "mslp": raw["mslp"] / 100}
        except Exception as error:
            logger.warning(f"No {system} field {side:+d} hours from the valid time: {error}")
    return out


def fetch_origin(runs: Runs, valid: datetime, files: Files) -> None:
    """Add the 500 mb height difference between the two newest runs at earlier times."""
    kind, (old, new) = _center(runs.system), runs.runs[-2:]
    length = hours_between(new, valid)
    times = [new + timedelta(hours=h) for h in range(0, length + 1, STEP_HOURS)]
    for t in times:
        for run in (old, new):
            files.ask(runs.system, run, hours_between(run, t), _PATTERN[kind])
    try:
        height = {run: np.stack([files.read(runs.system, run, hours_between(run, t), _PATTERN[kind])["z"] / 10
                                 for t in times]) for run in (old, new)}
    except Exception as error:
        logger.warning(f"Cannot follow the {runs.system} change back in time: {error}")
        return
    runs.origin = Origin(times, height[new], height[new] - height[old])


def hours_between(run: datetime, valid: datetime) -> int:
    return round((valid - run).total_seconds() / 3600)


# ---------------------------------------------------------------- page


def _pack(values: np.ndarray, mask: Optional[np.ndarray] = None) -> dict:
    """A stack of maps as 16-bit integers: value = low + step * integer, -1 for no data."""
    values = np.where(mask, np.nan, values) if mask is not None else np.asarray(values, dtype=float)
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    step = max((high - low) / 32000, 1e-9)
    whole = np.where(np.isfinite(values), np.rint((np.nan_to_num(values) - low) / step), -1)
    return {"low": low, "step": step, "q": base64.b64encode(np.ascontiguousarray(whole, dtype="<i2").tobytes()).decode()}


def pack(systems: Sequence[Runs], valid: datetime, window: int) -> dict:
    """Everything the page needs, ready for JSON."""
    lat, lon = common_grid()
    grid = SphereGrid(lat, lon)

    def stamp(t):
        return int((t - datetime(1970, 1, 1)).total_seconds() * 1000)

    names = {k: {"name": n, "unit": u, "decimals": d, "step": s, "ground": k in GROUND} for k, (n, u, d, s, _) in SHOWN.items()}
    names["precip"].update(name=f"{window}-hour precipitation")
    out = {"valid": stamp(valid), "lat": [float(x) for x in lat], "lon": [float(x) for x in lon],
           "quantities": names, "systems": {}}
    for runs in systems:
        ground = runs.fields["surface"].min(axis=0)
        packed = {}
        for key, (_, _, _, _, level) in SHOWN.items():
            mask = None if level is None else np.broadcast_to(ground < level, runs.fields[key].shape)
            packed[key] = _pack(runs.fields[key], mask)
        found = [find_systems(grid, z, p) for z, p in zip(runs.fields["z500"], runs.fields["mslp"])]
        chains = follow(found)
        sides = {s: find_systems(grid, f["z500"], f["mslp"]) for s, f in runs.around.items()}
        add_motion(chains, sides.get(-STEP_HOURS, []), sides.get(STEP_HOURS, []))
        entry = {
            "name": SYSTEMS[runs.system], "runs": [stamp(r) for r in runs.runs], "fields": packed,
            "spread": {k: _pack(v) for k, v in runs.spread.items()},
            "chains": [{"kind": c.kind, "summary": summarize(c),
                        "places": [None if p is None else [round(p.lat, 2), round(p.lon, 2), round(p.strength, 1)]
                                   for p in c.places]} for c in chains],
        }
        if runs.origin is not None:
            coarse = SphereGrid(lat[::2], lon[::2])
            thin = runs.origin.change[:, ::2, ::2]
            entry["origin"] = {
                "times": [stamp(t) for t in runs.origin.times], "lat": [float(x) for x in coarse.lat],
                "lon": [float(x) for x in coarse.lon], "height": _pack(runs.origin.height[:, ::2, ::2]),
                "change": _pack(thin), "broad": _pack(np.stack([coarse.smooth(c, 150) for c in thin])),
            }
        out["systems"][runs.system] = entry
    return out


def write_trend_page(data: dict, path, in_app: bool = False) -> None:
    """Write the page. Outside the app it holds its own base map."""
    from . import base
    from .constants import REGIONS
    from .reminders import REMINDERS
    from .viewer import load_cities

    here, card = Path(__file__).parent, REMINDERS["trend"]
    regions = {key: {"name": r["name"], "extent": r["extent"], "center": r["projection_params"]["central_longitude"],
                     "parallels": r["projection_params"]["standard_parallels"]} for key, r in REGIONS.items()}
    west, east, south, north = DOMAIN
    regions["ALL"] = {"name": "North America", "extent": [west + 30, east - 10, south + 4, north - 7],
                      "center": -105, "parallels": [30, 55]}
    data = {**data, "regions": regions, "base": None if in_app else {name: base.load(name) for name in base.NAMES},
            "cities": load_cities(),
            "reminder": {"Shows": card.shows, "Equation": card.equation, "Look for": card.look_for, "Careful": card.careful}}
    page = Template((here / "trend.html").read_text(encoding="utf-8")).substitute(
        engine=(here / "trend.js").read_text(encoding="utf-8"), mapjs=(here / "map.js").read_text(encoding="utf-8"),
        data=json.dumps(data, ensure_ascii=False).replace("</", "<\\/"),
    )
    Path(path).write_text(page, encoding="utf-8")


def collect(cycle: datetime, lead: int, count: int, config) -> Tuple[List[Runs], datetime]:
    """Download every system's runs up to ``cycle`` for the time ``lead`` hours later.

    Raises:
        InvalidParameterError: If the times are not multiples of 6 hours in range.
        DataFetchError: If no system has two runs.
    """
    from .exceptions import DataFetchError, InvalidParameterError

    if lead % 6 or not 6 <= lead <= 120:
        raise InvalidParameterError("The forecast time must be a multiple of 6, from 6 to 120 hours")
    if not 2 <= count <= 13:
        raise InvalidParameterError("The number of runs must be from 2 to 13")
    if cycle.hour % 6 or cycle.minute:
        raise InvalidParameterError("Runs start at 00, 06, 12 and 18 UTC")
    valid = cycle + timedelta(hours=lead)
    files = Files(config.cache_dir)
    try:
        found = [r for s in SYSTEMS if (r := fetch_runs(s, cycle, valid, count, files)) is not None]
        for runs in found:
            if runs.system != "GEFS":
                fetch_origin(runs, valid, files)
    finally:
        files.close()
    if not found:
        raise DataFetchError("No model has two runs for that time yet. Try an earlier run.")
    return found, valid


def create_trend_page(cycle: datetime, output_path, lead: int = 48, count: int = 9, config=None,
                      in_app: bool = False) -> str:
    """Download successive runs and write the page.

    Args:
        cycle: Newest run to include.
        output_path: HTML file to write.
        lead: Hours from that run to the valid time; a multiple of 6.
        count: Runs per system, 6 hours apart.
        in_app: Leave the base map to the app.
    """
    from .config import Config

    config = config or Config()
    config.ensure_directories()
    found, valid = collect(cycle, lead, count, config)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_trend_page(pack(found, valid, precipitation_window(lead)), path, in_app)
    return str(path)
