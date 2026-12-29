"""Pack an ensemble forecast into a page that answers "what drives this?".

The page does the statistics itself (``sensitivity.js``), so any variable,
place and time can be asked about without a server. This module downloads the
members, coarsens them, and finds the features that drivers are named after.
"""

import base64
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .calculations.features import find_closed_minima
from .dynamics import SphereGrid

logger = logging.getLogger("synoptic_charts.uncertainty")

DOMAIN = (-170.0, -50.0, 20.0, 65.0)  # west, east, south, north
MEMBERS = 31  # control and 30 perturbed
SMOOTHING_KM = 60.0
KNOTS = 1.943844


# key: (name, unit, decimals, contour step, level in hPa below which it is underground)
QUANTITIES = {
    "z500": ("500 mb height", "dam", 1, 6, 500),
    "mslp": ("sea-level pressure", "hPa", 1, 4, None),
    "t850": ("850 mb temperature", "°C", 1, 3, 850),
    "pwat": ("precipitable water", "mm", 1, 5, None),
    "wind925": ("925 mb wind", "kt", 0, 10, 925),
    "precip": ("6-hour precipitation", "mm", 1, 5, None),
    "gust": ("gusts at the ground", "kt", 0, 10, None),
    "t2m": ("temperature at the ground", "°C", 1, 5, None),
    "snow": ("6-hour snow as liquid", "mm", 1, 5, None),
    "ice": ("6-hour freezing rain and sleet", "mm", 1, 2, None),
    "cape": ("instability", "J/kg", 0, 500, None),
    "severe": ("severe thunderstorm potential", "m²/s²", 0, 300, None),
}
# Fields searched for drivers. The rest can be asked about but are left out here,
# because they respond to the pattern rather than set it up.
STATES = ["z500", "mslp", "t850", "pwat"]
# Quantities that are zero in many members, and the least that counts as any.
SPARSE = {"precip": 0.25, "snow": 0.25, "ice": 0.1, "cape": 50, "severe": 50}
# Levels worth counting members at, the same as in the day view where it has them.
MARKS = {"gust": 40, "cape": 500, "severe": 500}
LIMITS = {
    "gust": "This is the model’s own gust. With 50 kt or more aloft, Wind mixing did better in past storms.",
    "snow": "Precipitation is shared between kinds by how long the model had each in the 6 hours.",
    "ice": "Precipitation is shared between kinds by how long the model had each in the 6 hours.",
    "cape": "This is for the most unstable air in the lowest 180 mb, at one moment.",
    "severe": "√(2 × instability) × the change of wind from 10 m to 500 mb, at one moment. It says what storms could become, not whether they form.",
}

_NOW = r":(?:anl|\d+ (?:hour|day) fcst)"
_SEARCH = (
    r":(?:HGT:500 mb|PRMSL:mean sea level|TMP:850 mb|TMP:2 m above ground|PWAT:entire atmosphere[^:]*"
    r"|(?:UGRD|VGRD):(?:925 mb|500 mb|10 m above ground)|PRES:surface|CAPE:180-0 mb above ground)" + _NOW
)
_GUST = ":GUST:surface" + _NOW  # only in the quarter-degree files


def _search_string(lead: int) -> str:
    if lead == 0:
        return _SEARCH
    # The last 6 hours, in hour or day notation: how much fell, and how long as each kind.
    from .data.accumulation import window_search_string

    amount = window_search_string((lead - 6, lead))
    kinds = amount.replace(":APCP:", ":(?:CSNOW|CICEP|CFRZR|CRAIN):").removesuffix(" acc") + " ave"
    return f"(?:{_SEARCH}|{amount}|{kinds})"


def member_fields(records: Sequence, gust: Optional[np.ndarray], lead: int) -> Dict[str, np.ndarray]:
    """One member at one time, from its decoded records, in the units asked about.

    Raises:
        ValueError: If a field is missing.
    """
    from .members import share_kinds

    found = {(r.name, r.level if r.name in ("gh", "t", "u", "v") else 0): r.values for r in records}
    needed = {("gh", 500), ("prmsl", 0), ("t", 850), ("2t", 0), ("pwat", 0), ("u", 925), ("v", 925), ("u", 500), ("v", 500),
              ("10u", 0), ("10v", 0), ("sp", 0), ("cape", 0)}
    if lead:
        needed |= {(n, 0) for n in ("tp", "csnow", "cicep", "cfrzr", "crain")}
    missing = sorted(f"{n} {p or ''}".strip() for n, p in needed - set(found)) + ([] if gust is not None else ["gust"])
    if missing:
        raise ValueError(f"missing {', '.join(missing)} at {lead} h")
    out = {
        "z500": found["gh", 500] / 10, "mslp": found["prmsl", 0] / 100, "t850": found["t", 850] - 273.15, "pwat": found["pwat", 0],
        "wind925": np.hypot(found["u", 925], found["v", 925]) * KNOTS, "surface": found["sp", 0] / 100,
        "t2m": found["2t", 0] - 273.15, "cape": np.maximum(found["cape", 0], 0),
        "gust": np.maximum(gust, np.hypot(found["10u", 0], found["10v", 0])) * KNOTS,
    }
    shear = np.hypot(found["u", 500] - found["10u", 0], found["v", 500] - found["10v", 0])
    out["severe"] = np.sqrt(2 * out["cape"]) * shear
    if lead:
        kinds = share_kinds(found["tp", 0], found["csnow", 0], found["cicep", 0] + found["cfrzr", 0], found["crain", 0], out["t2m"] < 0)
        out.update(precip=found["tp", 0], snow=kinds["snow"], ice=kinds["ice"])
    return out


def fetch_ensemble(
    cycle: datetime, leads: Sequence[int], cache_dir, workers: int = 6
) -> Tuple[Dict[Tuple[str, int], np.ndarray], np.ndarray, np.ndarray]:
    """Download GEFS members and derive the quantities.

    Returns:
        Arrays shaped (member, lat, lon) keyed by (quantity, lead), plus the
        surface pressure of the control as ("surface", lead); and the axes.

    Raises:
        DataFetchError: If fewer than 25 members are complete.
    """
    from herbie import Herbie

    from .data.fields import _ranges, decode
    from .exceptions import DataFetchError

    def download(member: int, lead: int):
        return [_ranges(Herbie(cycle, model="gefs", product=product, member=member, fxx=lead, save_dir=str(cache_dir), verbose=False), search)
                for product, search in (("atmos.5", _search_string(lead)), ("atmos.25", _GUST))]

    west, east, south, north = DOMAIN
    members: List[Dict[Tuple[str, int], np.ndarray]] = []
    lat = lon = None
    with ThreadPoolExecutor(workers) as pool:
        futures = {(m, lead): pool.submit(download, m, lead) for m in range(MEMBERS) for lead in leads}
        for m in range(MEMBERS):
            fields: Dict[Tuple[str, int], np.ndarray] = {}
            try:
                for lead in leads:
                    # Decoding stays in this thread. What is done with is let go, as all of it at once is large.
                    half, quarter = futures.pop((m, lead)).result()
                    records, gusts = list(decode(half, (west, east, south, north))), list(decode(quarter, (west, east, south, north)))
                    if not records or not gusts:
                        raise ValueError(f"no data at {lead} h")
                    lat, lon = records[0].lat, records[0].lon
                    i, j = (np.argmin(np.abs(fine[:, None] - coarse), axis=0) for fine, coarse in ((gusts[0].lat, lat), (gusts[0].lon, lon)))
                    fields.update({(k, lead): v.astype(np.float32) for k, v in member_fields(records, gusts[0].values[np.ix_(i, j)], lead).items()})
            except Exception as error:
                logger.warning(f"Leaving out member {m}: {error}")
                continue
            members.append(fields)
    if len(members) < 25:
        raise DataFetchError(f"Only {len(members)} of {MEMBERS} GEFS members are complete")

    out: Dict[Tuple[str, int], np.ndarray] = {}
    for lead in leads:
        for name in (*QUANTITIES, "surface"):
            if (name, lead) in members[0]:
                out[(name, lead)] = np.stack([f.pop((name, lead)) for f in members]).astype(float)
        out[("surface", lead)] = out[("surface", lead)].mean(axis=0)
    return out, lat, lon


def find_features(grid: SphereGrid, z500: np.ndarray, mslp: np.ndarray) -> List[dict]:
    """Surface centers, upper troughs and ridges in the ensemble mean."""
    features = []

    def add(field, kind, points):
        for i, j in points:
            features.append({"field": field, "kind": kind,
                             "lat": round(float(grid.lat[i]), 1), "lon": round(float(grid.lon[j]), 1)})

    add("mslp", "surface low", find_closed_minima(mslp, grid.lat, grid.lon, 2.0))
    add("mslp", "surface high", find_closed_minima(-mslp, grid.lat, grid.lon, 2.0))
    # Curvature of the height field marks open troughs, which have no closed contour.
    u, v = grid.geostrophic_wind(grid.smooth(z500, 250) * 10)
    vorticity = grid.smooth(grid.vorticity(u, v), 100)
    add("z500", "500 mb trough", find_closed_minima(-vorticity, grid.lat, grid.lon, 1.0e-5))
    add("z500", "500 mb ridge", find_closed_minima(vorticity, grid.lat, grid.lon, 1.0e-5))
    return features


def pack(
    ensemble: Mapping[Tuple[str, int], np.ndarray],
    lat: np.ndarray,
    lon: np.ndarray,
    cycle: datetime,
    stride: int = 2,
) -> dict:
    """Smooth, thin and encode the ensemble for the page."""
    grid = SphereGrid(lat, lon)
    leads = sorted({lead for _, lead in ensemble})
    coarse = SphereGrid(grid.lat[::stride], grid.lon[::stride])
    blocks, features = {}, {}

    def encode(array, kind):
        return base64.b64encode(np.ascontiguousarray(array, dtype=kind).tobytes()).decode()

    count = None
    for lead in leads:
        surface = ensemble.get(("surface", lead))
        means = {}
        for key, (_, _, _, _, level) in QUANTITIES.items():
            if (key, lead) not in ensemble:
                continue
            values = np.stack([grid.smooth(m, SMOOTHING_KM)[::stride, ::stride] for m in ensemble[(key, lead)]])
            count = len(values)
            mean = values.mean(axis=0)
            anomaly = values - mean
            scale = np.abs(anomaly).max(axis=0) / 127
            means[key] = mean.copy()
            if level is not None and surface is not None:
                ground = grid.smooth(surface, SMOOTHING_KM)[::stride, ::stride] < level
                mean[ground], scale[ground] = np.nan, 0
            bytes_ = np.rint(np.divide(anomaly, scale, out=np.zeros_like(anomaly), where=scale > 0))
            blocks[f"{key}@{lead}"] = {
                "mean": encode(mean, "<f4"), "scale": encode(scale, "<f4"), "q": encode(bytes_, "i1"),
            }
        features[str(lead)] = find_features(coarse, means["z500"], means["mslp"])
    return {
        "cycle": int((cycle - datetime(1970, 1, 1)).total_seconds() * 1000),
        "leads": [int(x) for x in leads],
        "lat": [round(float(x), 3) for x in coarse.lat],
        "lon": [round(float(x), 3) for x in coarse.lon],
        "members": count,
        "states": STATES,
        "quantities": {k: {"name": n, "unit": u, "decimals": d, "step": s, "sparse": SPARSE.get(k), "mark": MARKS.get(k), "limit": LIMITS.get(k)}
                       for k, (n, u, d, s, _) in QUANTITIES.items()},
        "features": features,
        "blocks": blocks,
    }


def _map_lines() -> List[List[List[float]]]:
    from .base import outlines

    west, east, south, north = DOMAIN
    return outlines((west + 8, east - 8, south + 8, north - 8))


def write_ask_page(data: dict, path, lines: Optional[list] = None) -> None:
    """Write the self-contained page."""
    here = Path(__file__).parent
    data = {**data, "lines": _map_lines() if lines is None else lines}
    page = Template((here / "ask.html").read_text(encoding="utf-8")).substitute(
        sensitivity=(here / "sensitivity.js").read_text(encoding="utf-8"),
        questions=(here / "questions.js").read_text(encoding="utf-8"),
        data=json.dumps(data, ensure_ascii=False).replace("</", "<\\/"),
    )
    Path(path).write_text(page, encoding="utf-8")


def create_ask_page(cycle: datetime, output_path, max_lead: int = 48, step: int = 12, config=None) -> str:
    """Download an ensemble run and write the page.

    Args:
        cycle: GEFS run.
        output_path: HTML file to write.
        max_lead: Last forecast hour, up to 120.
        step: Hours between times; a multiple of 6.
    """
    from .config import Config
    from .exceptions import InvalidParameterError

    if step % 6 or step <= 0 or not step <= max_lead <= 120:
        raise InvalidParameterError("step must be a multiple of 6, and max_lead between step and 120")
    config = config or Config()
    config.ensure_directories()
    ensemble, lat, lon = fetch_ensemble(cycle, range(0, max_lead + 1, step), config.cache_dir)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_ask_page(pack(ensemble, lat, lon, cycle), path)
    return str(path)
