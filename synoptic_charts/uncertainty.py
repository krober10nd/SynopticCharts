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
}
# Fields searched for drivers. Wind and precipitation can be asked about but
# are left out here, because they respond to the pattern rather than set it up.
STATES = ["z500", "mslp", "t850", "pwat"]

_SEARCH = (
    r":(?:HGT:500 mb|PRMSL:mean sea level|TMP:850 mb|PWAT:entire atmosphere[^:]*"
    r"|UGRD:925 mb|VGRD:925 mb|PRES:surface):(?:anl|\d+ (?:hour|day) fcst)"
)


def _search_string(lead: int) -> str:
    if lead == 0:
        return _SEARCH
    # The bucket of the last 6 hours, in hour or day notation.
    from .data.accumulation import window_search_string

    return f"(?:{_SEARCH}|{window_search_string((lead - 6, lead))})"


def fetch_ensemble(
    cycle: datetime, leads: Sequence[int], cache_dir, workers: int = 8
) -> Tuple[Dict[Tuple[str, int], np.ndarray], np.ndarray, np.ndarray]:
    """Download GEFS members and derive the quantities.

    Returns:
        Arrays shaped (member, lat, lon) keyed by (quantity, lead), plus the
        surface pressure of the control as ("surface", lead); and the axes.

    Raises:
        DataFetchError: If fewer than 25 members are complete.
    """
    from herbie import Herbie

    from .exceptions import DataFetchError

    def download(member: int, lead: int):
        source = Herbie(cycle, model="gefs", product="atmos.5", member=member, fxx=lead,
                        save_dir=str(cache_dir), verbose=False)
        source.download(_search_string(lead), verbose=False)
        return source

    jobs = [(m, lead) for m in range(MEMBERS) for lead in leads]
    with ThreadPoolExecutor(workers) as pool:
        futures = {job: pool.submit(download, *job) for job in jobs}

    wanted = {"gh": "z", "prmsl": "mslp", "t": "t", "pwat": "pwat", "u": "u", "v": "v", "sp": "surface", "tp": "precip"}
    west, east, south, north = DOMAIN
    members: List[Dict[Tuple[str, int], np.ndarray]] = []
    lat = lon = None
    for m in range(MEMBERS):
        fields: Dict[Tuple[str, int], np.ndarray] = {}
        try:
            for lead in leads:
                # GRIB decoding is not thread-safe, so it stays in this loop.
                opened = futures[(m, lead)].result().xarray(_search_string(lead), remove_grib=False)
                for dataset in opened if isinstance(opened, list) else [opened]:
                    for name, data in dataset.data_vars.items():
                        if name not in wanted:
                            continue
                        data = data.assign_coords(
                            longitude=(data.longitude + 180) % 360 - 180
                        ).sortby("longitude").sortby("latitude").sel(
                            latitude=slice(south, north), longitude=slice(west, east)
                        )
                        lat, lon = data.latitude.values, data.longitude.values
                        fields[(wanted[name], lead)] = np.asarray(data.values, dtype=float)
                needed = {"z", "mslp", "t", "pwat", "u", "v", "surface"} | ({"precip"} if lead else set())
                missing = {k for k in needed if (k, lead) not in fields}
                if missing:
                    raise ValueError(f"missing {sorted(missing)} at {lead} h")
        except Exception as error:
            logger.warning(f"Leaving out member {m}: {error}")
            continue
        members.append(fields)
    if len(members) < 25:
        raise DataFetchError(f"Only {len(members)} of {MEMBERS} GEFS members are complete")

    out: Dict[Tuple[str, int], np.ndarray] = {}
    for lead in leads:
        def stack(name):
            return np.stack([f[(name, lead)] for f in members])

        out[("z500", lead)] = stack("z") / 10
        out[("mslp", lead)] = stack("mslp") / 100
        out[("t850", lead)] = stack("t") - 273.15
        out[("pwat", lead)] = stack("pwat")
        out[("wind925", lead)] = np.hypot(stack("u"), stack("v")) * KNOTS
        out[("surface", lead)] = stack("surface").mean(axis=0) / 100
        if lead:
            out[("precip", lead)] = stack("precip")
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
        "quantities": {k: {"name": n, "unit": u, "decimals": d, "step": s} for k, (n, u, d, s, _) in QUANTITIES.items()},
        "features": features,
        "blocks": blocks,
    }


def _map_lines() -> List[List[List[float]]]:
    """Coastlines and borders, thinned to about 0.1 degree."""
    from .viewer import natural_earth_lines

    west, east, south, north = DOMAIN
    region = {"extent": [west + 8, east - 8, south + 8, north - 8]}
    lines = []
    for points, _ in natural_earth_lines(region):
        keep = [points[0]]
        for p in points[1:-1]:
            if np.hypot(*(p - keep[-1])) > 0.12:
                keep.append(p)
        keep.append(points[-1])
        lines.append([[round(float(x), 2), round(float(y), 2)] for x, y in keep])
    return lines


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
