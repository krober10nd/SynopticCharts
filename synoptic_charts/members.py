"""How many ensemble members reach each hazard, day by day.

The 31 members of the Global Ensemble Forecast System are cut to the map area by
NOAA's server, 6 hours at a time. Gusts and instability are for one moment every
6 hours, so brief peaks are missed; temperature extremes and precipitation cover
the whole time. Agreement is not a calibrated chance: members of one model tend to
agree with each other more than with the weather.
"""

import json
import logging
import time
from datetime import datetime, timedelta, timezone, tzinfo
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .daily import COLD_C, GUST_KT, HEAVY_RAIN_MM, HOT_C, ICE_MM, SNOW_MM, STORM_CAPE, WET_MM, feels_like
from .data import fields
from .data.fields import DataFetchError, ServerSlow, decode
from .frames import DISPLAY
from .mixing import KNOTS

logger = logging.getLogger("synoptic_charts.members")

MEMBERS = ["gec00"] + [f"gep{k:02d}" for k in range(1, 31)]
FEWEST = 25  # fewer than this is not worth counting
STEP_HOURS = 6
PAUSE_S = 1.7  # the server allows 120 requests a minute from one address, all processes together
FILTER = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gefs_atmos_0p25s.pl"
VARIABLES = ["GUST", "TMAX", "TMIN", "RH", "UGRD", "VGRD", "APCP", "CSNOW", "CICEP", "CFRZR", "CRAIN", "CAPE"]
LEVELS = ["surface", "2_m_above_ground", "10_m_above_ground"]
NEEDED = {"gust", "tmax", "tmin", "2r", "10u", "10v", "tp", "csnow", "cicep", "cfrzr", "crain", "cape"}
# What is kept, as whole steps of this size.
STEPS = {"gust": 1.0, "cold": 0.5, "hot": 0.5, "rain": 0.25, "snow": 0.1, "ice": 0.05, "storm": 1.0}
_last = 0.0


def url(cycle: datetime, lead: int, member: str) -> str:
    west, east, south, north = DISPLAY["extent"]
    return (f"{FILTER}?dir=%2Fgefs.{cycle:%Y%m%d}%2F{cycle:%H}%2Fatmos%2Fpgrb2sp25&file={member}.t{cycle:%H}z.pgrb2s.0p25.f{lead:03d}"
            + "".join(f"&var_{v}=on" for v in VARIABLES) + "".join(f"&lev_{p}=on" for p in LEVELS)
            + f"&subregion=&toplat={north:g}&leftlon={west % 360:g}&rightlon={east % 360:g}&bottomlat={south:g}")


def share_kinds(amount, snow, ice, rain, freezing) -> Dict[str, np.ndarray]:
    """Split precipitation by the share of the time that the model had each kind."""
    kinds = {"snow": snow, "ice": ice, "rain": rain}
    total = sum(kinds.values())
    share = {k: np.where(total > 0, v / np.where(total > 0, total, 1), 0) for k, v in kinds.items()}
    share["snow"] = np.where(total > 0, share["snow"], freezing)  # a trace may have no kind
    share["rain"] = np.where(total > 0, share["rain"], ~freezing)
    return {k: amount * s for k, s in share.items()}


def derive(found: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """What people would meet over 6 hours, from one member's fields."""
    wind = np.hypot(found["10u"], found["10v"]) * KNOTS
    out = share_kinds(found["tp"], found["csnow"], found["cicep"] + found["cfrzr"], found["crain"], found["tmax"] < 273.15)
    out["gust"] = np.maximum(found["gust"] * KNOTS, wind)
    out["cold"] = feels_like(found["tmin"] - 273.15, wind, found["2r"])
    out["hot"] = feels_like(found["tmax"] - 273.15, wind, found["2r"])
    out["storm"] = ((found["cape"] >= STORM_CAPE) & (out["rain"] >= 2)).astype(float)
    return out


def _fetch(cycle: datetime, lead: int, member: str):
    global _last
    time.sleep(max(0.0, _last + PAUSE_S - time.monotonic()))
    _last = time.monotonic()
    data = fields._get(url(cycle, lead, member), tries=1, patience=12, limit=40)
    if not data.startswith(b"GRIB"):
        raise DataFetchError("The server sent no data")
    records = list(decode(data))
    found = {r.name: r.values for r in records}
    if NEEDED - set(found):
        raise DataFetchError(f"Missing {sorted(NEEDED - set(found))} among {sorted(found)}")
    return derive(found), records[0].lat, records[0].lon


def save_time(cycle: datetime, lead: int, path: Path, fetch=_fetch) -> None:
    """Fetch every member at one time, and keep what is needed.

    Raises:
        DataFetchError: If too few members can be had.
    """
    members, again, lat, lon = {}, [], None, None
    for turn, names in enumerate((MEMBERS, again)):
        for name in names:
            try:
                members[name], lat, lon = fetch(cycle, lead, name)
            except DataFetchError as error:
                logger.info(f"{name} at {lead} h: {error}")
                if isinstance(error, ServerSlow) and turn == 0:
                    again.append(name)
                elif not members and not isinstance(error, ServerSlow):
                    raise DataFetchError(f"The ensemble has no data at {lead} hours yet") from error
    if len(members) < FEWEST:
        raise DataFetchError(f"Only {len(members)} of {len(MEMBERS)} members could be downloaded")
    stored = {}
    for name, step in STEPS.items():
        whole = np.rint(np.stack([members[m][name] for m in MEMBERS if m in members]) / step)
        stored[name] = np.clip(whole, -32000, 32000).astype("<i2")
    about = {"cycle": cycle.isoformat(), "lead": lead, "members": [m for m in MEMBERS if m in members]}
    with open(path, "wb") as file:
        np.savez_compressed(file, about=json.dumps(about), lat=lat, lon=lon, **stored)


@lru_cache(maxsize=600)
def read(path: str, lat: float, lon: float) -> Dict[str, Dict[str, float]]:
    """{member: {quantity: value}} at a place."""
    with np.load(Path(path)) as file:
        names = json.loads(str(file["about"]))["members"]
        i, j = int(np.argmin(np.abs(file["lat"] - lat))), int(np.argmin(np.abs(file["lon"] - lon)))
        values = {k: file[k][:, i, j] * step for k, step in STEPS.items()}
    return {name: {k: float(v[n]) for k, v in values.items()} for n, name in enumerate(names)}


def reaches(times: Sequence[Dict[str, float]]) -> Dict[str, bool]:
    """Which hazards one member reaches in a day, by the same levels as the icons."""
    total = {k: sum(t[k] for t in times) for k in ("rain", "snow", "ice")}
    return {
        "ice": total["ice"] >= ICE_MM, "storm": any(t["storm"] for t in times), "snow": total["snow"] >= SNOW_MM,
        "wind": max(t["gust"] for t in times) >= GUST_KT, "downpour": total["rain"] >= HEAVY_RAIN_MM,
        "cold": min(t["cold"] for t in times) <= COLD_C, "hot": max(t["hot"] for t in times) >= HOT_C,
        "rain": sum(total.values()) >= WET_MM,
    }


def agreement(paths: Sequence[Optional[str]], leads: Sequence[int], cycle: datetime, lat: float, lon: float,
              zone: Optional[tzinfo] = None, read=read) -> Dict[str, dict]:
    """For each date: how many members reach each hazard, once all of its times are ready."""
    days: Dict[str, List[Optional[str]]] = {}
    for lead, path in zip(leads, paths):
        # A 6-hour stretch belongs to the day that holds its middle.
        middle = cycle + timedelta(hours=lead - STEP_HOURS / 2)
        date = middle.replace(tzinfo=timezone.utc).astimezone(zone).date().isoformat()
        days.setdefault(date, []).append(path)
    out = {}
    for date, parts in days.items():
        ready = [p for p in parts if p]
        entry = {"run": f"{cycle:%Y%m%d%H}", "ready": len(ready), "total": len(parts)}
        if len(ready) == len(parts):
            times = [read(p, round(lat, 3), round(lon, 3)) for p in parts]
            names = set.intersection(*(set(t) for t in times))
            found = [reaches([t[name] for t in times]) for name in names]
            entry.update(of=len(names), counts={k: sum(f[k] for f in found) for k in found[0]} if found else {})
        out[date] = entry
    return out
