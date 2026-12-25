"""What followed similar forecasts in the past, and how many there were.

The archive holds every day since March 2021 at 20 Northeast airports: what the GFS
said 1 to 4 days before, and what the airport then saw (``evaluation/past.py``).
A new forecast is compared with past *forecasts*, never with past weather, because
only that says how often such a forecast comes true, false alarms included.

A forecast came true if the hazard happened within ``WITHIN`` of the place and the day: 40 km and 6 hours.
Nobody can expect a storm to match at one airport to the minute. Exact matches are kept as well.

Four rules keep the claims honest:

* **Count storms, not reports.** Twenty airports in one storm are not twenty cases.
  Matching dates in a row count as one storm, and the range given for a rate
  comes from the number of storms, not of reports.
* **Years differ.** Against the GFS, gusts have run about 1.5 kt higher since early 2024
  than before, for reasons not known. More storms from other years do not cure that,
  so every range is widened by how much rates have swung from year to year (``SWINGS``).
* **Similar has a limit.** ``SCALES`` says how different a past forecast may be. Beyond
  that nothing is added, however few there are.
* **Too few is an answer.** With under ``FEWEST`` storms no rate is given.

The archive grows. Every week the days since are collected on the repository's
``record`` branch, and ``refresh`` brings them here while the app is open.
"""

import io
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .daily import (COLD_C, GUST_KT, HEAVY_RAIN_MM, HOT_C, ICE_MM, KINDS, SNOW_MM, STORM_CAPE, STRONG_GUST_KT, WET_MM, Day)

logger = logging.getLogger("synoptic_charts.past")

FILE = Path(__file__).parent / "archive" / "northeast-gfs.npz"
ADDED = "https://raw.githubusercontent.com/krober10nd/SynopticCharts/record/added.npz"  # the days since
GAP = -32768
FEWEST = 10  # storms; below this no rate is given
WITHIN = (40, 6)  # km and hours in which a hazard counts; ``evaluation/nearby.py`` has what else was collected
NEAR_KM = 150.0  # a place farther than this from every airport is not covered

# The largest difference that still counts as similar, for each number matched on.
# Amounts are compared by square root, so that 1 and 2 mm differ more than 31 and 32.
SCALES = {
    "gust": 6.0, "jet": 12.0, "felt low": 4.0, "felt high": 3.0, "low": 4.0, "high": 4.0, "season": 45.0,
    "rain": 1.2, "snow": 0.9, "ice": 0.7, "wet": 1.2, "burst": 0.9, "cape": 10.0, "wet cape": 10.0,
}
ROOTS = {"rain", "snow", "ice", "wet", "burst", "cape", "wet cape"}

HAZARDS = {
    "ice": "freezing rain or sleet", "storm": "thunder", "snow": "an inch or more of snow", "wind": "gusts of 40 kt",
    "gale": "gusts of 50 kt", "downpour": "an inch or more of rain", "cold": "dangerous cold", "hot": "dangerous heat",
}


@dataclass
class Choice:
    """How one hazard is matched. Chosen by ``evaluation/similar.py`` on the years before 2025."""

    on: Tuple[str, ...]
    storms: int = 30  # stop once this many separate storms are found


CHOICES: Dict[str, Choice] = {
    "ice": Choice(("ice",), 30), "storm": Choice(("cape", "burst"), 120), "snow": Choice(("snow", "high"), 30),
    "wind": Choice(("gust", "jet"), 120), "gale": Choice(("gust", "jet"), 120), "downpour": Choice(("rain", "cape"), 120),
    "cold": Choice(("felt low", "season"), 60), "hot": Choice(("felt high", "season"), 15),
}


# How far a hazard's rate has strayed from year to year, beyond chance: one standard deviation,
# in log odds. From ``evaluation/similar.py swings``, each year judged by the others.
# The others were no steadier or shakier than chance allows, though six years cannot show much.
SWINGS: Dict[str, float] = {**dict.fromkeys(HAZARDS, 0.0), "storm": 0.17, "wind": 0.39}


def read(file) -> Tuple[dict, Dict[str, np.ndarray]]:
    """What a file says of itself, and its numbers in whole steps."""
    with np.load(file) as stored:
        return json.loads(str(stored["about"])), {k: stored[k] for k in stored.files if k != "about"}


def join(old: Tuple[dict, dict], new: Tuple[dict, dict]) -> Tuple[dict, dict]:
    """One record followed by another. Days that both have are taken from the old one."""
    (about, a), (later, b) = old, new
    if {**about, "first": ""} != {**later, "first": ""} or set(a) != set(b):
        raise ValueError("The added days are of another kind")
    ends = date.fromisoformat(about["first"]) + timedelta(days=len(a["seen/gust"]))
    known = (ends - date.fromisoformat(later["first"])).days
    if known < 0:
        raise ValueError(f"No days between {ends} and {later['first']}")
    # Forecasts have the days ahead first, then the days.
    return about, {k: np.concatenate([v, b[k][:, known:]], axis=1) if k.startswith("said/") else np.concatenate([v, b[k][known:]]) for k, v in a.items()}


class Archive:
    def __init__(self, file=FILE, added=None):
        """
        Args:
            added: A file of the days since, if there is one.
        """
        self.about, whole = read(file)
        if added is not None:
            self.about, whole = join((self.about, whole), read(added))
        steps = self.about["steps"]
        self.first = date.fromisoformat(self.about["first"])
        self.ahead = list(self.about["ahead"])
        self.near = {k: whole.pop(k) for k in list(whole) if "/near " in k}
        arrays = {k: np.where(v == GAP, np.nan, v * steps[k]).astype(np.float32) for k, v in whole.items()}
        self.said = complete({k[5:]: v for k, v in arrays.items() if k.startswith("said/")})
        self.seen = {k[5:]: v for k, v in arrays.items() if k.startswith("seen/")}
        self.days, self.airports = self.seen["gust"].shape
        self.season = np.array([(self.first + timedelta(days=d)).timetuple().tm_yday for d in range(self.days)], dtype=np.float32)
        self.exactly = happened(self.seen)
        self.happened = {h: self.nearby("seen", h, *WITHIN) for h in HAZARDS} if self.near else self.exactly
        self.places = np.array(list(self.about["stations"].values()))

    def date(self, day: int) -> date:
        return self.first + timedelta(days=int(day))

    @property
    def last(self) -> date:
        return self.date(self.days - 1)

    def nearby(self, kind: str, hazard: str, km: int, hours: int) -> np.ndarray:
        """Whether a hazard was "said" or "seen" within a distance and time: 1, 0, or NaN where unknown."""
        radii, slack = self.about["near"]["km"], self.about["near"]["hours"]
        bits = self.near[f"{kind}/near {hazard}"]
        return np.where(bits == GAP, np.nan, bits >> (radii.index(km) * len(slack) + slack.index(hours)) & 1).astype(np.float32)

    def covers(self, lat: float, lon: float) -> bool:
        from .explain import _distance_km

        return bool(_distance_km(lat, lon, self.places[:, 0], self.places[:, 1]).min() <= NEAR_KM)


_current: Optional[Archive] = None
_look_after = 0.0


def archive() -> Archive:
    """The record as far as this copy has it."""
    global _current
    if _current is None:
        _current = Archive()
    return _current


def fetch_added() -> bytes:
    import requests

    reply = requests.get(ADDED, timeout=20)
    reply.raise_for_status()
    return reply.content


def refresh(folder: Path, get: Callable[[], bytes] = fetch_added) -> None:
    """Take in the days collected since this copy was made. Looks once a day, and does without when it cannot."""
    global _current, _look_after
    if time.monotonic() < _look_after:
        return
    kept = Path(folder) / "added.npz"
    try:
        data = get()
        fresh = Archive(added=io.BytesIO(data))  # refuses anything that does not fit
        kept.parent.mkdir(parents=True, exist_ok=True)
        part = kept.with_suffix(".part")
        part.write_bytes(data)
        os.replace(part, kept)
        _current, _look_after = fresh, time.monotonic() + 24 * 3600
    except Exception as error:  # noqa: BLE001  offline, or not there: the record is only shorter
        logger.info("No newer past forecasts: %r", error)
        _look_after = time.monotonic() + 3600
        if _current is None and kept.exists():
            try:
                _current = Archive(added=kept)
            except Exception as problem:  # noqa: BLE001
                logger.info("The kept past forecasts do not fit: %r", problem)


def complete(said: dict) -> dict:
    """Add the sums that are matched on."""
    ice = said["sleet"] + said["freezing rain"]
    return {**said, "ice": ice, "wet": ice + said["rain"] + said["snow"]}


def happened(seen: dict) -> Dict[str, np.ndarray]:
    """Which hazards an airport saw, by the limits of ``daily.impacts``; NaN where unknown."""
    snow = np.where(np.isfinite(seen["snowfall"]), seen["snowfall"] / 10, seen["snow"])
    known = np.isfinite(seen["gust"])
    # Stored in steps, so a value just at a limit must still count.
    out = {
        "ice": seen["freezing rain"] + seen["sleet"] >= ICE_MM - 1e-3, "storm": seen["thunder"] > 0, "snow": snow >= SNOW_MM - 0.01,
        "wind": seen["gust"] >= GUST_KT, "gale": seen["gust"] >= STRONG_GUST_KT, "downpour": seen["rain"] >= HEAVY_RAIN_MM - 1e-3,
        "cold": seen["felt low"] <= COLD_C + 1e-3, "hot": seen["felt high"] >= HOT_C - 1e-3,
    }
    return {k: np.where(known, v, np.nan).astype(np.float32) for k, v in out.items()}


def said_so(said: dict) -> Dict[str, np.ndarray]:
    """Which hazards a forecast calls for, by the same limits."""
    return {
        "ice": said["ice"] >= ICE_MM, "storm": said["wet cape"] >= STORM_CAPE, "snow": said["snow"] >= SNOW_MM,
        "wind": said["gust"] >= GUST_KT, "gale": said["gust"] >= STRONG_GUST_KT, "downpour": said["rain"] >= HEAVY_RAIN_MM,
        "cold": said["felt low"] <= COLD_C, "hot": said["felt high"] >= HOT_C,
    }


def numbers(day: Day) -> dict:
    """A forecast day in the numbers that are matched on. ``evaluation/past.py`` has the same for past days."""
    m = day.moments
    wet = [x.cape for x in m if x.precipitation >= 1 and x.kind == "rain"]
    return complete({
        "high": max(x.temperature for x in m), "low": min(x.temperature for x in m), "gust": max(x.gust for x in m),
        "jet": max(x.jet for x in m), **{k: day.amounts[k] for k in KINDS},
        "felt low": min(x.feels for x in m), "felt high": max(x.feels for x in m),
        "cape": max(x.cape for x in m), "wet cape": max(wet, default=0.0), "burst": max(x.precipitation for x in m)})


def separate(days: Sequence[int]) -> np.ndarray:
    """A storm number for each day: days in a row share one."""
    days = np.asarray(days)
    unique = np.unique(days)
    number = np.concatenate([[0], np.cumsum(np.diff(unique) > 1)]) if unique.size else unique
    return number[np.searchsorted(unique, days)]


def likely_range(share: float, count: float, swing: float = 0.0, z: float = 1.2816) -> Tuple[float, float]:
    """Wilson's range for a rate, 8 in 10 by default. It stays sensible at 0 and 1.

    Args:
        swing: Year-to-year standard deviation in log odds. It acts as a limit on how much more cases can tell.
    """
    count = 1 / (1 / count + share * (1 - share) * swing**2)
    middle = (share + z * z / (2 * count)) / (1 + z * z / count)
    half = z * np.sqrt(share * (1 - share) / count + z * z / (4 * count * count)) / (1 + z * z / count)
    return max(0.0, middle - half), min(1.0, middle + half)


@dataclass
class Match:
    """What followed the past forecasts most like a new one."""

    hazard: str
    storms: int
    dates: int
    reports: int  # airport-days
    rate: float  # share of them where it happened
    low: float  # the likely range of the rate, 8 in 10
    high: float
    used: Dict[str, Tuple[float, float]] = field(default_factory=dict)  # what the matches had said, lowest and highest
    beyond: bool = False  # the new forecast is more extreme than any of them
    rows: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), int))  # (day, airport), nearest first

    @property
    def enough(self) -> bool:
        return self.storms >= FEWEST

    def spread(self, a: Archive, quantity: str) -> Tuple[float, float]:
        """What was observed after 8 in 10 of the matches."""
        v = a.seen[quantity][self.rows[:, 0], self.rows[:, 1]]
        low, high = np.nanpercentile(v, [10, 90]) if np.isfinite(v).any() else (np.nan, np.nan)
        return float(low), float(high)


def distances(a: Archive, hazard: str, ahead: int, new: dict, season: float, choice: Optional[Choice] = None) -> np.ndarray:
    """(day, airport): 1 is the largest difference that still counts as similar, in the number that differs most."""
    k, choice = a.ahead.index(ahead), choice or CHOICES[hazard]
    worst = np.zeros((a.days, a.airports), dtype=np.float32)
    for name in choice.on:
        if name == "season":
            apart = np.abs(a.season - season)
            gap = np.minimum(apart, 365.25 - apart)[:, None]
        elif name in ROOTS:
            gap = np.abs(np.sqrt(a.said[name][k]) - np.sqrt(new[name]))
        else:
            gap = np.abs(a.said[name][k] - new[name])
        worst = np.maximum(worst, gap / SCALES[name])
    return np.where(np.isfinite(a.happened[hazard]) & np.isfinite(worst), worst, np.inf)


def find(a: Archive, hazard: str, ahead: int, new: dict, season: float, choice: Optional[Choice] = None,
         without: Optional[np.ndarray] = None) -> Match:
    """The past forecasts most like a new one, and what followed.

    Args:
        ahead: Days between the run and the day.
        season: Day of the year.
        without: Days left out, for testing.
    """
    choice = choice or CHOICES[hazard]
    d = distances(a, hazard, ahead, new, season, choice)
    if without is not None:
        d = np.where(without[:, None], np.inf, d)
    # Whole days, nearest first, until there are enough storms. Within a day only the airports that match count.
    nearest = d.min(axis=1)
    order = np.argsort(nearest, kind="stable")
    order = order[nearest[order] <= 1]
    take = order.size
    if take:
        marked = np.zeros(a.days + 2, bool)
        storms = 0
        for n, day in enumerate(order):
            # A new day starts a storm, extends one, or joins two.
            storms += 1 - int(marked[day]) - int(marked[day + 2])
            marked[day + 1] = True
            if storms >= choice.storms:
                take = n + 1
                break
    chosen = order[:take]
    if not take:
        return Match(hazard, 0, 0, 0, float("nan"), 0.0, 1.0)
    limit = nearest[chosen[-1]]
    inside = np.zeros_like(d, bool)
    inside[chosen] = d[chosen] <= max(limit, 1e-9)
    rows = np.argwhere(inside)
    rows = rows[np.argsort(d[inside], kind="stable")]
    truth = a.happened[hazard][rows[:, 0], rows[:, 1]]
    number = separate(rows[:, 0])
    each = np.bincount(number)
    # Storms that hit many airports weigh more, so there are fewer independent cases than storms.
    count, rate = each.sum() ** 2 / (each**2).sum(), float(truth.mean())
    k, used, beyond = a.ahead.index(ahead), {}, False
    for name in choice.on:
        if name != "season":
            v = a.said[name][k][rows[:, 0], rows[:, 1]]
            used[name] = (float(v.min()), float(v.max()))
    main = choice.on[0]
    beyond = new[main] < used[main][0] if main == "felt low" else new[main] > used[main][1]
    return Match(hazard, int(each.size), int(np.unique(rows[:, 0]).size), len(rows), rate, *likely_range(rate, count, SWINGS[hazard]), used, bool(beyond), rows)


# ---------------------------------------------------------------- words for the page

MATCHED = {"gust": "gust", "jet": "strongest wind below 1500 m", "felt low": "lowest wind chill", "felt high": "highest heat index",
           "low": "low", "high": "high", "rain": "rain", "snow": "snow as liquid", "ice": "sleet and freezing rain", "wet": "total precipitation",
           "burst": "heaviest 3 hours", "cape": "highest instability", "wet cape": "instability while it rains"}
MENTION = 0.2  # a hazard the run does not call for is raised if it followed at least this often
LIKELY = {"wind": ("gust", "peaks"), "snow": ("snowfall", "snowfall"), "downpour": ("rain", "rain")}


def days_ahead(leads: Sequence[int]) -> int:
    """Which archived run is most like this one: 1 to 4 days before. The archived runs are from 12 UTC."""
    return int(np.clip(round((float(np.mean(leads)) - 5) / 24), 1, 4))


def _amount(name: str, value: float, metric: bool) -> str:
    if name in ("gust", "jet"):
        return f"{value:.0f}"
    if name in ("cape", "wet cape"):
        return f"{value:.0f}"
    if name in ("felt low", "felt high", "low", "high"):
        return f"{value if metric else value * 1.8 + 32:.0f}".replace("-", "−")
    if name == "snowfall":
        return f"{value / 10:.0f}" if metric else f"{value / 25.4:.0f}"
    return f"{value:.0f}" if metric else f"{value / 25.4:.2f}"


def _unit(name: str, metric: bool) -> str:
    return "kt" if name in ("gust", "jet") else "J/kg" if name in ("cape", "wet cape") else "°" if name in (
        "felt low", "felt high", "low", "high") else (" cm" if metric else " in").strip() if name == "snowfall" else "mm" if metric else "in"


def _range(name: str, low: float, high: float, metric: bool) -> str:
    a, b, unit = _amount(name, low, metric), _amount(name, high, metric), _unit(name, metric)
    space = "" if unit == "°" else " "
    return f"{a}{space}{unit}" if a == b else f"{a} to {b}{space}{unit}"


def closest(a: Archive, match: Match, most: int = 3) -> List[Tuple[date, int, int]]:
    """For the storms with the most similar forecasts: the nearest date, airports where it happened, and airports matched."""
    number, out = separate(match.rows[:, 0]), []
    truth = a.happened[match.hazard][match.rows[:, 0], match.rows[:, 1]]
    for storm in dict.fromkeys(number):  # nearest first
        day = match.rows[number == storm][0, 0]
        same = match.rows[:, 0] == day
        out.append((a.date(day), int(truth[same].sum()), int(same.sum())))
        if len(out) == most:
            break
    return out


def _count(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def words(a: Archive, match: Match, ahead: int, metric: bool = False) -> Tuple[str, str]:
    """What followed, always with how many cases it rests on; and which cases those were."""
    within = f" within {f'{WITHIN[0]} km' if metric else f'{WITHIN[0] / 1.609:.0f} miles'} and {WITHIN[1]} hours" if a.near else ""
    name, since = HAZARDS[match.hazard], f"since {a.first:%B %Y}"
    when = f"{_count(ahead, 'day')} ahead"
    if not match.storms:
        return f"No forecast like this for {name}, {when}, {since}, so there is nothing to compare it with.", ""
    like = " and ".join(f"{MATCHED[k]} of {_range(k, *v, metric)}" for k, v in match.used.items())
    near = "; ".join(f"{d.day} {d:%b %Y} ({hit} of {_count(of, 'airport')})" for d, hit, of in closest(a, match))
    basis = f"Similar: {when}, {like}{', at this time of year' if 'season' in CHOICES[match.hazard].on else ''}. Closest: {near}. Record to {a.last.day} {a.last:%b %Y}."
    beyond = " This forecast is more extreme than all of them." if match.beyond else ""
    if not match.enough:
        rows = match.rows
        hit = len(set(separate(rows[:, 0])[a.happened[match.hazard][rows[:, 0], rows[:, 1]] > 0]))
        return (f"Only {_count(match.storms, 'separate storm')} {since} had a forecast like this {when}, too few for a rate. "
                f"{name[0].upper()}{name[1:]} followed{within} in {hit} of them.{beyond}", basis)
    text = (f"{name[0].upper()}{name[1:]} followed{within} after {match.rate:.0%} of similar forecasts (likely range {match.low:.0%} to {match.high:.0%}), "
            f"from {_count(match.storms, 'separate storm')} and {_count(match.reports, 'airport-day')} {since}.{beyond}")
    if match.hazard in LIKELY:
        quantity, noun = LIKELY[match.hazard]
        low, high = match.spread(a, quantity)
        if np.isfinite(low):
            text += f" At the airport itself, {noun} {'were' if noun == 'peaks' else 'was'} {_range(quantity, low, high, metric)} in 8 of 10."
    return text, basis


def compare(day: Day, ahead: int, metric: bool = False, a: Optional[Archive] = None) -> List[dict]:
    """For each hazard a forecast day calls for, or that often follows such a forecast: what happened before."""
    a = a or archive()
    new, season = numbers(day), float(day.moments[0].valid.timetuple().tm_yday)
    calls, out = said_so(new), []
    for hazard in HAZARDS:
        if hazard == "gale":  # matching did no better than the plain hit rate when tested
            continue
        match = find(a, hazard, ahead, new, season)
        if calls[hazard] or (match.enough and match.rate >= MENTION):
            text, basis = words(a, match, ahead, metric)
            out.append({
                "hazard": hazard, "said": bool(calls[hazard]), "storms": match.storms, "reports": match.reports, "enough": match.enough,
                "percent": round(100 * match.rate) if match.enough else None, "text": text, "basis": basis})
    # The day's own hazards come first.
    return sorted(out, key=lambda c: not c["said"])
