"""The chart, the feature, the trend and the spread that go with one sentence of a discussion.

Runs are read from what the app has already prepared, so nothing is downloaded here. A run-to-run
trend compares runs of each model at the same hours. The spread is that of the ensemble the Ask page holds,
which has a time every 12 hours.

A number in the text is held against the models as they are now. Forecasters know more than the models
do, so a difference is reported as one and never as a mistake.
"""

import base64
import json
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..calculations.features import find_closed_minima
from ..daily import Units, direction
from ..dynamics import SphereGrid
from ..frames import restore
from ..mixing import KNOTS
from ..trend import distance_km
from .link import SUBJECTS, Passage, Where, find_claim
from .text import utc

LOCAL_KM = 200.0  # an office's own area, around its town
WIDE_KM = 1000
NEAR_KM = 400  # the map for weather at the ground
REACH_KM = 2200.0  # how far from the office a feature of the pattern is looked for
NAMED_KM = 600.0  # how far beyond an area that the text names
SAME_KM = 900.0  # two runs, or two members, have the same feature if theirs are this close
RUNS = 4
SHARE = 90  # percentile that stands for "the stronger parts of the area"


@dataclass(frozen=True)
class Measure:
    """A number for the area at each hour, and how hours are put together."""

    label: str  # short, for the drawings
    words: str  # what it is, before the numbers
    field: str
    unit: str
    over: str  # "max", "min" or "sum" over the hours
    area: str = "high"  # "high" for the stronger parts of the area, "low", or "middle"
    scale: float = 1.0
    offset: float = 0.0
    small: float = 1.0  # a change smaller than this is not worth a word
    member: str = ""  # the ensemble's quantity
    member_small: float = 0.0


MEASURES = {
    "gust": Measure("Gusts", "Strongest gusts", "gust", "kt", "max", scale=KNOTS, small=4, member="gust"),
    "rain": Measure("Precipitation", "Precipitation in the wetter parts of the area", "surface/precipitation", "mm", "sum", small=3, member="precip"),
    "snow": Measure("Snow as liquid", "Snow as liquid in the snowier parts of the area", "ground/snow", "mm", "sum", small=2, member="snow"),
    "ice": Measure("Freezing rain and sleet", "Freezing rain and sleet in the icier parts of the area", "ground/ice", "mm", "sum", small=0.5, member="ice"),
    "high": Measure("Highest temperature", "Highest temperature", "ground/temperature", "°C", "max", "middle", small=1.5, member="t2m"),
    "low": Measure("Lowest temperature", "Lowest temperature", "ground/temperature", "°C", "min", "middle", small=1.5, member="t2m"),
    "t850": Measure("850 mb temperature", "Temperature at 850 mb", "temperature_advection/temperature", "°C", "middle", "middle", offset=-273.15, small=1.5, member="t850"),
    "potential": Measure("Instability with shear", "√(2 × instability) × shear", "storms/potential", "m²/s²", "max", small=100, member="severe"),
    "cape": Measure("Instability", "Instability", "storms/cape", "J/kg", "max", small=200, member="cape"),
    "shear": Measure("Shear to 6 km", "Wind shear over 6 km", "storms/shear", "kt", "max", scale=KNOTS, small=5),
    "ascent": Measure("Forcing for rising air", "Forcing for rising air", "ascent/total", "× 10⁻¹⁸ m kg⁻¹ s⁻¹", "max", scale=1e18, small=2.5),
    "frontogenesis": Measure("Frontogenesis", "Frontogenesis at 850 mb", "frontogenesis/total", "K per 100 km per 3 h", "max", scale=1.08e9, small=0.5),
}
SUBJECT_MEASURE = {"wind": "gust", "rain": "rain", "snow": "snow", "ice": "ice", "temperature": "high", "advection": "t850", "front": "t850",
                   "severe": "potential", "thunder": "cape", "lift": "ascent", "band": "frontogenesis"}
SYSTEMS = {"low": "low", "high": "high", "trough": "trough"}
VIEWS = {"cape": "Instability", "shear": "Shear to 6 km", "gust": "Mixed down", "high": "Temperature", "low": "Temperature", "snow": "Snow", "ice": "Freezing rain and sleet"}


# ---------------------------------------------------------------- reading stored times


@lru_cache(maxsize=900)
def _field(path: str, name: str) -> Optional[np.ndarray]:
    with np.load(path) as file:
        scales = json.loads(str(file["about"]))["scales"]
        if name not in scales:
            return None
        return restore(file[name], *scales[name]).astype(np.float32)


@lru_cache(maxsize=8)
def _axes(path: str) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(path) as file:
        return file["lat"], file["lon"]


@lru_cache(maxsize=300)
def _gust(path: str) -> Optional[np.ndarray]:
    """The wind that people would feel, m/s: what mixes down where there is a strong jet, else the model's own gust."""
    from ..daily import MIXING_JET_KT

    own, mixed, jet, u, v = (_field(path, n) for n in ("columns/gust", "mixed/wind", "mixed/jet", "columns/u", "columns/v"))
    if mixed is None:
        return own
    wind = np.hypot(u[0], v[0])
    return np.fmax(wind, mixed if own is None else np.where(jet * KNOTS >= MIXING_JET_KT, mixed, own))


def read_field(path: str, name: str) -> Optional[np.ndarray]:
    return _gust(path) if name == "gust" else _field(path, name)


@dataclass(frozen=True)
class System:
    kind: str  # "low", "high", "trough" or "ridge"
    lat: float
    lon: float
    value: float  # hPa, or vorticity in 1e-5 per second


def find_all(lat, lon, height_dam, mslp) -> List[System]:
    grid, out = SphereGrid(lat, lon), []

    def add(kind, values, depth, sign, scale=1.0):
        for i, j in find_closed_minima(sign * values, grid.lat, grid.lon, depth):
            if 2 < i < grid.lat.size - 3 and 2 < j < grid.lon.size - 3:
                out.append(System(kind, float(grid.lat[i]), float(grid.lon[j]), float(values[i, j]) * scale))

    add("low", mslp, 2.0, 1)
    add("high", mslp, 2.0, -1)
    u, v = grid.geostrophic_wind(grid.smooth(height_dam, 250) * 10)
    vorticity = grid.smooth(grid.vorticity(u, v), 100)
    add("trough", vorticity, 1.0e-5, -1, 1e5)
    add("ridge", vorticity, 1.0e-5, 1, 1e5)
    return [s for s in out if s.kind in ("low", "high") or abs(s.value) >= 2]


@lru_cache(maxsize=300)
def _systems(path: str) -> Tuple[System, ...]:
    lat, lon = _axes(path)
    height, mslp = _field(path, "waves/height"), _field(path, "surface/mslp")
    if height is None or mslp is None:
        return ()
    # Every second point: systems are far larger than the grid.
    return tuple(find_all(lat[::2].astype(float), lon[::2].astype(float), height[::2, ::2] / 10.0, mslp[::2, ::2].astype(float)))


@lru_cache(maxsize=64)
def _circle(path: str, lat: float, lon: float, km: float) -> np.ndarray:
    lats, lons = _axes(path)
    return distance_km(*np.meshgrid(lats, lons, indexing="ij"), lat, lon) <= km


def over_area(values: np.ndarray, inside: np.ndarray, how: str) -> float:
    found = values[inside]
    found = found[np.isfinite(found)]
    return float(np.percentile(found, {"high": SHARE, "low": 100 - SHARE, "middle": 50}[how])) if found.size else float("nan")


# ---------------------------------------------------------------- the runs


class Runs:
    """The runs that the app has ready, by model, newest first."""

    def __init__(self, ready: Callable[[str], Optional[str]], cycles: Dict[str, Sequence[datetime]], leads: Dict[str, Sequence[int]]):
        """``ready`` gives the path of a stored time by its key, or None."""
        self.ready, self.cycles, self.leads = ready, cycles, {m: set(v) for m, v in leads.items()}

    def path(self, model: str, cycle: datetime, valid: datetime) -> Optional[str]:
        lead = (valid - cycle).total_seconds() / 3600
        return self.ready(f"{model.lower()}-{cycle:%Y%m%d%H}-{lead:.0f}") if lead in self.leads[model] else None

    def times(self, model: str, cycle: datetime, start: datetime, end: datetime) -> List[Tuple[datetime, Optional[str]]]:
        """Every forecast time of a run after the start and up to the end; the nearest one if there is none between."""
        every = sorted(cycle + timedelta(hours=h) for h in self.leads[model])
        inside = [t for t in every if start < t <= end]
        if not inside:  # a time that falls between two, or one just before the run began
            off = lambda t: max(start - t, t - end, timedelta(0))  # noqa: E731
            near = min(every, key=off)
            inside = [near] if off(near) <= timedelta(hours=6) else []
        return [(t, self.path(model, cycle, t)) for t in inside]


@dataclass
class Found:
    """One run's answer."""

    model: str
    cycle: datetime
    value: float
    when: datetime  # the hour that matters most
    path: str
    system: Optional[System] = None
    partly: bool = False  # some of the hours are beyond the run or not ready


def measure_run(runs: Runs, model: str, cycle: datetime, measure: Measure, start: datetime, end: datetime, where: Where) -> Optional[Found]:
    values, times = [], runs.times(model, cycle, start, end)
    for when, path in times:
        raw = read_field(path, measure.field) if path else None
        if raw is not None:
            value = over_area(raw, _circle(path, where.lat, where.lon, where.km), measure.area) * measure.scale + measure.offset
            if np.isfinite(value):
                values.append((value, when, path))
    if not values:
        return None
    # Precipitation adds up, so a sum over some of the hours says nothing about the whole.
    partly = len(values) < len(times) or end > max(t for t, _ in times) + timedelta(hours=6)
    if measure.over == "sum":
        value, (_, when, path) = sum(v for v, _, _ in values), max(values, key=lambda v: v[0])
    elif measure.over == "middle":
        value, when, path = values[len(values) // 2]
    else:
        value, when, path = (max if measure.over == "max" else min)(values, key=lambda v: v[0])
    return Found(model, cycle, value, when, path, partly=partly)


def pick_system(found: Sequence[System], kind: str, near: Where, pressure: Optional[float] = None, limit: float = REACH_KM) -> Optional[System]:
    """The system meant: near the place named, and with a pressure like the one given."""
    def cost(s):
        km = float(distance_km(near.lat, near.lon, s.lat, s.lon))
        # A deep system is more likely to be written about than a weak one a little closer.
        strength = {"low": 1010 - s.value, "high": s.value - 1020, "trough": 40 * s.value / 4, "ridge": -40 * s.value / 4}[s.kind]
        return max(km - near.km, 0) - 8 * strength + (60 * abs(s.value - pressure) if pressure else 0)

    ready = [s for s in found if s.kind == kind and distance_km(near.lat, near.lon, s.lat, s.lon) <= limit + near.km]
    return min(ready, key=cost, default=None)


def system_run(runs: Runs, model: str, cycle: datetime, when: datetime, kind: str, near: Where, pressure=None, limit=REACH_KM) -> Optional[Found]:
    path = runs.path(model, cycle, when)
    found = path and pick_system(_systems(path), kind, near, pressure, limit)
    return Found(model, cycle, found.value, when, path, found) if found else None


# ---------------------------------------------------------------- the ensemble


class Members:
    """The ensemble that an Ask page holds."""

    def __init__(self, data: dict):
        self.data, self.lat, self.lon = data, np.array(data["lat"]), np.array(data["lon"])
        self.cycle = datetime(1970, 1, 1) + timedelta(milliseconds=data["cycle"])
        self.leads, self.count = data["leads"], data["members"]

    def values(self, name: str, lead: int) -> Optional[np.ndarray]:
        """(member, lat, lon), or None if the page does not hold it at that time."""
        block = self.data["blocks"].get(f"{name}@{lead}")
        if block is None:
            return None
        shape = (self.lat.size, self.lon.size)
        mean, scale = (np.frombuffer(base64.b64decode(block[k]), "<f4").reshape(shape) for k in ("mean", "scale"))
        return mean + scale * np.frombuffer(base64.b64decode(block["q"]), "i1").reshape(self.count, *shape)

    def nearest(self, when: datetime) -> Optional[int]:
        lead = (when - self.cycle).total_seconds() / 3600
        best = min(self.leads, key=lambda h: abs(h - lead))
        return best if abs(best - lead) <= 6 else None


def read_members(text: str) -> Members:
    """The ensemble inside a finished Ask page."""
    m = re.search(r"Sensitivity\.load\((\{.*?\})\);\n", text, re.S)
    if m is None:
        raise ValueError("The page holds no ensemble")
    return Members(json.loads(m[1]))


@lru_cache(maxsize=1)
def load_members(path: str, made: float) -> Members:
    from pathlib import Path

    return read_members(Path(path).read_text(encoding="utf-8"))


def _circle_of(members: Members, where: Where) -> np.ndarray:
    # At least a few of its points, which are about 100 km apart.
    return distance_km(*np.meshgrid(members.lat, members.lon, indexing="ij"), where.lat, where.lon) <= max(where.km, 130)


@lru_cache(maxsize=40)
def _member_systems(members: Members, lead: int) -> Tuple[Tuple[System, ...], ...]:
    z, p = members.values("z500", lead), members.values("mslp", lead)
    fill = lambda a: np.where(np.isfinite(a), a, np.nanmean(a))  # noqa: E731
    return tuple(tuple(find_all(members.lat, members.lon, fill(z[m]).astype(float), fill(p[m]).astype(float))) for m in range(members.count))


# ---------------------------------------------------------------- words


def _show(value: float, unit: str, units: Units) -> str:
    if unit == "°C":
        return units.temperature(value)
    if unit == "mm":
        return units.liquid(value) if value >= 0.1 else "none"
    if unit.startswith(("×", "K per")):  # too long to repeat: the unit is said once
        return f"{value:.1f}".replace("-", "−")
    whole = f"{value:.0f}" if abs(value) >= 10 or unit in ("kt", "hPa", "J/kg", "m²/s²") else f"{value:.1f}"
    return f"{whole} {unit}".replace("-", "−")


def _ago(hours: float) -> str:
    return f"{hours:.0f} hours ago"


def describe_trend(found: List[Found], measure: Optional[Measure], units: Units, name: str) -> str:
    """How one model's newest run differs from its oldest here. ``found`` is newest first."""
    if len(found) < 2:
        return f"{name}: only one run is ready for this time."
    new, old = found[0], found[-1]
    hours = (new.cycle - old.cycle).total_seconds() / 3600
    if new.system:
        km = float(distance_km(old.system.lat, old.system.lon, new.system.lat, new.system.lon))
        change, pressure = new.value - old.value, new.system.kind in ("low", "high")
        parts = []
        if km >= 80:
            from ..daily import bearing

            parts.append(f"{round(km, -1):.0f} km farther {direction(bearing(old.system.lat, old.system.lon, new.system.lat, new.system.lon))}")
        if pressure and abs(change) >= 2:
            parts.append(f"{abs(change):.0f} hPa {'lower' if change < 0 else 'higher'}")
        elif not pressure and abs(change) >= 1.5:
            parts.append("sharper" if abs(new.value) > abs(old.value) else "weaker")
        return f"{name}: " + (" and ".join(parts) + f" than in the run {_ago(hours)}." if parts else f"little change since the run {_ago(hours)}.")
    values = [f.value for f in found][::-1]
    change, path = values[-1] - values[0], float(np.abs(np.diff(values)).sum())
    if max(values) - min(values) < measure.small:
        return f"{name}: little change over {len(values)} runs."
    if abs(change) < measure.small or (path and abs(change) / path < 0.5):
        return f"{name}: back and forth over {len(values)} runs, between {_show(min(values), measure.unit, units)} and {_show(max(values), measure.unit, units)}."
    steady = " with every run" if len(values) > 2 and (np.sign(np.diff(values)) == np.sign(change)).all() else ""
    return f"{name}: {'up' if change > 0 else 'down'}{steady}, from {_show(values[0], measure.unit, units)} {_ago(hours)} to {_show(values[-1], measure.unit, units)}."


def hold_against(claim: dict, newest: List[Found], measure: Measure, units: Units) -> Optional[dict]:
    """The number in the text beside the newest run of each model."""
    if not newest:
        return None
    # A little room either way: areas and hours never match exactly.
    room = 2.0 if measure.unit == "°C" else measure.small if measure.unit == "hPa" else max(measure.small, 0.15 * claim["high"])
    low, high = claim["low"] - room, claim["high"] + room
    states = ["lower" if f.value < low else "higher" if f.value > high else "in line" for f in newest]
    shown = " and ".join(f"{NAMES[f.model]} {_show(f.value, measure.unit, units)}" for f in newest)
    verdict = states[0] if len(set(states)) == 1 else "in between" if "in line" not in states else "in line with one"
    text = {"in line": "The models are in line with this", "lower": "The models are lower", "higher": "The models are higher",
            "in between": "The models lie on either side", "in line with one": "One model is in line with this, the other is not"}[verdict]
    return {"words": claim["words"].strip(), "verdict": verdict, "text": f"{text}: {shown}."}


NAMES = {"GFS": "GFS", "ECMWF": "European model"}


# ---------------------------------------------------------------- all of it


def choose_place(passage: Passage, office: Where, subject: str) -> Where:
    """Where to look. Weather at the ground is that of the office unless another place near it is named."""
    pattern = subject in SYSTEMS
    if pattern:
        return passage.places[0] if passage.places else replace(office, km=300)
    near = [w for w in passage.places if distance_km(w.lat, w.lon, office.lat, office.lon) <= w.km + 350]
    return replace(near[0], km=min(near[0].km, 300)) if near else office


def _region(office: Where, points: List[Tuple[float, float]], local: bool) -> dict:
    """A map that holds the office and what is pointed at, from three sizes, so that it moves as little as it can."""
    far = max([float(distance_km(office.lat, office.lon, *p)) for p in points] or [0.0])
    if local and far < 0.8 * NEAR_KM:
        return {"lat": office.lat, "lon": office.lon, "km": NEAR_KM}
    if far < 0.85 * WIDE_KM:
        return {"lat": office.lat, "lon": office.lon, "km": WIDE_KM}
    return {"region": "CONUS"}


def find_evidence(passage: Passage, subject: str, office: Where, runs: Runs, members: Optional[Members], metric: bool = False) -> dict:
    """Everything the page shows beside one sentence, for one of its subjects."""
    about, units = SUBJECTS[subject], Units(metric)
    out = {"subject": subject, "name": about.name, "none": about.why, "chart": None, "focus": None, "area": None, "said": "", "claim": None,
           "trend": None, "spread": None, "ask": None, "trendField": about.trend}
    kind = SYSTEMS.get(subject)
    if kind == "trough" and re.search(r"\bridg", passage.text, re.I) and not re.search(r"trough|short ?-?wave|(?:upper|closed|cut-?off)(?:[- ]level)? low\b", passage.text, re.I):
        kind = "ridge"
    claim = passage.claim or find_claim(passage.text, subject)
    where = choose_place(passage, office, subject)
    if kind:
        _system_evidence(out, passage, kind, where, office, runs, members, claim if claim and claim["of"] == "center" else None)
    else:
        name = SUBJECT_MEASURE.get(subject)
        if name and claim and claim["of"] in MEASURES and claim["of"] != "center":
            name = claim["of"] if not (claim["of"] == "gust" and subject != "wind" and subject != "severe") else name
        elif subject == "temperature" and re.search(r"\blows\b|overnight|tonight|chill|freeze|frost", passage.text, re.I):
            name = "low"
        _area_evidence(out, passage, name, where, office, runs, members, claim if name and claim and claim["of"] == name else None, units, bool(about.chart))
    if about.chart and out["chart"]:
        out["chart"].update(panel="frontogenesis" if subject == "front" and re.search(r"sharp|strengthen|tight|intensif", passage.text, re.I) else about.chart, view=None)
        measured = out.pop("measured", None)
        out["chart"]["view"] = VIEWS.get(measured)
    out.pop("measured", None)
    if about.ask and members is not None and out["chart"]:
        at = out["focus"] or {"lat": where.lat, "lon": where.lon}
        lead = max(12, round((datetime.fromisoformat(out["chart"]["valid"]).replace(tzinfo=None) - members.cycle).total_seconds() / 3600 / 12) * 12)
        if lead <= max(members.leads):
            spot = at if kind else {"lat": where.lat, "lon": where.lon}
            out["ask"] = {"cycle": f"{members.cycle:%Y%m%d%H}", "text": f"What drives the uncertainty in {about.ask} at {abs(spot['lat']):.1f}N {abs(spot['lon']):.1f}W at {lead} hours?"}
    return out


def _chart(found: Found) -> dict:
    lead = round((found.when - found.cycle).total_seconds() / 3600)
    return {"time": f"{found.model.lower()}-{found.cycle:%Y%m%d%H}-{lead}", "model": found.model, "cycle": f"{found.cycle:%Y%m%d%H}", "lead": lead, "valid": utc(found.when)}


def _by_run(runs: Runs, answer: Callable) -> Dict[str, List[Found]]:
    """Each model's runs that have an answer, newest first, without gaps in their times left unsaid."""
    out = {}
    for model, cycles in runs.cycles.items():
        found = [f for f in (answer(model, c) for c in cycles[:RUNS]) if f]
        if found:
            out[model] = found
    return out


def _trend(by_run: Dict[str, List[Found]], measure: Optional[Measure], units: Units, label: str, unit: str) -> Optional[dict]:
    if not by_run:
        return None
    small = measure.small if measure else 2.0
    return {"label": label, "unit": unit, "small": small, "text": [describe_trend(found, measure, units, NAMES[m]) for m, found in by_run.items()],
            "series": [{"model": NAMES[m], "points": [{"cycle": f"{f.cycle:%Y%m%d%H}", "value": round(f.value, 2), "shown": _show(f.value, unit, units)} for f in found[::-1]]}
                       for m, found in by_run.items()]}


def _spread(members: Members, lead: int, values: List[float], label: str, unit: str, units: Units, claim: Optional[dict], small: float) -> Optional[dict]:
    values = sorted(v for v in values if np.isfinite(v))
    if len(values) < 10:
        return None
    low, a, middle, b, high = np.percentile(values, [0, 25, 50, 75, 100])
    text = (f"The members nearly agree, near {_show(middle, unit, units)}." if high - low < small else
            f"From {_show(low, unit, units)} to {_show(high, unit, units)}, half of them between {_show(a, unit, units)} and {_show(b, unit, units)}.")
    out = {"label": label, "unit": unit, "values": [round(v, 2) for v in values], "of": members.count, "valid": utc(members.cycle + timedelta(hours=lead)),
           "cycle": f"{members.cycle:%Y%m%d%H}", "text": [text], "ends": [_show(low, unit, units), _show(high, unit, units)]}
    if claim:
        out["mark"] = [claim["low"], claim["high"]]
        if unit == "°C":  # either side counts
            below, above = sum(v < claim["low"] - 1 for v in values), sum(v > claim["high"] + 1 for v in values)
            out["text"].append(f"{len(values) - below - above} of {len(values)} are within what the text says, {below} colder and {above} warmer.")
        else:
            out["text"].append(f"{sum(v >= claim['low'] for v in values)} of {len(values)} reach what the text says.")
    return out


def _area_evidence(out, passage, name, where, office, runs, members, claim, units, charted) -> None:
    measure = MEASURES.get(name or "rain")
    by_run = _by_run(runs, lambda model, cycle: measure_run(runs, model, cycle, measure, passage.start, passage.end, where))
    newest = [found[0] for found in by_run.values()]
    if not newest:
        return
    # Older runs count only if they saw all of the hours that the newest did.
    by_run = {m: [f for f in found if not f.partly or measure.over != "sum" or f is found[0]] for m, found in by_run.items()}
    lead_run = next((f for f in newest if f.model == "GFS"), newest[0])
    out["chart"] = _chart(lead_run)
    if not charted:
        # No chart of its own: the surface map stays as a background, and is said to be only that.
        out["chart"].update(panel="surface", view=None, background=True)
        out["region"] = _region(office, [(where.lat, where.lon)], True)
        return
    out["measured"] = name
    out["area"] = {"lat": where.lat, "lon": where.lon, "km": where.km, "words": where.words}
    raw, inside = read_field(lead_run.path, measure.field), _circle(lead_run.path, where.lat, where.lon, where.km)
    if raw is not None and measure.area != "middle":
        at = np.unravel_index(np.nanargmax(np.where(inside & np.isfinite(raw), raw, -np.inf)), raw.shape)
        lats, lons = _axes(lead_run.path)
        if raw[at] * measure.scale > measure.small / 4:
            out["focus"] = {"lat": float(lats[at[0]]), "lon": float(lons[at[1]]), "label": _show(float(raw[at]) * measure.scale, measure.unit, units)}
    out["region"] = _region(office, [(where.lat, where.lon)], where.km <= 300)
    out["said"] = (f"{measure.words}: " + ", ".join(f"{NAMES[f.model]} {_show(f.value, measure.unit, units)}" for f in newest)
                   + (f" ({measure.unit})" if measure.unit.startswith(("×", "K per")) else "") + ".")
    if any(f.partly for f in newest):
        out["said"] += " Some of these hours are beyond the charts or not ready yet."
    if claim:
        out["claim"] = hold_against(claim, newest, measure, units)
    out["trend"] = _trend(by_run, measure, units, measure.label, measure.unit)
    if members is not None and measure.member:
        lead = members.nearest(lead_run.when)
        held = members.values(measure.member, lead) if lead is not None else None
        if held is not None:
            circle = _circle_of(members, where)
            values = [over_area(m, circle, measure.area) for m in held]
            # Amounts there are for 6 hours, so they are not held against a total for a longer time.
            total = measure.over == "sum"
            out["spread"] = _spread(members, lead, values, measure.label + (" in 6 hours" if total else ""), measure.unit, units, None if total else claim, measure.small)


def _system_evidence(out, passage, kind, where, office, runs, members, claim) -> None:
    middle = passage.start + (passage.end - passage.start) / 2
    pressure = (claim["low"] + claim["high"]) / 2 if claim else None
    limit = NAMED_KM if passage.places else REACH_KM
    units, best = Units(), None
    for model, cycles in runs.cycles.items():
        for cycle in cycles[:RUNS]:
            times = [t for t, path in runs.times(model, cycle, passage.start, passage.end) if path]
            for when in sorted(times, key=lambda t: abs(t - middle)):
                best = system_run(runs, model, cycle, when, kind, where, pressure, limit)
                if best:
                    break
            if best:
                break
        if best:
            break
    if best is None:
        # The chart is still worth having, though the feature was not found on it.
        fallback = measure_run(runs, "GFS", runs.cycles["GFS"][0], MEASURES["rain"], passage.start, passage.end, office) if runs.cycles.get("GFS") else None
        if fallback:
            out["chart"], out["region"] = _chart(fallback), _region(office, [(where.lat, where.lon)], False)
            out["said"] = f"No {NOUNS[kind]} stands out on the chart near there at this time."
        return
    s = best.system
    out["chart"] = _chart(best)
    label = f"{s.value:.0f} hPa" if kind in ("low", "high") else NOUNS[kind]
    out["focus"] = {"lat": s.lat, "lon": s.lon, "label": label}
    out["region"] = _region(office, [(s.lat, s.lon)], False)
    here = Where(s.lat, s.lon, 0, "")
    by_run = _by_run(runs, lambda model, cycle: system_run(runs, model, cycle, best.when, kind, here, None, SAME_KM))
    from ..daily import bearing

    km = float(distance_km(office.lat, office.lon, s.lat, s.lon))
    where_is = "over the office’s area" if km < 150 else f"{round(km, -1):.0f} km to the {direction(bearing(office.lat, office.lon, s.lat, s.lon))} of the office"
    out["said"] = f"The {f'{s.value:.0f} hPa ' if kind in ('low', 'high') else ''}{NOUNS[kind]} is {where_is} in the {NAMES[best.model]}."
    others = [f[0] for m, f in by_run.items() if m != best.model]
    if others:
        apart = float(distance_km(s.lat, s.lon, others[0].system.lat, others[0].system.lon))
        out["said"] += f" The {NAMES[others[0].model]} has it {'in the same place' if apart < 80 else f'{round(apart, -1):.0f} km from there'}" + (
            f", at {others[0].value:.0f} hPa." if kind in ("low", "high") else ".")
    unit = "hPa" if kind in ("low", "high") else "× 10⁻⁵ s⁻¹"
    if claim:
        out["claim"] = hold_against(claim, [f[0] for f in by_run.values()], replace(MEASURES["gust"], unit="hPa", small=4), units)
    out["trend"] = _trend(by_run, None, units, "Pressure" if unit == "hPa" else "Vorticity", unit)
    if passage.end > best.when + timedelta(hours=12) and runs.path(best.model, best.cycle, best.when + timedelta(hours=6)) is None:
        out["said"] += " The hours after this are beyond the charts or not ready yet."
    if members is None:
        return
    lead = members.nearest(best.when)
    if lead is None:
        return
    found = [pick_system(m, kind, here, None, SAME_KM) for m in _member_systems(members, lead)]
    held = [f for f in found if f]
    if len(held) < 10:
        out["spread"] = {"label": NOUNS[kind], "unit": "", "values": [], "of": members.count, "valid": utc(members.cycle + timedelta(hours=lead)), "cycle": f"{members.cycle:%Y%m%d%H}",
                         "text": [f"Only {len(held)} of {members.count} members have this {NOUNS[kind]} near here."], "ends": []}
        return
    out["spread"] = _spread(members, lead, [f.value for f in held], "Pressure" if unit == "hPa" else "Vorticity", unit, units, None, 2 if unit == "hPa" else 1)
    lat, lon = np.mean([f.lat for f in held]), np.mean([f.lon for f in held])
    away = np.array([float(distance_km(lat, lon, f.lat, f.lon)) for f in held])
    out["spread"]["places"] = [[round(f.lat, 2), round(f.lon, 2)] for f in held]
    out["spread"]["text"].insert(0, f"{len(held)} of {members.count} members have it, typically {round(float(np.sqrt((away**2).mean())), -1):.0f} km from their middle.")


NOUNS = {"low": "surface low", "high": "surface high", "trough": "500 mb trough", "ridge": "500 mb ridge"}
