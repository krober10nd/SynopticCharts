"""Find the clearest example of each concept on a real chart, and explain it."""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
from scipy.ndimage import label, minimum_filter

from .calculations.features import find_closed_minima
from .dynamics import (
    Diagnostic,
    SphereGrid,
    ascent_forcing,
    frontogenesis,
    layer_q_vectors,
    temperature_advection,
    vorticity_advection,
)
from .dynamics.sphere import EARTH_RADIUS_M
from .mixing import KNOTS, LEVELS, OBSERVED_ABOVE, OBSERVED_BELOW, TESTED_JET_KT, Columns, Mixed, make_columns, mix, relative_humidity, saturation_vapor_pressure
from .severe import SOME_CAPE, SOME_POTENTIAL, Storms, describe_storms, storms_from

logger = logging.getLogger("synoptic_charts.explain")

MIXING_FRACTION = 0.85  # wind varies less than the other fields, so outline nearer its peak

# (variable, level in hPa) needed for an explanation. Level None is the surface.
FIELDS = [
    ("height", 500), ("u", 500), ("v", 500),
    ("height", 700), ("temperature", 700),
    ("height", 850), ("temperature", 850), ("u", 850), ("v", 850),
    ("pressure", None),
]
# Added when available, for the surface map: hPa, m and mm.
SURFACE_FIELDS = [("mslp", None), ("height", 1000), ("precipitation", None)]


@dataclass(frozen=True)
class Spec:
    """How one diagnostic is computed, scaled and searched."""

    key: str
    title: str
    level: int  # what its lines show, and where the ground hides it
    needs: Tuple[Tuple[str, int], ...]
    smoothing_km: float
    units: str
    scale: float
    limit: float  # color limit, display units
    floor: float  # weakest peak worth pointing at, display units
    positive: str
    negative: str
    phrases: Tuple[str, str]  # the same two, in a sentence
    peak: str
    ask: str  # the ensemble variable closest to this diagnostic
    compute: Callable[..., Diagnostic]  # from the grid, the smoothed fields and the lowest level above ground
    both: bool = False  # whether negative peaks are pointed at too


HIGH_GROUND = (850.0, 890.0)  # surface pressure, hPa, over which one layer gives way to the other


def _over_high_ground(form):
    """A layer form from 850 to 500 mb, or from 700 to 500 mb where 850 mb is below ground."""
    def compute(grid: SphereGrid, f, lowest) -> Diagnostic:
        deep = form(grid, f["height", 850], f["height", 500], 850, 500)
        shallow = form(grid, f["height", 700], f["height", 500], 700, 500)
        low, high = HIGH_GROUND
        # Smooth, but never any 850 mb where that is below ground.
        share = np.clip((np.minimum(lowest, grid.smooth(lowest, 100)) - low) / (high - low), 0, 1)

        def mix(a, b):
            return share * a + (1 - share) * b

        vector = deep.vector and tuple(mix(a, b) for a, b in zip(deep.vector, shallow.vector))
        terms = {name: mix(deep.terms[name], shallow.terms[name]) for name in deep.terms}
        return Diagnostic(mix(deep.total, shallow.total), terms, vector)

    return compute


_LAYER = (("height", 850), ("height", 700), ("height", 500), ("temperature", 700))
_VERTICAL = ("forcing for rising air", "forcing for sinking air")
SPECS = [
    Spec("ascent", "Rising and sinking air", 700, _LAYER, 150, "× 10⁻¹⁸ m kg⁻¹ s⁻¹", 1e18, 25, 4,
         "rising", "sinking", _VERTICAL, "forcing for rising air", "sea-level pressure", _over_high_ground(ascent_forcing), both=True),
    Spec("q_vector", "Q-vectors", 700, _LAYER, 150, "× 10⁻¹⁸ m kg⁻¹ s⁻¹", 1e18, 25, 4,
         "rising", "sinking", _VERTICAL, "forcing for rising air", "sea-level pressure", _over_high_ground(layer_q_vectors), both=True),
    Spec("waves", "Waves at 500 mb", 500, (("height", 500),), 100, "× 10⁻⁹ s⁻²", 1e9, 20, 1.5,
         "cyclonic", "anticyclonic", ("cyclonic vorticity advection at 500 mb", "anticyclonic vorticity advection at 500 mb"),
         "cyclonic advection", "500 mb height",
         lambda g, f, lowest: vorticity_advection(g, *g.geostrophic_wind(f["height", 500]))),
    Spec("temperature_advection", "Temperature advection", 850, tuple((n, 850) for n in ("height", "temperature", "u", "v")), 75,
         "K per 6 h", 21600, 12, 2, "warming", "cooling", ("warm advection at 850 mb", "cold advection at 850 mb"),
         "warm advection", "850 mb temperature",
         lambda g, f, lowest: temperature_advection(g, f["u", 850], f["v", 850], f["temperature", 850])),
    Spec("frontogenesis", "Frontogenesis", 850, tuple((n, 850) for n in ("height", "temperature", "u", "v")), 50,
         "K per 100 km per 3 h", 1.08e9, 3, 1, "tightening", "weakening",
         ("frontogenesis at 850 mb", "a weakening temperature gradient at 850 mb"), "frontogenesis", "850 mb temperature",
         lambda g, f, lowest: frontogenesis(g, f["u", 850], f["v", 850], f["temperature", 850], 850)),
]


@dataclass
class Example:
    """One place on the chart where a concept shows clearly."""

    lat: float
    lon: float
    value: float
    area_km2: float
    mask: np.ndarray
    sentence: str = ""
    elsewhere: str = ""


@dataclass
class Panel:
    spec: Spec
    result: Diagnostic
    height: np.ndarray
    temperature: Optional[np.ndarray]
    examples: List[Example] = field(default_factory=list)


@dataclass
class Surface:
    """Surface map: pressure, thickness and recent precipitation."""

    mslp: np.ndarray  # hPa
    thickness: np.ndarray  # dam
    precipitation: Optional[np.ndarray]  # mm
    hours: int  # length of the precipitation period
    centers: List[Tuple[str, float, float, float]]  # "H" or "L", lat, lon, hPa


@dataclass
class Ground:
    """What people meet, over the whole map."""

    temperature: np.ndarray  # 2 m, degrees Celsius
    snow: Optional[np.ndarray] = None  # mm as liquid, over the same hours as the surface map's precipitation
    ice: Optional[np.ndarray] = None  # freezing rain and sleet, mm


@dataclass
class Explanation:
    model: str
    cycle: datetime
    lead_time: int
    region: dict  # where examples are looked for, and what a map shows
    grid: SphereGrid
    panels: List[Panel]
    surface: Optional[Surface] = None
    columns: Optional[Columns] = None  # low-level profiles, for wind mixing
    mixed: Optional[Mixed] = None
    mixing_examples: List[Example] = field(default_factory=list)
    storms: Optional[Storms] = None  # ingredients for severe thunderstorms
    severe_examples: List[Example] = field(default_factory=list)
    ground: Optional[Ground] = None
    coarse_levels: bool = False

    @property
    def valid_time(self) -> datetime:
        return self.cycle + timedelta(hours=self.lead_time)


def find_examples(
    grid: SphereGrid,
    values: np.ndarray,
    inside: np.ndarray,
    floor: float,
    count: int = 2,
    min_separation_km: float = 500.0,
    fraction: float = 0.5,
) -> List[Example]:
    """Outline the strongest coherent positive areas.

    Each area is the connected region above a fraction (half, unless given) of
    its own peak, so a weaker system is judged against itself. Areas smaller than a circle 100 km across
    are ignored as noise.
    """
    field_in = np.where(inside & np.isfinite(values), values, -np.inf)
    row_area = (EARTH_RADIUS_M / 1e3) ** 2 * abs(grid.dphi * grid.dlam) * grid.cos
    cell_area = np.broadcast_to(row_area, values.shape)
    available = field_in.copy()
    LAT, LON = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    found: List[Example] = []
    for _ in range(50):
        if len(found) == count:
            break
        i, j = np.unravel_index(np.argmax(available), available.shape)
        peak = available[i, j]
        if not peak >= floor:
            break
        regions, _n = label(field_in >= peak * fraction)
        mask = regions == regions[i, j]
        available[mask] = -np.inf
        near = any(
            _distance_km(grid.lat[i], grid.lon[j], e.lat, e.lon) < min_separation_km for e in found
        )
        overlaps = any((mask & e.mask).any() for e in found)
        area = float(cell_area[mask].sum())
        if near or overlaps or area < np.pi * 50**2:
            continue
        found.append(Example(float(LAT[i, j]), float(LON[i, j]), float(peak), area, mask))
    return found


def _distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_M / 1e3 * np.arcsin(np.sqrt(h))


def format_place(lat: float, lon: float) -> str:
    return f"{abs(lat):.1f}°{'N' if lat >= 0 else 'S'} {abs(lon):.1f}°{'E' if lon >= 0 else 'W'}"


def _mean(values: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> float:
    ok = mask & np.isfinite(values)
    return float((values[ok] * weights[ok]).sum() / weights[ok].sum()) if ok.any() else np.nan


def _describe(example: Example, panel: Panel, panels: List[Panel], weights: np.ndarray) -> None:
    """Word what the numbers inside the outline support, and nothing more."""
    spec = panel.spec
    # A place where air is made to sink is described by what makes it sink.
    sign = 1 if example.value > 0 else -1
    example.sentence = f"Peak {spec.peak if sign > 0 else spec.phrases[1]} is {abs(example.value):.1f} {spec.units}."
    if panel.result.terms:
        total = sign * _mean(panel.result.total, example.mask, weights)
        ranked = sorted(
            ((sign * _mean(t, example.mask, weights), n) for n, t in panel.result.terms.items()), reverse=True
        )
        (_, lead), (second, other) = ranked
        if second < 0:
            example.sentence += (
                f" The {lead.lower()} part supplies it; the {other.lower()} part cancels "
                f"{-second / (total - second):.0%} of that."
            )
        else:
            example.sentence += f" The {lead.lower()} part supplies {1 - second / total:.0%} of it."

    parts = []
    for p in panels:
        # Q-vectors are the same forcing in another form, so they are not a second opinion.
        if p is panel or {p.spec.key, spec.key} == {"ascent", "q_vector"} or (p.spec.key == "q_vector" and spec.key != "ascent"):
            continue
        value = _mean(p.result.total, example.mask, weights) * p.spec.scale
        # Below a quarter of the "worth pointing at" level counts as neither.
        if not np.isfinite(value) or abs(value) < p.spec.floor / 4:
            continue
        parts.append(f"{p.spec.phrases[0 if value > 0 else 1]} ({value:+.1f} {p.spec.units})")
    example.elsewhere = "; ".join(parts)


def explain_fields(
    fields: Mapping[Tuple[str, Optional[int]], np.ndarray],
    lat: np.ndarray,
    lon: np.ndarray,
    region: dict,
    model: str,
    cycle: datetime,
    lead_time: int,
    precipitation_hours: int = 0,
) -> Explanation:
    """Compute all diagnostics and find their clearest examples.

    Args:
        fields: Arrays keyed as in ``FIELDS``, in m, m/s, K and Pa. The keys in
            ``SURFACE_FIELDS`` add the surface map.
        lat, lon: Uniform 1-D axes in degrees.
        region: Entry from ``REGIONS``.
    """
    grid = SphereGrid(lat, lon)
    surface_hpa = np.asarray(fields[("pressure", None)]) / 100.0

    panels = []
    for spec in SPECS:
        smooth = {key: grid.smooth(fields[key], spec.smoothing_km) for key in spec.needs + (("height", spec.level),)}
        # Below ground the model extrapolates, and derivatives next to it are
        # contaminated by the smoothing, so the mask is widened to match.
        reach = max(1, round(spec.smoothing_km / (np.degrees(abs(grid.dphi)) * 111.2)))
        lowest = minimum_filter(surface_hpa, size=2 * reach + 1, mode="nearest")
        result = spec.compute(grid, smooth, lowest)
        ground = lowest < spec.level
        for array in (result.total, *result.terms.values()):
            array[ground] = np.nan
        panels.append(Panel(spec, result, smooth["height", spec.level], smooth.get(("temperature", spec.level))))

    surface = _surface(grid, fields, precipitation_hours) if ("mslp", None) in fields else None
    explanation = Explanation(model, cycle, lead_time, region, grid, panels, surface)
    mark(explanation, region)
    return explanation


def inside_region(grid: SphereGrid, region: dict) -> np.ndarray:
    """Grid points in a region: its extent, or its circle if it has one."""
    LAT, LON = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    if "circle" in region:
        lat, lon, km = region["circle"]
        return _distance_km(LAT, LON, lat, lon) <= km
    west, east, south, north = region["extent"]
    return (LON > west) & (LON < east) & (LAT > south) & (LAT < north)


def mark(explanation: Explanation, region: dict, only: Optional[str] = None) -> None:
    """Find and describe the clearest examples inside a region, on every map or only one."""
    grid, panels = explanation.grid, explanation.panels
    explanation.region = region
    inside = inside_region(grid, region)
    weights = np.broadcast_to(grid.cos, inside.shape)
    for panel in panels:
        if only not in (None, panel.spec.key):
            continue
        values = panel.result.total * panel.spec.scale
        panel.examples = find_examples(grid, values, inside, panel.spec.floor)
        if panel.spec.both:
            for e in find_examples(grid, -values, inside, panel.spec.floor, count=1):
                e.value = -e.value
                panel.examples.append(e)
        for example in panel.examples:
            _describe(example, panel, panels, weights)
    if explanation.surface is not None and only in (None, "surface"):
        explanation.surface.centers = _centers(grid, explanation.surface.mslp, inside)
    if explanation.mixed is not None and only in (None, "mixing"):
        explanation.mixing_examples = _mixing_examples(explanation, inside)
    if explanation.storms is not None and only in (None, "severe"):
        explanation.severe_examples = _severe_examples(explanation, inside)


def place_region(lat: float, lon: float, km: float) -> dict:
    """A region centered on a place, reaching ``km`` from it."""
    tall = km / 111.2
    wide = tall / np.cos(np.radians(lat))
    return {
        "name": "Around a place", "extent": [lon - wide, lon + wide, lat - tall, lat + tall], "circle": (lat, lon, km),
        "projection_params": {"central_longitude": lon, "standard_parallels": (lat - 0.6 * tall, lat + 0.6 * tall)},
    }


def _centers(grid: SphereGrid, mslp: np.ndarray, inside: np.ndarray) -> List[Tuple[str, float, float, float]]:
    centers: List[Tuple[str, float, float, float]] = []
    for letter, sign in (("L", 1), ("H", -1)):
        found = [(float(mslp[i, j]), i, j)
                 for i, j in find_closed_minima(sign * mslp, grid.lat, grid.lon, 2.0) if inside[i, j]]
        # Strongest first; weaker centers within 400 km belong to the same system.
        kept: List[Tuple[str, float, float, float]] = []
        for value, i, j in sorted(found, key=lambda c: sign * c[0]):
            lat, lon = float(grid.lat[i]), float(grid.lon[j])
            if all(_distance_km(lat, lon, k[1], k[2]) > 400 for k in kept):
                kept.append((letter, lat, lon, value))
        centers += kept[:3]
    return centers


def _surface(grid: SphereGrid, fields, hours: int) -> Surface:
    mslp = grid.smooth(fields[("mslp", None)], 50)
    thickness = grid.smooth(fields[("height", 500)] - fields[("height", 1000)], 50) / 10
    return Surface(mslp, thickness, fields.get(("precipitation", None)), hours, [])


def add_mixing(explanation: Explanation, columns: Columns, coarse_levels: bool = False) -> None:
    """Add the wind mixing map and the profiles behind it."""
    explanation.columns, explanation.mixed, explanation.coarse_levels = columns, mix(columns), coarse_levels
    explanation.mixing_examples = _mixing_examples(explanation, inside_region(explanation.grid, explanation.region))


def _mixing_examples(explanation: Explanation, inside: np.ndarray) -> List[Example]:
    grid, mixed, columns = explanation.grid, explanation.mixed, explanation.columns
    examples = find_examples(grid, mixed.wind * KNOTS, inside, 35, fraction=MIXING_FRACTION)
    for e in examples:
        i, j = np.argmin(np.abs(grid.lat - e.lat)), np.argmin(np.abs(grid.lon - e.lon))
        e.sentence = describe_mixing(*(float(getattr(mixed, n)[i, j]) for n in ("wind", "jet")))
        if columns.gust is not None and np.isfinite(columns.gust[i, j]):
            e.sentence += f" The model’s own gust is {columns.gust[i, j] * KNOTS:.0f} kt."
    return examples


def _severe_examples(explanation: Explanation, inside: np.ndarray) -> List[Example]:
    """Where instability and shear overlap most, and what lifts the air there."""
    grid, storms, surface = explanation.grid, explanation.storms, explanation.surface
    ready = np.where(storms.cape >= SOME_CAPE, storms.potential, np.nan)
    weights = np.broadcast_to(grid.cos, inside.shape)
    examples = find_examples(grid, ready, inside, SOME_POTENTIAL)
    for e in examples:
        i, j = np.argmin(np.abs(grid.lat - e.lat)), np.argmin(np.abs(grid.lon - e.lon))
        wet = None
        if surface is not None and surface.precipitation is not None:
            wet = bool(np.nanmax(np.where(e.mask, surface.precipitation, 0)) >= 1)
        e.sentence = " ".join(describe_storms(
            float(storms.cape[i, j]), float(storms.shear[i, j]) * KNOTS, float(storms.helicity[i, j]),
            None if storms.inhibition is None else float(storms.inhibition[i, j]), wet))
        parts = []
        for p in explanation.panels:
            if p.spec.key in ("ascent", "temperature_advection", "frontogenesis"):
                value = _mean(p.result.total, e.mask, weights) * p.spec.scale
                if np.isfinite(value) and abs(value) >= p.spec.floor / 4:
                    parts.append(f"{p.spec.phrases[0 if value > 0 else 1]} ({value:+.1f} {p.spec.units})")
        e.elsewhere = "; ".join(parts)
    return examples


def describe_mixing(wind, jet) -> str:
    wind, jet = wind * KNOTS, jet * KNOTS
    text = f"About {wind:.0f} kt could mix down"
    # The error was measured only with a fair amount of wind aloft.
    if jet >= TESTED_JET_KT:
        text += (f" (in 8 past storms, 8 of 10 observed peaks were between {OBSERVED_BELOW} kt "
                 f"below the estimate and {OBSERVED_ABOVE} kt above it)")
    return text + f". The strongest wind in the lowest 1500 m is {jet:.0f} kt."


def fetch_columns(downloader, model: str, crop: Callable) -> Optional[Columns]:
    """Profiles for the mixing map, or None if the model lacks a field."""
    levels = LEVELS[model]
    profile = {name: downloader.fetch_levels(name, levels) for name in ("height", "temperature", "q", "u", "v")}
    near = {name: downloader.fetch_near_surface(name) for name in ("temperature", "q", "u", "v", "gust", "cape")}
    near["pressure"] = downloader.fetch_field("pressure")
    if any(v is None for v in profile.values()) or any(near[k] is None for k in ("temperature", "q", "u", "v", "pressure")):
        logger.warning(f"{model} lacks a field needed for the wind mixing map")
        return None
    surface = {k: crop(v)[0] for k, v in near.items() if v is not None}
    if model == "ECMWF":  # gives the dew point rather than the humidity
        vapor = saturation_vapor_pressure(surface["q"])
        surface["q"] = 0.622 * vapor / (surface["pressure"] / 100 - 0.378 * vapor)
    (_, lat, lon) = crop(near["pressure"])
    return make_columns(lat, lon, levels, *(crop(profile[n])[0] for n in ("height", "temperature", "q", "u", "v")), surface)


def find_ground(time, levels) -> Ground:
    """Temperature, and how much of the precipitation is snow or ice, from one downloaded time."""
    from .below import FREEZING_KIND, SLEET_KIND, SNOW_KIND, examine, kinds, make_air

    kelvin, rain = np.asarray(time.near["temperature"], dtype=float), time.precipitation
    if rain is None:
        return Ground(kelvin - 273.15)
    snow, ice = np.zeros(kelvin.shape), np.zeros(kelvin.shape)
    wet = np.nan_to_num(rain) >= 0.1
    if wet.any():  # the profile is followed down only where something falls
        t, q = (np.stack([time.aloft[(n, p)][wet] for p in levels]) for n in ("temperature", "q"))
        humidity = relative_humidity(q, t, np.asarray(levels, dtype=float)[:, None])
        kind = kinds(examine(make_air(levels, t, humidity, time.near["pressure"][wet] / 100, kelvin[wet], time.near["q"][wet])))
        snow[wet], ice[wet] = np.where(kind == SNOW_KIND, rain[wet], 0), np.where((kind == FREEZING_KIND) | (kind == SLEET_KIND), rain[wet], 0)
    return Ground(kelvin - 273.15, snow, ice)


def explain_time(time, region: dict, model: str, cycle: datetime, lead_time: int) -> Explanation:
    """Explain one downloaded time (``data.fields.TimeFields``)."""
    fields = {key: time.aloft[key] for key in FIELDS + [("height", 1000)] if key[1] is not None}
    fields[("pressure", None)] = time.near["pressure"]
    fields[("mslp", None)] = time.near["mslp"]
    if time.precipitation is not None:
        fields[("precipitation", None)] = time.precipitation
    explanation = explain_fields(fields, time.lat, time.lon, region, model, cycle, lead_time, time.hours)

    levels, names = LEVELS[model], ("height", "temperature", "q", "u", "v")
    missing = [f"{n} {p}" for n in names for p in levels if (n, p) not in time.aloft]
    missing += [n for n in ("temperature", "q", "u", "v") if n not in time.near]
    if missing:
        logger.warning(f"No wind mixing map; {model} lacks {', '.join(missing)}")
        return explanation
    profile = (np.stack([time.aloft[(n, p)] for p in levels]) for n in names)
    add_mixing(explanation, make_columns(time.lat, time.lon, levels, *profile, time.near), model == "ECMWF")
    explanation.ground = find_ground(time, levels)
    explanation.storms = storms_from(time, explanation.columns, model)
    if explanation.storms is None:
        logger.warning(f"No severe thunderstorm map; {model} lacks instability or wind aloft")
    else:
        explanation.severe_examples = _severe_examples(explanation, inside_region(explanation.grid, region))
    return explanation


def create_explanation(
    model: str,
    forecast_cycle: datetime,
    lead_time: int,
    output_path,
    region: str = "CONUS",
    config=None,
) -> str:
    """Download the fields, explain them, and write one self-contained page.

    Returns:
        Path of the HTML file.
    """
    from .config import Config
    from .constants import REGIONS
    from .data.fields import fetch_time
    from .exceptions import InvalidParameterError
    from .viewer import write_page

    if region not in REGIONS:
        raise InvalidParameterError(f"Unknown region '{region}'. Available: {', '.join(REGIONS)}")
    time = fetch_time(model, forecast_cycle, lead_time, config or Config())
    explanation = explain_time(time, REGIONS[region], model, forecast_cycle, lead_time)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_page(explanation, path)
    logger.info(f"Explanation saved to {path}")
    return str(path)
