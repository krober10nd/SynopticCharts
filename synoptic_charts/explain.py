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
    frontogenesis,
    q_vector_forcing,
    temperature_advection,
    vorticity_advection,
)
from .dynamics.sphere import EARTH_RADIUS_M
from .mixing import KNOTS, LEVELS, OBSERVED_ABOVE, OBSERVED_BELOW, TESTED_JET_KT, Columns, Mixed, make_columns, mix, saturation_vapor_pressure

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
    level: int
    smoothing_km: float
    units: str
    scale: float
    limit: float  # color limit, display units
    floor: float  # weakest peak worth pointing at, display units
    positive: str
    negative: str
    peak: str
    ask: str  # the ensemble variable closest to this diagnostic
    compute: Callable[..., Diagnostic]


SPECS = [
    Spec("vorticity_advection", "Vorticity advection", 500, 100, "× 10⁻⁹ s⁻²", 1e9, 10, 1.5,
         "cyclonic", "anticyclonic", "cyclonic advection", "500 mb height",
         lambda g, f: vorticity_advection(g, f["u"], f["v"])),
    Spec("temperature_advection", "Temperature advection", 850, 75, "K per 6 h", 21600, 12, 2,
         "warming", "cooling", "warm advection", "850 mb temperature",
         lambda g, f: temperature_advection(g, f["u"], f["v"], f["temperature"])),
    Spec("q_vector", "Q-vector forcing", 700, 150, "× 10⁻¹⁸ m kg⁻¹ s⁻¹", 1e18, 25, 4,
         "ascent", "descent", "forcing for ascent", "sea-level pressure",
         lambda g, f: q_vector_forcing(g, f["height"], f["temperature"], 700)),
    Spec("frontogenesis", "Frontogenesis", 850, 50, "K per 100 km per 3 h", 1.08e9, 3, 1,
         "tightening", "weakening", "frontogenesis", "850 mb temperature",
         lambda g, f: frontogenesis(g, f["u"], f["v"], f["temperature"], 850)),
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
class Explanation:
    model: str
    cycle: datetime
    lead_time: int
    region: dict
    grid: SphereGrid
    panels: List[Panel]
    surface: Optional[Surface] = None
    columns: Optional[Columns] = None  # low-level profiles, for wind mixing
    mixed: Optional[Mixed] = None
    mixing_examples: List[Example] = field(default_factory=list)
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


def _distance_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return float(2 * EARTH_RADIUS_M / 1e3 * np.arcsin(np.sqrt(h)))


def format_place(lat: float, lon: float) -> str:
    return f"{abs(lat):.1f}°{'N' if lat >= 0 else 'S'} {abs(lon):.1f}°{'E' if lon >= 0 else 'W'}"


def _mean(values: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> float:
    ok = mask & np.isfinite(values)
    return float((values[ok] * weights[ok]).sum() / weights[ok].sum()) if ok.any() else np.nan


def _describe(example: Example, panel: Panel, panels: List[Panel], weights: np.ndarray) -> None:
    """Word what the numbers inside the outline support, and nothing more."""
    spec = panel.spec
    example.sentence = f"Peak {spec.peak} is {example.value:.1f} {spec.units}."
    if panel.result.terms:
        total = _mean(panel.result.total, example.mask, weights)
        ranked = sorted(
            ((_mean(t, example.mask, weights), n) for n, t in panel.result.terms.items()), reverse=True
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
        if p is panel:
            continue
        value = _mean(p.result.total, example.mask, weights) * p.spec.scale
        # Below a quarter of the "worth pointing at" level counts as neither.
        if not np.isfinite(value) or abs(value) < p.spec.floor / 4:
            continue
        word = p.spec.positive if value > 0 else p.spec.negative
        parts.append(f"{p.spec.title[0].lower() if p.spec.key != 'q_vector' else 'Q'}{p.spec.title[1:]} {word} ({value:+.1f} {p.spec.units})")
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
    weights = np.broadcast_to(grid.cos, (grid.lat.size, grid.lon.size))
    west, east, south, north = region["extent"]
    LAT, LON = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    inside = (LON > west) & (LON < east) & (LAT > south) & (LAT < north)
    surface_hpa = np.asarray(fields[("pressure", None)]) / 100.0

    panels = []
    for spec in SPECS:
        smooth: Dict[str, np.ndarray] = {
            name: grid.smooth(values, spec.smoothing_km)
            for (name, level), values in fields.items()
            if level == spec.level
        }
        result = spec.compute(grid, smooth)
        # Below ground the model extrapolates, and derivatives next to it are
        # contaminated by the smoothing, so the mask is widened to match.
        reach = max(1, round(spec.smoothing_km / (np.degrees(abs(grid.dphi)) * 111.2)))
        lowest = minimum_filter(surface_hpa, size=2 * reach + 1, mode="nearest")
        ground = lowest < spec.level
        for array in (result.total, *result.terms.values()):
            array[ground] = np.nan
        panels.append(Panel(spec, result, smooth["height"], smooth.get("temperature"),
                            find_examples(grid, result.total * spec.scale, inside, spec.floor)))

    for panel in panels:
        for example in panel.examples:
            _describe(example, panel, panels, weights)
    surface = _surface(grid, fields, inside, precipitation_hours) if ("mslp", None) in fields else None
    return Explanation(model, cycle, lead_time, region, grid, panels, surface)


def _surface(grid: SphereGrid, fields, inside: np.ndarray, hours: int) -> Surface:
    mslp = grid.smooth(fields[("mslp", None)], 50)
    centers = []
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
    thickness = grid.smooth(fields[("height", 500)] - fields[("height", 1000)], 50) / 10
    return Surface(mslp, thickness, fields.get(("precipitation", None)), hours, centers)


def add_mixing(explanation: Explanation, columns: Columns, coarse_levels: bool = False) -> None:
    """Add the wind mixing map and the profiles behind it."""
    grid = explanation.grid
    mixed = mix(columns)
    west, east, south, north = explanation.region["extent"]
    LAT, LON = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    inside = (LON > west) & (LON < east) & (LAT > south) & (LAT < north)
    examples = find_examples(grid, mixed.wind * KNOTS, inside, 35, fraction=MIXING_FRACTION)
    for e in examples:
        i, j = np.argmin(np.abs(grid.lat - e.lat)), np.argmin(np.abs(grid.lon - e.lon))
        e.sentence = describe_mixing(*(float(getattr(mixed, n)[i, j]) for n in ("wind", "jet")))
        if columns.gust is not None and np.isfinite(columns.gust[i, j]):
            e.sentence += f" The model’s own gust is {columns.gust[i, j] * KNOTS:.0f} kt."
    explanation.columns, explanation.mixed = columns, mixed
    explanation.mixing_examples, explanation.coarse_levels = examples, coarse_levels


def describe_mixing(wind, jet) -> str:
    wind, jet = wind * KNOTS, jet * KNOTS
    text = f"About {wind:.0f} kt could mix down"
    # The error was measured only with a fair amount of wind aloft.
    if jet >= TESTED_JET_KT:
        text += (f" (in past storms, 8 of 10 observed peaks were between {OBSERVED_BELOW} kt "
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
    from .data import ModelDownloader
    from .exceptions import DataFetchError, InvalidParameterError
    from .viewer import write_page

    if region not in REGIONS:
        raise InvalidParameterError(f"Unknown region '{region}'. Available: {', '.join(REGIONS)}")
    downloader = ModelDownloader(model, forecast_cycle, config or Config(), lead_time)

    # Ten degrees of margin keeps edge differences and smoothing off the map.
    west, east, south, north = REGIONS[region]["extent"]
    margin = 10.0
    downloads = {key: downloader.fetch_field(*key) for key in FIELDS + [("height", 1000)]}
    mslp = downloader.fetch_mslp()
    downloads[("mslp", None)] = mslp[list(mslp.data_vars)[0]] if mslp is not None else None
    for (name, level), data in downloads.items():
        if data is None:
            raise DataFetchError(
                f"{model} {forecast_cycle:%d %b %H} UTC has no {name} at {level or 'the surface'} for "
                f"{lead_time} hours. The run may not be published yet."
            )
    hours = 0
    if lead_time > 0:
        step = downloader.fetch_precipitation_accumulation_increment()
        if step is not None:
            downloads[("precipitation", None)] = step["precip_step"]
            hours = lead_time - max(t for t in downloader.available_lead_times if t < lead_time)

    def crop(data):
        data = data.sortby("lat").sel(
            lat=slice(south - margin, north + margin), lon=slice(west - margin, east + margin)
        )
        return np.asarray(data.values, dtype=float), data["lat"].values, data["lon"].values

    fields, axes = {}, None
    for (name, level), data in downloads.items():
        fields[(name, level)], *found = crop(data)
        if axes is None:
            axes = found
        elif fields[(name, level)].shape != (axes[0].size, axes[1].size):
            raise DataFetchError(f"{model} {name} at {level} is on a different grid")
    explanation = explain_fields(
        fields, *axes, REGIONS[region], model, forecast_cycle, lead_time, hours
    )
    columns = fetch_columns(downloader, model, crop)
    if columns is not None:
        add_mixing(explanation, columns, coarse_levels=model == "ECMWF")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_page(explanation, path)
    logger.info(f"Explanation saved to {path}")
    return str(path)
