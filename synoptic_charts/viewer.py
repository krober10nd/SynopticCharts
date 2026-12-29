"""Describe an explanation's maps as data that ``map.js`` draws in the browser."""

import base64
import html
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation

from .explain import MIXING_FRACTION, Example, Explanation, Panel, format_place
from .frames import quantize
from .mixing import KNOTS, OBSERVED_ABOVE, OBSERVED_BELOW, TESTED_JET_KT, pack_columns
from .reminders import REMINDERS
from .severe import CAPPED, SOME_CAPE

logger = logging.getLogger("synoptic_charts.viewer")

# From the negative end to the positive one, gray in between.
DIVERGING = ["#104281", "#3987e5", "#b7d3f6", "#f0efec", "#f6c1c1", "#e34948", "#8f1f1f"]
# Rising air is green and sinking air brown, as on many vertical motion charts; warm and cold keep red
# and blue. The green leans to teal, so that it can be told from brown by people who are color-blind.
VERTICAL = ["#5a3408", "#a4671f", "#e0c48f", "#f0efec", "#a9dccf", "#2c9a83", "#00534a"]
VORTICITY = ["#9a4b05", "#ea9a3e", "#fbdcb0", "#f0efec", "#d3cfe8", "#8d80bf", "#48207a"]
GRADIENT = ["#37474f", "#84969e", "#cdd6da", "#f0efec", "#f0c4da", "#cc4a8e", "#760e49"]
PALETTES = {"ascent": VERTICAL, "q_vector": VERTICAL, "waves": VORTICITY, "frontogenesis": GRADIENT}
BINS = 20
SEQUENTIAL = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
FLAKES = ["#dcd7f3", "#a99bdf", "#7565c4", "#4a3a9c", "#2a1c6b"]
GLAZE = ["#f7cfe3", "#ec8fbb", "#d1498f", "#961f62", "#560b36"]
WARMTH = ["#3b1a78", "#2a5fc4", "#6fb1ee", "#d3e9fb", "#fdf3cf", "#f6c453", "#e2702c", "#a3190f", "#4f0710"]
STORM = ["#fbe7b0", "#f6c453", "#e8853b", "#c22a2a", "#6d1247"]


def shades(stops: List[str], count: int) -> List[str]:
    """Evenly spaced colors along a ramp, ends included."""
    rgb = np.array([[int(s[k : k + 2], 16) for k in (1, 3, 5)] for s in stops], dtype=float)
    at = np.linspace(0, len(stops) - 1, count)
    mixed = np.stack([np.interp(at, np.arange(len(stops)), rgb[:, c]) for c in range(3)], axis=1)
    return ["#%02x%02x%02x" % tuple(int(round(v)) for v in row) for row in mixed]


class LambertMap:
    """Lambert conformal conic map of a region, with unit-square coordinates."""

    def __init__(self, region: dict):
        p = region["projection_params"]
        p1, p2 = np.radians(p["standard_parallels"])
        self.lon0 = p["central_longitude"]
        self.n = np.log(np.cos(p1) / np.cos(p2)) / np.log(
            np.tan(np.pi / 4 + p2 / 2) / np.tan(np.pi / 4 + p1 / 2)
        )
        self.f = np.cos(p1) * np.tan(np.pi / 4 + p1 / 2) ** self.n / self.n
        west, east, south, north = region["extent"]
        lon, lat = np.linspace(west, east, 201), np.linspace(south, north, 201)
        x, y = self._project(
            np.concatenate([lat * 0 + south, lat * 0 + north, lat, lat]),
            np.concatenate([lon, lon, lon * 0 + west, lon * 0 + east]),
        )
        self.x0, self.y0 = x.min(), y.min()
        self.width, self.height = np.ptp(x), np.ptp(y)
        self.aspect = self.width / self.height

    def _project(self, lat, lon):
        rho = self.f / np.tan(np.pi / 4 + np.radians(np.asarray(lat)) / 2) ** self.n
        angle = self.n * np.radians(np.asarray(lon) - self.lon0)
        return rho * np.sin(angle), -rho * np.cos(angle)

    def forward(self, lat, lon):
        """Latitude and longitude to (x, y) in 0..1, y up."""
        x, y = self._project(lat, lon)
        return (x - self.x0) / self.width, (y - self.y0) / self.height

    def inverse(self, x, y):
        px = np.asarray(x) * self.width + self.x0
        py = np.asarray(y) * self.height + self.y0
        rho = np.hypot(px, py)
        lat = np.degrees(2 * np.arctan((self.f / rho) ** (1 / self.n)) - np.pi / 2)
        return lat, self.lon0 + np.degrees(np.arctan2(px, -py) / self.n)


@dataclass
class Lines:
    """One set of contour lines."""

    field: str
    step: float
    color: str
    width: float
    dashed: bool = False
    bold: Optional[float] = None


class Sheet:
    """The part of the grid that a region's map can show."""

    def __init__(self, explanation: Explanation, view: LambertMap):
        grid = explanation.grid
        edge = np.linspace(0, 1, 41)
        lat, lon = view.inverse(np.concatenate([edge, edge, edge * 0, edge * 0 + 1]),
                                np.concatenate([edge * 0, edge * 0 + 1, edge, edge]))
        self.order = slice(None, None, 1 if grid.lat[1] > grid.lat[0] else -1)
        ascending = grid.lat[self.order]
        i = np.flatnonzero((ascending > lat.min() - 1) & (ascending < lat.max() + 1))
        j = np.flatnonzero((grid.lon > lon.min() - 1) & (grid.lon < lon.max() + 1))
        self.i, self.j = slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1)
        self.lat, self.lon = ascending[self.i], grid.lon[self.j]
        self.grid = {"south": float(self.lat[0]), "west": float(self.lon[0]), "rows": self.lat.size,
                     "columns": self.lon.size, "step": [float(self.lat[1] - self.lat[0]), float(self.lon[1] - self.lon[0])]}

    def cut(self, values) -> np.ndarray:
        return np.asarray(values)[self.order][self.i, self.j]

    def pack(self, values) -> dict:
        whole, scale, offset = quantize(self.cut(values))
        return {"data": base64.b64encode(whole.tobytes()).decode(), "scale": scale, "offset": offset}


def _outline(explanation: Explanation, values, example: Example, fraction: float) -> list:
    """Lines around an example, as lists of longitude and latitude in turn."""
    import contourpy

    grid = explanation.grid
    # Keep one cell beyond the area so its edge is interpolated, not stepped.
    nearby = binary_dilation(example.mask, structure=np.ones((3, 3)))
    held = np.where(nearby, np.nan_to_num(values), 0.0)
    lines = contourpy.contour_generator(grid.lon, grid.lat, held).lines(example.value * fraction)
    return [[round(float(v), 3) for v in line.ravel()] for line in lines]


def _card(key: str) -> dict:
    card = REMINDERS[key]
    return {"Shows": card.shows, "Equation": card.equation, "Look for": card.look_for, "Careful": card.careful}


def _example(e: Example, number: int, **more) -> dict:
    place = format_place(e.lat, e.lon)
    return {"lat": e.lat, "lon": e.lon, "label": str(number), "place": place, "name": f"Near {place}",
            "sentence": e.sentence, "elsewhere": e.elsewhere, **more}


def _panel(sheet: Sheet, title: str, fields: Dict[str, np.ndarray], views: List[dict], lines: List[Lines], **more) -> dict:
    return {"title": title, "grid": sheet.grid, "fields": {k: sheet.pack(v) for k, v in fields.items()},
            "views": views, "lines": [vars(line) for line in lines], **more}


def _surface_panel(explanation: Explanation, sheet: Sheet) -> dict:
    surface = explanation.surface
    rain = surface.precipitation
    names = {"L": "Low", "H": "High"}
    levels = [0.25, 1, 2.5, 5, 10, 15, 25, 40]
    period = (f"Color: precipitation over the last {surface.hours} hours. " if surface.hours
              else "No precipitation field at this time. ")
    fields = {"rain": np.zeros(surface.mslp.shape) if rain is None else rain, "mslp": surface.mslp, "thickness": surface.thickness}
    views, ground = [{"name": "Precipitation", "field": "rain"}], explanation.ground
    if ground is not None:
        for name, field, stops in (("Snow", "snow", FLAKES), ("Freezing rain and sleet", "ice", GLAZE)):
            if getattr(ground, field) is not None:
                fields[field] = getattr(ground, field)
                views.append({"name": name, "field": field, **_scale([0.1, 0.25, 0.5, 1, 2.5, 5, 10, 15], "mm as liquid", stops)})
        fields["temperature"] = ground.temperature
        # Freezing falls between two colors, and the ends leave room for the extremes of the lower 48.
        degrees = [float(v) for v in range(-30, 46, 5)]
        colors = shades(WARMTH[:4], 7) + shades(WARMTH[4:], len(degrees) + 1 - 7)
        views.append({"name": "Temperature", "field": "temperature", "units": "°C at 2 m", "levels": degrees, "colors": colors, "low": "−30", "high": "45"})
    return _panel(
        sheet, "Surface", fields, views,
        [Lines("thickness", 6, "#b3361d", 0.9, dashed=True, bold=540), Lines("mslp", 4, "#0b0b0b", 1.2)],
        units="mm", low="0.25", high="40", levels=levels, colors=["#f5f4f0"] + shades(SEQUENTIAL, len(levels)),
        caption=period + ("Snow and ice are the part of it that lands as such, by the wet-bulb profile. " if len(views) > 2 else "") + "Solid lines: sea-level pressure (hPa). Dashed: 1000-500 mb thickness (dam), 540 in bold.",
        empty="No closed centers on this chart",
        examples=[{"lat": lat, "lon": lon, "label": letter, "place": format_place(lat, lon),
                   "name": f"{names[letter]}, {pressure:.0f} hPa", "sentence": "", "elsewhere": "", "outline": []}
                  for letter, lat, lon, pressure in surface.centers],
        cue=REMINDERS["surface"].cue, reminder=_card("surface"),
    )


def _mixing_panel(explanation: Explanation, sheet: Sheet) -> dict:
    mixed, columns = explanation.mixed, explanation.columns
    fields = {"Mixed down": mixed.wind, "Strongest aloft": mixed.jet}
    if columns.gust is not None:
        fields["Model gust"] = columns.gust
    fields = {name: np.asarray(values) * KNOTS for name, values in fields.items()}
    views, lines = [{"name": name, "field": name} for name in fields], []
    if explanation.surface:
        fields["mslp"], lines = explanation.surface.mslp, [Lines("mslp", 4, "#0b0b0b", 1.0)]
    levels = [float(v) for v in range(20, 81, 5)]
    return _panel(
        sheet, "Wind mixing", fields, views, lines,
        units="kt", low="20", high="80", levels=levels, colors=["#f5f4f0"] + shades(SEQUENTIAL, len(levels)),
        caption="Color: wind that could mix down, the strongest wind in the lowest 1500 m, "
                "or the model’s own gust. Lines: sea-level pressure (hPa). Outlines: most wind mixed down.",
        empty="Less than 35 kt mixes down anywhere on this chart",
        examples=[_example(e, n, outline=_outline(explanation, mixed.wind * KNOTS, e, MIXING_FRACTION))
                  for n, e in enumerate(explanation.mixing_examples, 1)],
        cue=REMINDERS["mixing"].cue, reminder=_card("mixing"),
    )


def _scale(levels: List[float], units: str, colors: List[str] = SEQUENTIAL) -> dict:
    """Colors for one view of a map whose views are measured in different units."""
    levels = [float(v) for v in levels]
    return {"units": units, "levels": levels, "colors": ["#f5f4f0"] + shades(colors, len(levels)), "low": f"{levels[0]:g}", "high": f"{levels[-1]:g}"}


def _severe_panel(explanation: Explanation, sheet: Sheet) -> dict:
    storms = explanation.storms
    # Shear and turning matter only to a storm that can form, so they are drawn everywhere but marked only there.
    fields = {"Instability with shear": storms.potential, "Instability": storms.cape, "Shear to 6 km": storms.shear * KNOTS,
              "Shear to 1 km": storms.low_shear * KNOTS, "Helicity to 3 km": storms.helicity, "Helicity to 1 km": storms.low_helicity}
    scales = {"Instability with shear": _scale([300, 500, 700, 900, 1100, 1300, 1600, 2000], "m² s⁻²", STORM),
              "Instability": _scale([100, 250, 500, 1000, 1500, 2000, 3000, 4000], "J/kg", STORM),
              "Shear to 6 km": _scale(range(20, 81, 10), "kt"), "Shear to 1 km": _scale(range(10, 51, 5), "kt"),
              "Helicity to 3 km": _scale([50, 100, 150, 200, 300, 400, 500, 700], "m² s⁻²"),
              "Helicity to 1 km": _scale([50, 100, 150, 200, 300, 400, 500], "m² s⁻²")}
    if storms.inhibition is not None:
        fields["Inhibition"], scales["Inhibition"] = storms.inhibition, _scale([10, 25, 50, 75, 100, 150, 200, 300], "J/kg", GRADIENT[3:])
    views = [{"name": name, "field": name, **scales[name]} for name in fields]
    fields["east"], fields["north"] = storms.east * KNOTS, storms.north * KNOTS
    length = np.hypot(sheet.cut(fields["east"]), sheet.cut(fields["north"]))
    longest = float(np.nanpercentile(length, 98)) if np.isfinite(length).any() else 0
    views[0]["vectors"] = views[2]["vectors"] = longest
    lines = []
    if explanation.surface:
        fields["mslp"], lines = explanation.surface.mslp, [Lines("mslp", 4, "#0b0b0b", 1.0)]
    first = {k: views[0][k] for k in ("units", "levels", "colors", "low", "high")}
    return _panel(
        sheet, "Severe thunderstorms", fields, views, lines, **first,
        caption="Color, first view: √(2 × instability) × shear, high only where both are. Instability is the convective available potential "
                "energy of the most unstable air in the lowest 180 mb. Arrows: change of wind from the ground to 6 km. Lines: sea-level pressure (hPa). "
                "Helicity is relative to a storm moving to the right of the mean wind."
                + (f" Inhibition above {CAPPED:.0f} J/kg often keeps storms from forming." if storms.inhibition is not None else " This model gives no inhibition.")
                + " These are ingredients. How often they lead to severe storms has not been scored yet.",
        empty="Instability and shear do not overlap enough anywhere on this chart",
        examples=[_example(e, n, outline=_outline(explanation, np.where(storms.cape >= SOME_CAPE, storms.potential, 0), e, 0.5),
                           ask=f"What drives the uncertainty in severe thunderstorm potential at {abs(e.lat):.1f}N {abs(e.lon):.1f}W at {explanation.lead_time} hours?"
                           if e.lat > 0 > e.lon and explanation.lead_time else "")
                  for n, e in enumerate(explanation.severe_examples, 1)],
        cue=REMINDERS["severe"].cue, reminder=_card("severe"),
    )


def _direction(spec, example: Example) -> dict:
    """Arrows in place of numbers where air is made to rise or sink."""
    if not spec.both:
        return {}
    return {"label": "▲", "name": "Rising air"} if example.value > 0 else {"label": "▼", "name": "Sinking air"}


def _diagnostic_panel(explanation: Explanation, panel: Panel, sheet: Sheet) -> dict:
    spec, result, lead = panel.spec, panel.result, explanation.lead_time
    fields = {name: values * spec.scale for name, values in {"Total": result.total, **result.terms}.items()}
    views = [{"name": name, "field": name} for name in fields]
    fields["height"] = panel.height / 10
    lines = [Lines("height", 6 if spec.level == 500 else 3, "#0b0b0b", 1.1)]
    if panel.temperature is not None:
        fields["temperature"] = panel.temperature - 273.15
        lines.insert(0, Lines("temperature", 3, "#b3361d", 0.8, dashed=True))
    if spec.key == "waves":
        grid = explanation.grid
        fields["vorticity"] = (grid.vorticity(*grid.geostrophic_wind(panel.height)) + grid.coriolis) * 1e5
        lines.insert(0, Lines("vorticity", 4, "#48207a", 0.8, dashed=True))
    if result.vector is not None:
        east, north = result.vector
        fields["east"], fields["north"] = (np.where(np.isfinite(result.total), v, np.nan) for v in (east, north))
        length = np.hypot(*(sheet.cut(fields[k]) for k in ("east", "north")))
        views[0]["vectors"] = float(np.nanpercentile(length, 98)) if np.isfinite(length).any() else 0
    return _panel(
        sheet, spec.title, fields, views, lines,
        units=spec.units, low=f"{'▼ ' if spec.both else ''}{spec.negative} −{spec.limit}",
        high=f"+{spec.limit} {spec.positive}{' ▲' if spec.both else ''}",
        levels=[float(v) for v in np.linspace(-spec.limit, spec.limit, BINS + 1)], colors=shades(PALETTES.get(spec.key, DIVERGING), BINS + 2),
        caption=f"Solid lines: {spec.level} mb height (dam). "
                + ("Dashed: temperature (°C). " if panel.temperature is not None else "")
                + ("Dashed: absolute vorticity (× 10⁻⁵ s⁻¹). " if spec.key == "waves" else "")
                + ("Arrows: Q-vectors. " if result.vector is not None else "")
                + ("Color: 850 to 500 mb layer, or 700 to 500 mb over high ground. " if spec.both else "")
                + f"Gray: below ground. Smoothed over about {spec.smoothing_km} km.",
        empty="No clear example on this chart",
        examples=[_example(e, n, outline=_outline(explanation, result.total * spec.scale, e, 0.5), **_direction(spec, e),
                           ask=f"What drives the uncertainty in {spec.ask} at {abs(e.lat):.1f}N {abs(e.lon):.1f}W "
                               f"at {lead} hours?" if e.lat > 0 > e.lon and lead else "")
                  for n, e in enumerate(panel.examples, 1)],
        cue=REMINDERS[spec.key].cue, reminder=_card(spec.key),
    )


def panel_keys(explanation: Explanation) -> List[str]:
    keys = ["surface"] if explanation.surface else []
    return keys + (["mixing"] if explanation.mixed is not None else []) + (["severe"] if explanation.storms is not None else []) + [p.spec.key for p in explanation.panels]


def describe_panel(explanation: Explanation, key: str, view: LambertMap) -> dict:
    """Everything the browser needs to draw and explain one map."""
    sheet = Sheet(explanation, view)
    if key == "surface":
        return _surface_panel(explanation, sheet)
    if key == "mixing":
        return _mixing_panel(explanation, sheet)
    if key == "severe":
        return _severe_panel(explanation, sheet)
    return _diagnostic_panel(explanation, next(p for p in explanation.panels if p.spec.key == key), sheet)


def projection(view: LambertMap) -> dict:
    return {k: float(getattr(view, k)) for k in ("n", "f", "lon0", "x0", "y0", "width", "height")}


def render_viewer(page: Optional[dict] = None, title: str = "Maps") -> str:
    """The viewer page: with one time inside it, or empty for the app to fill."""
    here = Path(__file__).parent
    read = lambda name: (here / name).read_text(encoding="utf-8")  # noqa: E731
    return Template(read("viewer.html")).substitute(
        title=html.escape(title), mapjs=read("map.js"), profilejs=read("profile.js"),
        band=json.dumps([OBSERVED_BELOW, OBSERVED_ABOVE, TESTED_JET_KT]),
        # "</" would end the script element early.
        page=json.dumps(page, ensure_ascii=False).replace("</", "<\\/"),
    )


def load_cities() -> list:
    """Cities to label, as [name, latitude, longitude, rank]; 0 is the most prominent."""
    return json.loads((Path(__file__).parent / "places" / "cities.json").read_text(encoding="utf-8"))


def write_page(explanation: Explanation, path: Path) -> None:
    """Write one time as a self-contained page."""
    from . import base, theory

    view = LambertMap(explanation.region)
    profiles = None
    if explanation.columns is not None:
        profiles = pack_columns(explanation.columns, explanation.region, explanation.coarse_levels)
    west, east, south, north = explanation.region["extent"]
    keys = panel_keys(explanation)
    page = {
        "times": f"Valid {explanation.valid_time:%a %d %b %Y %H} UTC, from the {explanation.cycle:%d %b %H} UTC run",
        "panels": {key: describe_panel(explanation, key, view) for key in keys},
        "theory": {key: theory.page(key, alone=True) for key in keys if key in theory.keys()},
        "projection": projection(view), "profiles": profiles,
        "base": {name: base.crop(name, explanation.region["extent"]) for name in base.NAMES},
        "cities": [c for c in load_cities() if west - 3 < c[2] < east + 3 and south - 3 < c[1] < north + 3],
    }
    text = render_viewer(page, f"{explanation.model} {explanation.lead_time}-hour forecast")
    Path(path).write_text(text, encoding="utf-8")
