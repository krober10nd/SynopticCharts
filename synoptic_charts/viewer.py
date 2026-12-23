"""Write an explanation as one self-contained web page."""

import base64
import html
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Iterable, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.figure import Figure
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_dilation

from .explain import MIXING_FRACTION, Example, Explanation, Panel, format_place
from .mixing import KNOTS, OBSERVED_ABOVE, OBSERVED_BELOW, TESTED_JET_KT, pack_columns
from .reminders import REMINDERS

logger = logging.getLogger("synoptic_charts.viewer")

# Blue against, gray neutral, red for the named process.
DIVERGING = LinearSegmentedColormap.from_list(
    "forcing", ["#104281", "#3987e5", "#b7d3f6", "#f0efec", "#f6c1c1", "#e34948", "#8f1f1f"]
)
BINS = 20
PRECIPITATION = LinearSegmentedColormap.from_list(
    "precipitation", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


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


def natural_earth_lines(region: dict) -> List[Tuple[np.ndarray, float]]:
    """Coastlines and borders as (lon-lat points, line width), via Cartopy."""
    from cartopy.io import shapereader
    from shapely.geometry import box

    west, east, south, north = region["extent"]
    window = box(west - 8, south - 8, east + 8, north + 8)
    lines = []
    for category, name, width in (
        ("physical", "coastline", 0.9),
        ("cultural", "admin_0_boundary_lines_land", 0.9),
        ("cultural", "admin_1_states_provinces_lines", 0.45),
    ):
        path = shapereader.natural_earth(resolution="50m", category=category, name=name)
        for geometry in shapereader.Reader(path).geometries():
            clipped = geometry.intersection(window) if geometry is not None else None
            if clipped is None or clipped.is_empty:
                continue
            for part in getattr(clipped, "geoms", [clipped]):
                if part.geom_type == "LineString":
                    lines.append((np.asarray(part.coords), width))
    return lines


@dataclass
class Lines:
    """One set of contour lines."""

    values: np.ndarray
    step: float
    color: str
    width: float
    dashed: bool = False
    bold: Optional[float] = None


def _render(grid, view: LambertMap, values, levels, colors, extend, contours: List[Lines], coast,
            vectors=None, background="#d9d8d4") -> str:
    """Draw one map; the axes fill the image, so 0..1 maps to the picture."""
    LAT, LON = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    X, Y = view.forward(LAT, LON)
    # Fit the picture inside 10 by 8 inches whatever the region's shape.
    width = min(10.0, 8.0 * view.aspect)
    fig = Figure(figsize=(width, width / view.aspect), dpi=130)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor(background)  # shows where there is no data

    ax.contourf(X, Y, np.ma.masked_invalid(values), levels=levels, cmap=colors, extend=extend)
    for points, line_width in coast:
        lx, ly = view.forward(points[:, 1], points[:, 0])
        ax.plot(lx, ly, color="#52514e", lw=line_width, alpha=0.75)

    # Contour only what is on the map, so that labels fall on the map too.
    off_map = (X < -0.05) | (X > 1.05) | (Y < -0.05) | (Y > 1.05)
    for line in contours:
        shown = np.ma.masked_where(off_map, line.values)
        steps = np.arange(np.floor(shown.min() / line.step) * line.step, shown.max() + line.step, line.step)
        drawn = ax.contour(
            X, Y, shown, levels=steps, colors=line.color, linestyles="--" if line.dashed else "-",
            linewidths=[line.width * (2.2 if line.bold is not None and np.isclose(v, line.bold) else 1) for v in steps],
        )
        ax.clabel(drawn, fmt="%d", fontsize=8)

    if vectors is not None:
        qx, qy = vectors
        gx, gy = np.meshgrid(np.linspace(0.03, 0.97, 28), np.linspace(0.03, 0.97, round(28 / view.aspect)))
        lat, lon = view.inverse(gx, gy)
        order = np.argsort(grid.lat)

        def sample(a):
            a = np.where(np.isfinite(values), a, np.nan)
            return RegularGridInterpolator((grid.lat[order], grid.lon), a[order],
                                           bounds_error=False)((lat, lon))

        # Turn east and north components to the map's directions.
        turn = view.n * np.radians(lon - view.lon0)
        east, north = sample(qx), sample(qy)
        px = east * np.cos(turn) - north * np.sin(turn)
        py = east * np.sin(turn) + north * np.cos(turn)
        longest = np.nanpercentile(np.hypot(px, py), 98)
        ax.quiver(gx, gy, px, py, scale=longest * 22, width=0.0016, color="#0b0b0b", alpha=0.8)

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    return base64.b64encode(buffer.getvalue()).decode()


def _outline(explanation: Explanation, field, example: Example, fraction: float, view: LambertMap) -> str:
    """SVG path around an example, in a 1000-wide picture."""
    import contourpy

    grid = explanation.grid
    # Keep one cell beyond the area so its edge is interpolated, not stepped.
    nearby = binary_dilation(example.mask, structure=np.ones((3, 3)))
    values = np.where(nearby, np.nan_to_num(field), 0.0)
    lines = contourpy.contour_generator(grid.lon, grid.lat, values).lines(example.value * fraction)
    path = []
    for line in lines:
        x, y = view.forward(line[:, 1], line[:, 0])
        points = [f"{a * 1000:.0f} {(1 - b) * 1000 / view.aspect:.0f}" for a, b in zip(x, y)]
        path.append("M" + "L".join(points) + "Z")
    return "".join(path)


def _readout(explanation: Explanation, values, view: LambertMap, columns: int = 100) -> dict:
    """Values on a coarse picture grid, for reading off under the pointer."""
    grid = explanation.grid
    rows = round(columns / view.aspect)
    x, y = np.meshgrid((np.arange(columns) + 0.5) / columns, 1 - (np.arange(rows) + 0.5) / rows)
    order = np.argsort(grid.lat)
    sampled = RegularGridInterpolator((grid.lat[order], grid.lon), values[order], bounds_error=False)(
        view.inverse(x, y)
    )
    return {
        "columns": columns,
        "rows": rows,
        "values": [None if not np.isfinite(v) else round(float(v), 1) for v in sampled.ravel()],
    }


def _gradient(colors) -> str:
    return ", ".join(to_hex(colors((i + 0.5) / 40)) for i in range(40))


def _card(key: str) -> dict:
    card = REMINDERS[key]
    return {"Shows": card.shows, "Equation": card.equation, "Look for": card.look_for, "Careful": card.careful}


def _surface_panel(explanation: Explanation, view: LambertMap, coast) -> dict:
    surface, grid = explanation.surface, explanation.grid
    rain = surface.precipitation
    if rain is None:
        rain = np.zeros(surface.mslp.shape)
    levels = [0.25, 1, 2.5, 5, 10, 15, 25, 40]
    contours = [Lines(surface.thickness, 6, "#b3361d", 0.9, dashed=True, bold=540),
                Lines(surface.mslp, 4, "#0b0b0b", 1.2)]
    names = {"L": "Low", "H": "High"}
    examples = []
    for letter, lat, lon, pressure in surface.centers:
        x, y = view.forward(lat, lon)
        examples.append({"x": float(x) * 100, "y": (1 - float(y)) * 100, "label": letter,
                         "place": format_place(lat, lon), "name": f"{names[letter]}, {pressure:.0f} hPa",
                         "sentence": "", "elsewhere": "", "outline": ""})
    period = (f"Color: precipitation over the last {surface.hours} hours. " if surface.hours
              else "No precipitation field at this time. ")
    return {
        "title": "Surface", "units": "mm", "low": "0.25", "high": "40", "gradient": _gradient(PRECIPITATION),
        "caption": period + "Solid lines: sea-level pressure (hPa). Dashed: 1000-500 mb thickness (dam), 540 in bold.",
        "empty": "No closed centers on this chart",
        "views": [{"name": "Total", "readout": _readout(explanation, rain, view),
                   "image": _render(grid, view, np.where(rain < levels[0], np.nan, rain), levels,
                                    PRECIPITATION, "max", contours, coast, background="#f5f4f0")}],
        "examples": examples, "reminder": _card("surface"),
    }


def _mixing_panel(explanation: Explanation, view: LambertMap, coast) -> dict:
    grid, mixed, columns = explanation.grid, explanation.mixed, explanation.columns
    contours = [Lines(explanation.surface.mslp, 4, "#0b0b0b", 1.0)] if explanation.surface else []
    fields = {"Mixed down": mixed.wind, "Strongest aloft": mixed.jet}
    if columns.gust is not None:
        fields["Model gust"] = columns.gust
    examples = []
    for number, e in enumerate(explanation.mixing_examples, 1):
        x, y = view.forward(e.lat, e.lon)
        examples.append({"x": float(x) * 100, "y": (1 - float(y)) * 100, "label": str(number),
                         "place": format_place(e.lat, e.lon), "name": f"Near {format_place(e.lat, e.lon)}",
                         "sentence": e.sentence, "elsewhere": "", "lat": e.lat, "lon": e.lon,
                         "outline": _outline(explanation, mixed.wind * KNOTS, e, MIXING_FRACTION, view)})
    views = []
    for name, values in fields.items():
        knots = np.asarray(values) * KNOTS
        views.append({"name": name, "readout": _readout(explanation, knots, view),
                      "image": _render(grid, view, np.where(knots < 20, np.nan, knots), np.arange(20, 81, 5),
                                       PRECIPITATION, "max", contours, coast, background="#f5f4f0")})
    return {
        "title": "Wind mixing", "units": "kt", "low": "20", "high": "80", "gradient": _gradient(PRECIPITATION),
        "caption": "Color: wind that could mix down, the strongest wind in the lowest 1500 m, "
                   "or the model’s own gust. Lines: sea-level pressure (hPa). Outlines: most wind mixed down.",
        "empty": "Less than 35 kt mixes down anywhere on this chart",
        "views": views, "examples": examples, "reminder": _card("mixing"),
    }


def _diagnostic_panel(explanation: Explanation, panel: Panel, view: LambertMap, coast) -> dict:
    spec, grid = panel.spec, explanation.grid
    contours = [Lines(panel.height / 10, 6 if spec.level == 500 else 3, "#0b0b0b", 1.1)]
    if panel.temperature is not None:
        contours.append(Lines(panel.temperature - 273.15, 3, "#8a4b00", 0.8, dashed=True))
    examples = []
    for number, e in enumerate(panel.examples, 1):
        x, y = view.forward(e.lat, e.lon)
        examples.append({
            "x": float(x) * 100, "y": (1 - float(y)) * 100, "label": str(number),
            "place": format_place(e.lat, e.lon), "name": f"Near {format_place(e.lat, e.lon)}",
            "sentence": e.sentence, "elsewhere": e.elsewhere,
            "outline": _outline(explanation, panel.result.total * spec.scale, e, 0.5, view),
            "ask": f"What drives the uncertainty in {spec.ask} at {abs(e.lat):.1f}N {abs(e.lon):.1f}W "
                   f"at {explanation.lead_time} hours?" if e.lat > 0 > e.lon and explanation.lead_time else "",
        })
    views = []
    for name, values in {"Total": panel.result.total, **panel.result.terms}.items():
        shown = values * spec.scale
        views.append({
            "name": name, "readout": _readout(explanation, shown, view),
            "image": _render(grid, view, shown, np.linspace(-spec.limit, spec.limit, BINS + 1), DIVERGING,
                             "both", contours, coast, panel.result.vector if name == "Total" else None),
        })
    return {
        "title": spec.title, "units": spec.units, "gradient": _gradient(DIVERGING),
        "low": f"−{spec.limit} {spec.negative}", "high": f"{spec.positive} +{spec.limit}",
        "caption": f"Solid lines: {spec.level} mb height (dam). "
                   + ("Dashed: temperature (°C). " if panel.temperature is not None else "")
                   + ("Arrows: Q-vectors. " if panel.result.vector is not None else "")
                   + f"Gray: below ground. Smoothed over about {spec.smoothing_km} km.",
        "empty": "No clear example on this chart",
        "views": views, "examples": examples, "reminder": _card(spec.key),
    }


def write_page(explanation: Explanation, path: Path, lines: Iterable = None) -> None:
    """Write the page. ``lines`` replaces the coastlines, mainly for tests."""
    view = LambertMap(explanation.region)
    coast = natural_earth_lines(explanation.region) if lines is None else list(lines)
    panels = [_surface_panel(explanation, view, coast)] if explanation.surface else []
    if explanation.columns is not None:
        panels.append(_mixing_panel(explanation, view, coast))
    panels += [_diagnostic_panel(explanation, panel, view, coast) for panel in explanation.panels]
    profiles = None
    if explanation.columns is not None:
        profiles = pack_columns(explanation.columns, explanation.region, explanation.coarse_levels)
    here = Path(__file__).parent
    page = Template((here / "viewer.html").read_text(encoding="utf-8")).substitute(
        title=html.escape(f"{explanation.model} {explanation.lead_time}-hour forecast"),
        times=html.escape(f"Valid {explanation.valid_time:%a %d %b %Y %H} UTC, from the "
                          f"{explanation.cycle:%d %b %H} UTC run"),
        height=f"{1000 / view.aspect:.0f}",
        profilejs=(here / "profile.js").read_text(encoding="utf-8"),
        profiles=json.dumps(profiles),
        band=json.dumps([OBSERVED_BELOW, OBSERVED_ABOVE, TESTED_JET_KT]),
        projection=json.dumps({k: float(getattr(view, k)) for k in ("n", "f", "lon0", "x0", "y0", "width", "height")}),
        # "</" would end the script element early.
        data=json.dumps(panels, ensure_ascii=False).replace("</", "<\\/"),
    )
    Path(path).write_text(page, encoding="utf-8")
