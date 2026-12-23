"""Write an explanation as one self-contained web page."""

import base64
import html
import io
import json
import logging
from pathlib import Path
from string import Template
from typing import Iterable, List, Tuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.figure import Figure
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_dilation

from .explain import Example, Explanation, Panel, format_place
from .reminders import REMINDERS

logger = logging.getLogger("synoptic_charts.viewer")

# Blue against, gray neutral, red for the named process.
DIVERGING = LinearSegmentedColormap.from_list(
    "forcing", ["#104281", "#3987e5", "#b7d3f6", "#f0efec", "#f6c1c1", "#e34948", "#8f1f1f"]
)
BINS = 20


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


def _render(explanation: Explanation, panel: Panel, values, view: LambertMap, lines, vectors: bool) -> str:
    """Draw one map; the axes fill the image, so 0..1 maps to the picture."""
    grid = explanation.grid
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
    fig.patch.set_facecolor("#d9d8d4")  # shows where the level is below ground

    limit = panel.spec.limit
    ax.contourf(X, Y, np.ma.masked_invalid(values * panel.spec.scale),
                levels=np.linspace(-limit, limit, BINS + 1), cmap=DIVERGING, extend="both")
    for points, line_width in lines:
        lx, ly = view.forward(points[:, 1], points[:, 0])
        ax.plot(lx, ly, color="#52514e", lw=line_width, alpha=0.75)

    # Contour only what is on the map, so that labels fall on the map too.
    on_map = (X > -0.05) & (X < 1.05) & (Y > -0.05) & (Y < 1.05)
    height = np.ma.masked_where(~on_map, panel.height / 10)
    step = 6 if panel.spec.level == 500 else 3
    low = np.floor(height.min() / step) * step
    contours = ax.contour(X, Y, height, levels=np.arange(low, height.max() + step, step),
                          colors="#0b0b0b", linewidths=1.1)
    ax.clabel(contours, fmt="%d", fontsize=8)
    if panel.temperature is not None:
        celsius = np.ma.masked_where(~on_map, panel.temperature - 273.15)
        low = np.floor(celsius.min() / 3) * 3
        isotherms = ax.contour(X, Y, celsius, levels=np.arange(low, celsius.max() + 3, 3),
                               colors="#8a4b00", linewidths=0.8, linestyles="--")
        ax.clabel(isotherms, fmt="%d", fontsize=7)

    if vectors and panel.result.vector is not None:
        qx, qy = panel.result.vector
        gx, gy = np.meshgrid(np.linspace(0.03, 0.97, 28), np.linspace(0.03, 0.97, round(28 / view.aspect)))
        lat, lon = view.inverse(gx, gy)
        order = np.argsort(grid.lat)

        def sample(a):
            a = np.where(np.isfinite(panel.result.total), a, np.nan)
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


def _outline(explanation: Explanation, panel: Panel, example: Example, view: LambertMap) -> str:
    """SVG path around an example, in a 1000-wide picture."""
    import contourpy

    grid = explanation.grid
    # Keep one cell beyond the area so its edge is interpolated, not stepped.
    nearby = binary_dilation(example.mask, structure=np.ones((3, 3)))
    values = np.where(nearby, np.nan_to_num(panel.result.total * panel.spec.scale), 0.0)
    lines = contourpy.contour_generator(grid.lon, grid.lat, values).lines(example.value / 2)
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


def write_page(explanation: Explanation, path: Path, lines: Iterable = None) -> None:
    """Write the page. ``lines`` replaces the coastlines, mainly for tests."""
    view = LambertMap(explanation.region)
    lines = natural_earth_lines(explanation.region) if lines is None else list(lines)

    panels = []
    for panel in explanation.panels:
        spec, card = panel.spec, REMINDERS[panel.spec.key]
        fields = {"Total": panel.result.total, **panel.result.terms}
        examples = []
        for e in panel.examples:
            x, y = view.forward(e.lat, e.lon)
            examples.append({
                "x": float(x) * 100, "y": (1 - float(y)) * 100, "place": format_place(e.lat, e.lon),
                "sentence": e.sentence, "elsewhere": e.elsewhere,
                "outline": _outline(explanation, panel, e, view),
            })
        panels.append({
            "title": spec.title, "level": spec.level, "units": spec.units, "limit": spec.limit,
            "smoothing": spec.smoothing_km, "positive": spec.positive, "negative": spec.negative,
            "isotherms": panel.temperature is not None, "vectors": panel.result.vector is not None,
            "views": [
                {"name": name,
                 "image": _render(explanation, panel, values, view, lines, name == "Total"),
                 "readout": _readout(explanation, values * spec.scale, view)}
                for name, values in fields.items()
            ],
            "examples": examples,
            "reminder": {"Shows": card.shows, "Equation": card.equation,
                         "Look for": card.look_for, "Careful": card.careful},
        })

    bar = ", ".join(to_hex(DIVERGING((i + 0.5) / 40)) for i in range(40))
    title = f"{explanation.model} {explanation.lead_time}-hour forecast"
    page = Template((Path(__file__).parent / "viewer.html").read_text(encoding="utf-8")).substitute(
        title=html.escape(title),
        times=html.escape(f"Valid {explanation.valid_time:%a %d %b %Y %H} UTC, from the "
                          f"{explanation.cycle:%d %b %H} UTC run"),
        height=f"{1000 / view.aspect:.0f}",
        gradient=bar,
        # "</" would end the script element early.
        data=json.dumps(panels, ensure_ascii=False).replace("</", "<\\/"),
    )
    Path(path).write_text(page, encoding="utf-8")
