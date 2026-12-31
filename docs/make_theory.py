"""Build the documents behind "Remind me": the derivation, meaning and limits of each map.

    python docs/make_theory.py            # draw the figures and build the pages
    python docs/make_theory.py numbers    # print the numbers quoted in the documents

The text is written by hand in ``docs/theory/source/*.md``, with its equations in LaTeX. This script builds
two things from it. ``docs/theory/*.md`` are for reading on GitHub or in any other viewer of Markdown, which may
not typeset LaTeX (the GitHub phone app does not): there, displayed equations are pictures and the symbols in the
text are ordinary characters. The pages of the app are the other. The script also draws the figures
from the app's own calculations and turns each document into one page in ``synoptic_charts/theory``, with
its equations as MathML, so the app shows it without a network or any script. Building needs
[pandoc](https://pandoc.org) 3, LaTeX and pdftocairo (from Poppler); running the app does not. ``tests/test_theory.py`` fails if a page is older
than its text, or if a number in the text is not what the app computes.
"""

import hashlib
import html
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from synoptic_charts.dynamics import SphereGrid, ascent_forcing, frontogenesis, layer_q_vectors, vorticity_advection
from synoptic_charts.dynamics.diagnostics import DRY_AIR_GAS_CONSTANT as R
from synoptic_charts.dynamics.diagnostics import KAPPA
from synoptic_charts.dynamics.sphere import EARTH_RADIUS_M, GRAVITY, ROTATION_RATE
from synoptic_charts.mixing import KNOTS, Columns, mix, moist_theta_v_gradient
from synoptic_charts.severe import helicity, storm_motion, to_heights

ROOT = Path(__file__).parent.parent
READING = ROOT / "docs" / "theory"
SOURCE = READING / "source"
IMAGES = READING / "images"
PAGES = ROOT / "synoptic_charts" / "theory"
KEYS = ("surface", "ascent", "q_vector", "waves", "temperature_advection", "frontogenesis", "mixing", "severe")
E18, SIX_HOURS = 1e18, 21600.0

LATITUDE = np.radians(45)
F0 = 2 * ROTATION_RATE * np.sin(LATITUDE)
BETA = 2 * ROTATION_RATE * np.cos(LATITUDE) / EARTH_RADIUS_M


# ---- The examples worked in the text

class Wave:
    """Two sine waves in heights, at 500 and 850 mb, in uniform westerlies at 45 degrees north."""

    length, depth = 2.5e6, 35000.0  # m and Pa
    upper, lower = 90.0, 50.0  # amplitudes, m
    lag = np.pi / 4  # the 850 mb trough is this much farther east

    def __init__(self, added=0.0):
        self.u5, self.u8, self.k = 30.0 + added, 10.0 + added, 2 * np.pi / self.length

    def phases(self, x):
        return self.upper * np.sin(self.k * x), self.lower * np.sin(self.k * x - self.lag)

    def closed(self, x):
        """The forcing and its parts by the formulas in the text, m kg^-1 s^-1; x is east of the 500 mb trough."""
        a5, a8 = self.phases(x)
        c, k2 = GRAVITY * self.k / self.depth, self.k**2
        return {"vorticity": c * ((self.u5 * k2 - BETA) * a5 - (self.u8 * k2 - BETA) * a8),
                "temperature": -c * k2 * (self.u8 * a5 - self.u5 * a8),
                "q": c * k2 * (self.u5 - self.u8) * (a5 + a8), "planetary": -c * BETA * (a5 - a8)}

    def grid(self, spacing=0.25, reach=8):
        """The same wave as heights on a latitude-longitude grid, for the app's own functions."""
        turns = self.k * EARTH_RADIUS_M * np.cos(LATITUDE)  # waves around the circle, times 2 pi
        span = 360 / turns
        lat = np.arange(45 - reach, 45 + reach + spacing / 2, spacing)
        lon = np.linspace(-0.75 * span, 1.25 * span, int(2 * span / spacing) + 1)
        LAT, LON = np.radians(np.meshgrid(lat, lon, indexing="ij"))

        def height(mean, u, amplitude, lag):
            westerly = 2 * ROTATION_RATE * EARTH_RADIUS_M * u / GRAVITY * (np.cos(LAT) - np.cos(LATITUDE))
            return mean + westerly - amplitude * np.cos(turns * LON - lag)

        x = np.radians(lon) * EARTH_RADIUS_M * np.cos(LATITUDE)
        return SphereGrid(lat, lon), x, height(1450, self.u8, self.lower, self.lag), height(5560, self.u5, self.upper, 0)


def deformation(stretching=8e-5, gradient=4e-5, divergence=0.0, angle=0.0, spacing=0.1):
    """A front in a uniform stretching flow: its grid and the fields, for the app's frontogenesis.

    ``angle`` (radians) is between the isentropes, which run west to east, and the axis of dilatation.
    """
    lat, lon = np.arange(41, 49 + spacing / 2, spacing), np.arange(-6, 6 + spacing / 2, spacing)
    grid = SphereGrid(lat, lon)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    x, y = np.radians(LON) * EARTH_RADIUS_M * np.cos(LATITUDE), np.radians(LAT - 45) * EARTH_RADIUS_M
    c, s = np.cos(2 * angle), np.sin(2 * angle)
    u = 0.5 * (divergence + stretching * c) * x + 0.5 * stretching * s * y
    v = 0.5 * stretching * s * x + 0.5 * (divergence - stretching * c) * y
    width = 1.5e5
    theta = 285 - gradient * width * np.tanh(y / width)
    return grid, x, y, u, v, theta


def front(**kwargs):
    """Frontogenesis at the middle of that front, K per 100 km per 3 h, by the app's function."""
    grid, x, y, u, v, theta = deformation(**kwargs)
    result = frontogenesis(grid, u, v, theta / (1000 / 850) ** KAPPA, 850)
    middle = tuple(n // 2 for n in theta.shape)
    return {"total": result.total[middle] * 1.08e9, **{n: t[middle] * 1.08e9 for n, t in result.terms.items()}}


# Height above ground (m), virtual potential temperature (K) and wind (kt), as in the table of the text.
PROFILE = np.array([(10, 285.0, 22), (150, 285.2, 40), (370, 285.4, 52), (590, 286.6, 62), (820, 288.0, 66), (1290, 290.5, 60),
                    (1790, 293.0, 62), (2310, 296.0, 64), (3150, 300.0, 68)], dtype=float)


def sounding(warming=0.0):
    z, theta, wind = (PROFILE[:, c][:, None, None] for c in range(3))
    zero = np.zeros(1)
    return mix(Columns(zero, zero, z, theta, wind / KNOTS, wind * 0, wind * 0 + 60, wind * 0), warming)


def warm_blob(r, peak=8.0, width=5e5, pressure=67500.0):
    """Forcing by a round area of warm advection, exp(-r^2 / 2 width^2), m kg^-1 s^-1."""
    return R / pressure * peak / SIX_HOURS * (2 - (r / width) ** 2) / width**2 * np.exp(-(r**2) / (2 * width**2))


# Height above ground (m) and wind (from, degrees; kt) of the severe example, and its instability in J/kg.
STORM_WIND = np.array([(10, 160, 12), (500, 180, 28), (1000, 200, 34), (2000, 220, 38), (3000, 235, 42), (4500, 245, 50), (6000, 250, 60)], dtype=float)
STORM_CAPE = 2000.0


def hodograph():
    """The example wind every 250 m, with what the app makes of it; m/s."""
    z, came_from, speed = STORM_WIND.T
    parts = [(-speed / KNOTS * f(np.radians(came_from)))[:, None, None] for f in (np.sin, np.cos)]
    u, v = (to_heights(z[:, None, None], p, np.arange(0, 6001, 250)) for p in parts)
    cu, cv = storm_motion(u, v)
    return {"u": u[:, 0, 0], "v": v[:, 0, 0], "cu": float(cu[0, 0]), "cv": float(cv[0, 0]),
            "shear": float(np.hypot(u[-1] - u[0], v[-1] - v[0])[0, 0]), "low": float(np.hypot(u[4] - u[0], v[4] - v[0])[0, 0]),
            "h3": float(helicity(u, v, cu, cv, 3000)[0, 0]), "h1": float(helicity(u, v, cu, cv, 1000)[0, 0])}


def quoted():
    """Every computed number in the documents, in the words that carry it."""
    x = np.linspace(0, Wave.length, 100001)
    slow, fast = Wave(), Wave(15)
    p = slow.closed(x)
    total = p["q"] + p["planetary"]
    at = int(np.argmax(total))
    here = {n: v[at] * E18 for n, v in p.items()}
    moving = {n: v[at] * E18 for n, v in fast.closed(x).items()}
    grid, gx, below, above = slow.grid()
    row = np.argmin(abs(grid.lat - 45))
    app = ascent_forcing(grid, below, above, 850, 500).total[row, 3:-3] * E18
    stability, depth = 2e-6, 9e4
    resist = stability * slow.k**2 + (F0 * np.pi / depth) ** 2
    omega = -total[at] / resist
    v = GRAVITY * slow.k * slow.upper / F0
    mixed, warmer = sounding(), sounding(2.5)
    f42 = 2 * ROTATION_RATE * np.sin(np.radians(42))
    veer = f42 / (R * np.log(925 / 700)) * 15 * 25 * np.sin(np.radians(50)) * SIX_HOURS
    crossing = 20 * np.sin(np.radians(30)) * 3 / 1.5e5
    stable = (9.8e-3 - 6.5e-3) / (1.1 * GRAVITY)
    layer = R * np.log(2) / GRAVITY  # m of 1000-500 mb thickness per K
    box = 400 * (60 / layer) / (1.2 * F0 * 2e5**2) * SIX_HOURS
    reduced = lambda t: 850 * np.exp(GRAVITY * 1500 / (R * t))  # noqa: E731
    warmed = R / GRAVITY * np.log(2) * 3
    h = hodograph()
    updraft = np.sqrt(2 * STORM_CAPE)
    return {
        "severe": [
            f"{updraft:.0f} m s⁻¹", f"{h['shear'] * KNOTS:.0f} kt", f"{h['shear']:.1f} m s⁻¹", f"{h['low'] * KNOTS:.0f} kt",
            f"from {np.degrees(np.arctan2(-h['cu'], -h['cv'])) % 360:.0f}° at {np.hypot(h['cu'], h['cv']) * KNOTS:.0f} kt",
            f"{h['h3']:.0f} m² s⁻²", f"{h['h1']:.0f} m² s⁻²", f"= {updraft * h['shear']:.0f}$ m² s⁻²",
            f"{h['shear'] / 6000 * 1e3:.1f} × 10⁻³ s⁻¹", f"{np.sqrt(2 * 500) * h['shear']:.0f} m² s⁻²",
        ],
        "ascent": [
            f"{x[at] / 1e3:.0f} km east", f"| {here['vorticity']:.1f} | {here['temperature']:.1f} | {total[at] * E18:.1f} |",
            f"| {moving['vorticity']:.1f} | −{-moving['temperature']:.1f} | {moving['q'] + moving['planetary']:.1f} |",
            f"gives {app.max():.1f}", f"= {resist * 1e17:.2f}\\times10^{{-17}}$",
            f"−{-omega:.2f} Pa s⁻¹", f"{-omega / (0.9 * GRAVITY) * 100:.0f} cm s⁻¹",
        ],
        "q_vector": [
            f"{here['q']:.1f} from the Q-vectors", f"−{-here['planetary']:.1f} from the planetary part",
            f"{total[at] * E18:.1f} in all",
        ],
        "waves": [
            f"{v:.1f} m s⁻¹", f"{v * slow.k * 1e5:.1f} × 10⁻⁵ s⁻¹", f"{v * slow.u5 * slow.k**2 * 1e9:.1f} × 10⁻⁹ s⁻²",
            f"−{v * BETA * 1e9:.2f} × 10⁻⁹ s⁻²", f"{BETA / slow.k**2:.1f} m s⁻¹", f"{slow.u5 - BETA / slow.k**2:.1f} m s⁻¹",
            f"{2 * np.pi * np.sqrt(30 / BETA) / 1e3:.0f} km",
        ],
        "temperature_advection": [
            f"{veer:.1f} K per 6 h", f"{crossing * SIX_HOURS:.1f} K per 6 h", f"−{crossing / stable:.2f} Pa s⁻¹",
            f"{crossing / stable / (1.1 * GRAVITY) * 100:.0f} cm s⁻¹", f"{warm_blob(0) * E18:.1f} × 10⁻¹⁸", f"{warmed:.0f} m",
        ],
        "frontogenesis": [
            f"| 0° | 0 | {front()['total']:.2f} |", f"| 30° | 0 | {front(angle=np.pi / 6)['total']:.2f} |",
            f"| 45° | 0 | {abs(front(angle=np.pi / 4)['total']):.2f} |", f"| 60° | 0 | −{-front(angle=np.pi / 3)['total']:.2f} |",
            f"| 0° | −3 × 10⁻⁵ s⁻¹ | {front(divergence=-3e-5)['total']:.2f} |", f"{2 * np.log(2) / 8e-5 / 3600:.1f} hours",
        ],
        "surface": [
            f"{layer:.1f} m per kelvin", f"{60 / layer:.1f} °C", f"−{273.15 - 5400 / layer:.1f} °C", f"{box:.1f} K per 6 h",
            f"{400 / (1.2 * F0 * 2e5):.1f} m s⁻¹", f"about {400 / (1.2 * F0 * 2e5) * np.cos(np.radians(30)):.0f} m s⁻¹", f"by {2 * box:.1f} K",
            f"by {2 * box * layer / 10:.0f} dam", f"about {box * layer / 10:.0f} dam",
            f"{reduced(265) - reduced(270):.0f} hPa", f"{-omega / GRAVITY * 5e-3 * 3600:.1f} mm per hour",
        ],
        "mixing": [
            f"{mixed.depth[0, 0]:.0f} m", f"{mixed.wind[0, 0] * KNOTS:.0f} kt", f"{mixed.jet[0, 0] * KNOTS:.0f} kt",
            f"{mixed.jet_height[0, 0]:.0f} m", f"{mixed.warming[0, 0]:.1f} K", f"to {warmer.wind[0, 0] * KNOTS:.0f} kt",
            f"{moist_theta_v_gradient(275, 950) * 1000:.1f} K per km", f"{np.sqrt(2 * GRAVITY / 285 * 125):.1f} m s⁻¹",
            f"{0.25 * 30**2 * 285 / (GRAVITY * 500):.0f} K",
        ],
    }


# ---- Figures, in the colors of the maps

INK, SOFT, GRID, RISE, SINK, WARM = "#0b0b0b", "#52514e", "#e4e3dd", "#2c9a83", "#a4671f", "#b3361d"
HUES = ("#257de0", "#f47230", "#00b894")
WIDTH = 7.4
SCALE = 1.4  # pixels per point in the pictures of equations
WIDEST = 330  # of an equation, points; wider ones become too small on a phone


def _figure(height, columns=1, **kwargs):
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "svg.fonttype": "none", "svg.hashsalt": "theory", "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9.5,
        "axes.edgecolor": "#8c8b86", "axes.linewidth": 0.8, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "text.color": INK, "axes.unicode_minus": True,
    })
    return plt.subplots(1, columns, figsize=(WIDTH, height), layout="constrained", **kwargs)


def _save(fig, name):
    path = IMAGES / f"{name}.svg"
    fig.savefig(path, format="svg", facecolor="white", metadata={"Date": None, "Creator": None})
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->|<metadata>.*?</metadata>|<\?xml.*?\?>|<!DOCTYPE.*?>", "", text, flags=re.S)
    text = re.sub(r"font: ([\d.]+)px[^;\"]*", r"font: \1px system-ui, 'DejaVu Sans', sans-serif", text)
    text = re.sub(r"(\d+\.\d\d)\d+", r"\1", text)  # a hundredth of a point is enough
    path.write_text(re.sub(r"\n\s*", "\n", text).strip() + "\n", encoding="utf-8")


def _zero(ax):
    ax.axhline(0, color="#8c8b86", linewidth=0.8)
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def draw_ascent():
    fig, (left, right) = _figure(3.5, 2, sharey=True)
    for ax, added, title in ((left, 0, "The wave of the example"), (right, 15, "15 m/s more wind at both levels")):
        wave = Wave(added)
        x = np.linspace(-0.25, 1, 400) * wave.length
        p = wave.closed(x)
        _zero(ax)
        ax.plot(x / 1e3, p["vorticity"] * E18, color=HUES[0], linewidth=2, label="Vorticity advection part")
        ax.plot(x / 1e3, p["temperature"] * E18, color=HUES[1], linewidth=2, linestyle=(0, (5, 2)), label="Temperature advection part")
        ax.plot(x / 1e3, (p["q"] + p["planetary"]) * E18, color=INK, linewidth=2.4, label="Total")
        grid, gx, below, above = wave.grid()
        total = ascent_forcing(grid, below, above, 850, 500).total[np.argmin(abs(grid.lat - 45))] * E18
        inside = (gx >= x[0]) & (gx <= x[-1])
        ax.plot(gx[inside][::6] / 1e3, total[inside][::6], "o", color="white", markeredgecolor=INK, markersize=4.5, label="Total, by the app")
        ax.set(title=title, xlabel="km east of the 500 mb trough", ylim=(-22, 22), xlim=(x[0] / 1e3, x[-1] / 1e3))
        ax.text(0.99, 0.97, "rising", transform=ax.transAxes, ha="right", va="top", color=SOFT)
        ax.text(0.99, 0.03, "sinking", transform=ax.transAxes, ha="right", color=SOFT)
    left.set_ylabel("forcing, 10⁻¹⁸ m kg⁻¹ s⁻¹")
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False, fontsize=8.6, columnspacing=1.2, handlelength=1.8)
    _save(fig, "ascent")


def draw_severe():
    from matplotlib.patches import Polygon

    fig, (left, right) = _figure(3.7, 2, width_ratios=[1.15, 1])
    h = hodograph()
    u, v, cu, cv = (h[k] * KNOTS for k in ("u", "v", "cu", "cv"))
    left.add_patch(Polygon([(cu, cv), *zip(u[:13], v[:13])], closed=True, facecolor="#cfe3fb", edgecolor="none"))
    left.plot(u, v, color=INK, linewidth=2.2)
    for k, name, at in ((0, "10 m", (-12, -11)), (4, "1 km", (-30, 2)), (12, "3 km", (4, 6)), (24, "6 km", (-3, 7))):
        left.plot(u[k], v[k], "o", color=INK, markersize=5)
        left.annotate(name, (u[k], v[k]), xytext=at, textcoords="offset points")
    left.annotate("", (u[-1], v[-1]), (u[0], v[0]), arrowprops={"arrowstyle": "-|>", "color": WARM, "linewidth": 1.6, "shrinkA": 4, "shrinkB": 4})
    left.text(2, 14.5, "6 km shear", color=WARM, rotation=9)
    left.plot(cu, cv, "D", color=HUES[0], markersize=7)
    left.text(cu, cv - 5.5, "storm motion", color=HUES[0], ha="center")
    left.set(title="Wind at each height (kt)", xlabel="toward the east", ylabel="toward the north", xlim=(-12, 62), ylim=(-4, 42))
    left.set_aspect("equal")
    left.grid(color=GRID, linewidth=0.7)
    cape = np.linspace(0, 4000, 200)
    shear = np.linspace(0, 80, 160)
    C, S = np.meshgrid(cape, shear)
    lines = right.contour(C, S, np.sqrt(2 * C) * S / KNOTS, [300, 500, 900, 1300, 2000], colors=INK, linewidths=1.1)
    right.clabel(lines, fmt="%d", fontsize=8.2)
    right.axhline(40, color=HUES[2], linewidth=1.4, linestyle=(0, (5, 2)))
    right.text(3950, 35.5, "rotating storms favored above", ha="right", color=SOFT, fontsize=8.4)
    right.plot(STORM_CAPE, h["shear"] * KNOTS, "D", color=HUES[0], markersize=7)
    right.set(title="√(2 CAPE) × shear (m² s⁻²)", xlabel="instability, J/kg", ylabel="shear over 6 km, kt")
    _save(fig, "severe")


def _shade(fig, ax, x, y, values, limit, positive, negative, label):
    from matplotlib.colors import LinearSegmentedColormap

    colors = LinearSegmentedColormap.from_list("two", [negative, "#f0efec", positive])
    filled = ax.contourf(x, y, values, np.linspace(-limit, limit, 11), cmap=colors, extend="both")
    bar = fig.colorbar(filled, ax=ax, fraction=0.045, pad=0.02, ticks=[-limit, 0, limit])
    bar.set_label(label, fontsize=8.6)
    bar.outline.set_visible(False)


def draw_q_vector():
    fig, ax = _figure(2.9)
    wave = Wave()
    grid, x, below, above = wave.grid(0.5, 6)
    y = np.radians(grid.lat - 45) * EARTH_RADIUS_M / 1e3
    q = layer_q_vectors(grid, below, above, 850, 500)
    heat = (above - below) * GRAVITY / (R * np.log(850 / 500)) - 273.15
    _shade(fig, ax, x / 1e3, y, q.total * E18, 15, RISE, SINK, "−2∇·Q, 10⁻¹⁸ m kg⁻¹ s⁻¹")
    ax.contour(x / 1e3, y, heat, np.arange(-40, 40, 2), colors=WARM, linewidths=1, linestyles="dashed")
    ax.contour(x / 1e3, y, (above + below) / 20, np.arange(300, 400, 4), colors=INK, linewidths=1.1, linestyles="solid")
    step = (slice(2, -2, 4), slice(2, None, 4))
    ax.quiver(x[step[1]] / 1e3, y[step[0]], q.vector[0][step], q.vector[1][step], color=INK, width=0.0032,
              scale=np.hypot(*q.vector).max() / 190, scale_units="xy", angles="xy", pivot="mid")
    ax.set(xlim=(-900, 2500), ylim=(-600, 600), xlabel="km east of the 500 mb trough", ylabel="km north")
    ax.set_aspect("equal")
    ax.grid(False)
    _save(fig, "q_vector")


def draw_waves():
    fig, (left, right) = _figure(3.3, 2, width_ratios=[1.15, 1])
    wave = Wave()
    x = np.linspace(-0.25, 1, 400) * wave.length
    v = GRAVITY * wave.k * wave.upper / F0 * np.sin(wave.k * x)
    _zero(left)
    left.plot(x / 1e3, v * wave.u5 * wave.k**2 * 1e9, color=HUES[0], linewidth=2, label="Relative")
    left.plot(x / 1e3, -v * BETA * 1e9, color=HUES[1], linewidth=2, linestyle=(0, (5, 2)), label="Planetary")
    grid, gx, _, above = wave.grid()
    total = vorticity_advection(grid, *grid.geostrophic_wind(above)).total[np.argmin(abs(grid.lat - 45))] * 1e9
    inside = (gx >= x[0]) & (gx <= x[-1])
    left.plot(x / 1e3, v * (wave.u5 * wave.k**2 - BETA) * 1e9, color=INK, linewidth=2.4, label="Total")
    left.plot(gx[inside][::6] / 1e3, total[inside][::6], "o", color="white", markeredgecolor=INK, markersize=4.5, label="Total, by the app")
    left.set(title="Advection along the example wave", xlabel="km east of the trough", ylabel="10⁻⁹ s⁻²", ylim=(-6.3, 6.3))
    left.legend(frameon=False, fontsize=8.2, ncols=2, loc="lower left", columnspacing=1, handlelength=1.8, borderaxespad=0)
    length = np.linspace(1000, 12000, 300)
    _zero(right)
    for u, color, style, at, side in ((30, HUES[0], "-", (8800, 4), "left"), (15, HUES[2], (0, (5, 2)), (5800, -7), "right")):
        c = u - BETA * (length * 1e3 / (2 * np.pi)) ** 2
        right.plot(length, c, color=color, linewidth=2, linestyle=style)
        right.text(1200, u + 1.5, f"{u} m/s wind", fontsize=8.6)
        still = 2 * np.pi * np.sqrt(u / BETA) / 1e3
        right.plot(still, 0, "o", color=color, markeredgecolor="white", markersize=8)
        right.text(*at, f"still at {still:.0f} km", ha=side, fontsize=8.6)
    right.set(title="How fast a trough moves", xlabel="wavelength, km", ylabel="m/s, eastward", ylim=(-30, 38), xlim=(1000, 12000))
    _save(fig, "waves")


def draw_temperature_advection():
    fig, (left, right) = _figure(3.4, 2, width_ratios=[1, 1.15])
    ends = [15 * np.array([np.sin(a), np.cos(a)]) for a in [np.radians(170 + 180)]] + [25 * np.array([np.sin(a), np.cos(a)]) for a in [np.radians(220 + 180)]]
    left.fill(*np.array([[0, 0], *ends]).T, color="#f6c1c1", linewidth=0)
    for end, name, color, at in ((ends[0], "925 mb", HUES[0], (-9, 7)), (ends[1], "700 mb", INK, (15.5, 8))):
        left.annotate("", end, (0, 0), arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 2, "shrinkA": 0, "shrinkB": 0})
        left.text(*at, name, ha="left" if at[0] < 0 else "right")
    left.annotate("", ends[1], ends[0], arrowprops={"arrowstyle": "-|>", "color": WARM, "linewidth": 2, "shrinkA": 0, "shrinkB": 0})
    left.text(6, 19, "thermal wind", ha="center")
    left.set(title="Wind turning clockwise with height", xlabel="m/s, eastward", ylabel="m/s, northward", xlim=(-10, 19), ylim=(-2, 22))
    left.set_aspect("equal")
    left.grid(color=GRID, linewidth=0.7)
    left.set_axisbelow(True)
    r = np.linspace(-1800, 1800, 400)
    _zero(right)
    f = warm_blob(r * 1e3) * E18
    right.fill_between(r, f, 0, where=f > 0, color=RISE, alpha=0.35, linewidth=0)
    right.fill_between(r, f, 0, where=f < 0, color=SINK, alpha=0.35, linewidth=0)
    right.plot(r, f, color=INK, linewidth=2.2, label="Forcing, 10⁻¹⁸ m kg⁻¹ s⁻¹")
    right.plot(r, 8 * np.exp(-(r / 500) ** 2 / 2), color=WARM, linewidth=2, linestyle=(0, (5, 2)), label="Warm advection, K per 6 h")
    right.text(0, 3, "rises", ha="center")
    right.text(1000, -3, "sinks", ha="center")
    right.set(title="A local maximum of warm advection", xlabel="km from its center", ylim=(-4, 18), xticks=[-1500, -750, 0, 750, 1500])
    right.legend(frameon=False, fontsize=8.6, loc="upper left", borderaxespad=0)
    _save(fig, "temperature_advection")


def draw_frontogenesis():
    fig, (left, right) = _figure(3.5, 2, width_ratios=[1.2, 1])
    grid, x, y, u, v, theta = deformation()
    result = frontogenesis(grid, u, v, theta / (1000 / 850) ** KAPPA, 850).total * 1.08e9
    left.contourf(x[0] / 1e3, y[:, 0] / 1e3, result, [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75], cmap="PuRd", alpha=0.8)
    left.contour(x[0] / 1e3, y[:, 0] / 1e3, theta, np.arange(279, 292, 1.5), colors=WARM, linewidths=1.1, linestyles="dashed")
    cut = 6
    left.quiver(x[0, ::cut] / 1e3, y[::cut, 0] / 1e3, u[::cut, ::cut], v[::cut, ::cut], color=INK, width=0.004, scale=260)
    left.set(title="Stretching along a front", xlabel="km", ylabel="km north", xlim=(-400, 400), ylim=(-340, 340))
    left.text(-385, -320, "warm", backgroundcolor="white")
    left.text(-385, 290, "cold", backgroundcolor="white")
    left.set_aspect("equal")
    angle = np.linspace(0, 90, 200)
    _zero(right)
    right.axvline(45, color="#8c8b86", linewidth=0.8, linestyle=(0, (2, 2)))
    right.plot(angle, 0.5 * 4 * 8e-5 * np.cos(np.radians(2 * angle)) * 10800, color="#cc4a8e", linewidth=2.2, label="By the formula")
    at = np.arange(0, 91, 15)
    right.plot(at, [front(angle=np.radians(a))["total"] for a in at], "o", color="white", markeredgecolor=INK, markersize=5, label="By the app")
    right.set(title="No divergence", xlabel="angle β, degrees", ylabel="K per 100 km per 3 h", xticks=[0, 15, 30, 45, 60, 75, 90])
    right.text(3, -1.6, "tightens below 45°,\nweakens above", fontsize=8.8)
    right.legend(frameon=False, fontsize=8.6, loc="upper right", borderaxespad=0)
    _save(fig, "frontogenesis")


def draw_surface():
    fig, ax = _figure(3.7)
    lat, lon = np.arange(35, 50.1, 0.25), np.arange(-14, 14.1, 0.25)
    grid = SphereGrid(lat, lon)
    x, y = np.radians(lon) * EARTH_RADIUS_M * np.cos(np.radians(42.5)) / 1e3, np.radians(lat - 42.5) * EARTH_RADIUS_M / 1e3
    X, Y = np.meshgrid(x, y)
    low = -210 * np.exp(-((X + 50) ** 2 + (Y + 40) ** 2) / (2 * 420.0**2)) + 60
    thickness = 5440 - 170 * np.tanh((Y - 130 * np.sin((X + 50) / 480) * np.exp(-(((X + 50) / 900) ** 2))) / 420)
    ug, vg = grid.geostrophic_wind(low)
    rate = -(ug * grid.ddx(thickness) + vg * grid.ddy(thickness)) / (R * np.log(2) / GRAVITY) * SIX_HOURS
    _shade(fig, ax, x, y, rate, 10, "#e34948", "#3987e5", "K per 6 h, layer mean")
    mslp = 1013 + low / 8
    lines = ax.contour(x, y, mslp, np.arange(960, 1040, 4), colors=INK, linewidths=1.2, linestyles="solid")
    ax.clabel(lines, fmt="%d", fontsize=8)
    for level in np.arange(510, 577, 6):
        c = ax.contour(x, y, thickness / 10, [level], colors=WARM, linewidths=2 if level == 540 else 1, linestyles="dashed")
        ax.clabel(c, fmt="%d", fontsize=8)
    ax.text(-50, -40, "L", fontsize=17, weight="bold", ha="center", va="center")
    ax.set(xlabel="km", ylabel="km north", xlim=(-1050, 1050), ylim=(-600, 600))
    ax.set_aspect("equal")
    _save(fig, "surface")


def draw_mixing():
    fig, (left, right) = _figure(3.5, 2, sharey=True)
    z, theta, wind = PROFILE.T
    plain, warm = sounding(), sounding(2.5)
    for ax in (left, right):
        ax.axhspan(0, plain.depth[0, 0], color="#f3c98b", linewidth=0)
        ax.axhline(warm.depth[0, 0], color=WARM, linewidth=1.4, linestyle=(0, (5, 3)))
        ax.grid(color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 1500)
    left.plot(theta, z, "-o", color=HUES[0], linewidth=2, markersize=5)
    left.plot([285.5, 285.5], [0, plain.depth[0, 0]], color=INK, linewidth=1.2)
    left.plot([288, 288], [0, warm.depth[0, 0]], color=WARM, linewidth=1.2)
    left.text(285.6, 40, "+0.5 K", fontsize=8.8)
    left.text(288.1, 40, "+2.5 +0.5 K", fontsize=8.8)
    left.set(title="Virtual potential temperature", xlabel="K", ylabel="m above ground", xlim=(284.5, 292))
    left.text(284.65, warm.depth[0, 0] + 25, "top if 2.5 K warmer", fontsize=8.8)
    left.text(289, 190, "mixed layer", fontsize=8.8)
    right.plot(wind, z, "-o", color=HUES[0], linewidth=2, markersize=5)
    for m, words in ((plain, f"{plain.wind[0, 0] * KNOTS:.0f} kt mixes down"), (warm, f"{warm.wind[0, 0] * KNOTS:.0f} kt")):
        right.plot(m.wind[0, 0] * KNOTS, m.depth[0, 0], "D", color=INK, markeredgecolor="white", markersize=8)
        right.text(m.wind[0, 0] * KNOTS - 2.5, m.depth[0, 0] + 25, words, ha="right", fontsize=8.8)
    right.set(title="Wind", xlabel="kt", xlim=(15, 72))
    _save(fig, "mixing")


# ---- Pages

def fingerprint(key: str) -> str:
    """Of the text and its figure, kept in the page so that an old page can be told."""
    parts = [(SOURCE / f"{key}.md").read_bytes(), (IMAGES / f"{key}.svg").read_bytes()]
    return hashlib.sha256(b"".join(p.replace(b"\r\n", b"\n") for p in parts)).hexdigest()[:16]


STYLE = """
:root { color-scheme:light; --ink:#0b0b0b; --soft:#52514e; --line:#d5d4cf; --page:#f9f9f7; }
* { box-sizing:border-box; }
body { margin:0; background:var(--page); color:var(--ink); font:17px/1.6 system-ui, sans-serif; }
main { max-width:46rem; margin:auto; padding:24px 20px 80px; }
h1 { font-size:1.7rem; line-height:1.25; margin:0 0 12px; } h2 { font-size:1.25rem; margin:2.2em 0 .5em; padding-top:.7em; border-top:1px solid var(--line); } h3 { font-size:1.03rem; margin:1.6em 0 .3em; }
p, ul, ol { margin:0 0 1em; } li { margin:.25em 0; } a { color:#1c5cab; } a:focus-visible { outline:3px solid #2a78d6; outline-offset:2px; }
nav { background:#fff; border:1px solid var(--line); border-radius:6px; padding:10px 18px; margin:0 0 1.4em; } nav ol { margin:0; padding-left:1.3em; } @media (min-width:600px) { nav ol { columns:2; column-gap:2.5em; } } nav a { text-decoration:none; } nav a:hover { text-decoration:underline; }
.eq { overflow-x:auto; overflow-y:hidden; margin:0 0 1em; padding:4px 0; } math { font-family:"STIX Two Math", "Cambria Math", "Latin Modern Math", "Noto Sans Math", math; } .eq math { font-size:1.08em; } mfrac { margin-inline:.1em; }
.wide { overflow-x:auto; margin:0 0 1em; } table { border-collapse:collapse; font-size:.95em; } th, td { text-align:left; vertical-align:top; padding:6px 14px 6px 0; border-bottom:1px solid var(--line); } th { color:var(--soft); font-weight:600; }
figure { margin:1.4em 0; } figure svg { display:block; width:100%; height:auto; min-width:560px; border:1px solid var(--line); } figcaption { color:var(--soft); font-size:.92em; margin-top:8px; }
blockquote { margin:0 0 1em; padding:2px 0 2px 14px; border-left:3px solid var(--ink); } blockquote p { margin:0; }
@media print { body { background:#fff; font-size:11pt; } main { max-width:none; padding:0; } nav { display:none; } figure, .eq, tr { break-inside:avoid; } h2, h3 { break-after:avoid; } }
"""


def build(key: str) -> str:
    text = (SOURCE / f"{key}.md").read_text(encoding="utf-8")
    text = DISPLAY.sub(lambda m: f"$${m[1]}$$".replace(BREAK, ""), text)
    run = subprocess.run(["pandoc", "--from", "gfm+tex_math_dollars", "--to", "html5", "--mathml", "--wrap", "none"],
                         input=text, capture_output=True, text=True, check=True)
    if run.stderr.strip():
        raise RuntimeError(f"{key}: {run.stderr}")
    body = run.stdout
    # The equations are read by the browser; their TeX source only makes the page heavier.
    body = re.sub(r"<annotation.*?</annotation>", "", body, flags=re.S).replace("<semantics>", "").replace("</semantics>", "")
    body = body.replace(' xmlns="http://www.w3.org/1998/Math/MathML"', "")
    body = re.sub(r"<p>\s*(<math display=\"block\".*?</math>)\s*</p>", r'<div class="eq" tabindex="0">\1</div>', body, flags=re.S)
    body = body.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")
    drawing = (IMAGES / f"{key}.svg").read_text(encoding="utf-8")

    def figure(match):
        svg = re.sub(r' xmlns(:xlink)?="[^"]*"', "", drawing)  # needed in a file, not inside a page
        svg = svg.replace("<svg ", f'<svg role="img" aria-label="{match[1]}" ', 1)
        svg = re.sub(r'(<svg [^>]*?) width="[^"]*"', r"\1", re.sub(r'(<svg [^>]*?) height="[^"]*"', r"\1", svg, count=1), count=1)
        return f'<figure><div class="wide">{svg}</div><figcaption>{match[2]}</figcaption></figure>'

    body, count = re.subn(r'<p><img src="images/[a-z_]+\.svg" alt="([^"]*)" /></p>\s*<p><em>(.*?)</em></p>', figure, body, flags=re.S)
    if count != 1:
        raise RuntimeError(f"{key}: expected one figure with a caption, found {count}")
    body = re.sub(r'href="([a-z_]+)\.md"', r'href="\1"', body)
    title = html.unescape(re.sub("<.*?>", "", re.search(r"<h1.*?>(.*?)</h1>", body, re.S)[1]))
    contents = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body))
    body = body.replace("</h1>", f'</h1>\n<nav aria-label="Contents"><ol>{contents}</ol></nav>', 1)
    return (f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f'<meta name="source" content="{fingerprint(key)}">\n<title>{html.escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n'
            f"<body>\n<main>\n{body}</main>\n</body>\n</html>\n")


# ---- Markdown that reads well without LaTeX

DISPLAY = re.compile(r"```math\n(.*?)\n```", re.S)
INLINE = re.compile(r"\$([^$\n]+)\$")
BREAK = r"\allowbreak "  # in a displayed equation: where the picture starts a new line, to stay legible on a phone
UPPER = str.maketrans("0123456789+-−=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾")
LOWER = str.maketrans("0123456789+-−=()", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎")


def _group(tex: str, at: int) -> tuple:
    """The braces that open at ``at``: what they hold, and where they end."""
    depth = 0
    for i in range(at, len(tex)):
        depth += (tex[i] == "{") - (tex[i] == "}")
        if not depth:
            return tex[at + 1 : i], i + 1
    raise ValueError(tex)


def _linear(tex: str) -> str:
    """Fractions, roots and braces on one line, as they would be typed: a/b, √(a), a [note]."""
    tex = tex.replace(BREAK, "").replace(r"\tfrac{1}{2}", "½ ")
    tex = re.sub(r"\\left\.|\\(left|right|biggl|biggr|Big)(?![a-z])", "", tex)
    tex = tex.replace(r"\bar{\mathbf{V}}", r"\mathbf{V̄}")
    while m := re.search(r"\\frac(?={)|\\sqrt(?={)|\\underbrace(?={)", tex):
        first, end = _group(tex, m.end())
        wrap = lambda s, simple: s if re.fullmatch(simple, s) else f"({s})"  # noqa: E731
        if m[0] == r"\sqrt":
            new = "√" + wrap(first, r"\d+")
        elif m[0] == r"\frac":
            second, end = _group(tex, end)
            one = r"((.partial|.Delta) ?|d|D)?(.?[A-Za-z]+|\d+)'?([_^](\w|\{[^}]*\}))*"  # a single symbol
            new = f"({wrap(first, r'[^-+]*')}/{wrap(second, one)})"
        else:
            note, end = _group(tex, end + 1)  # past the underscore
            new = f"{first}\\ [{note if note.startswith(chr(92)) else chr(92) + 'text{' + note + '}'}]"
        tex = tex[: m.start()] + new + tex[end:]
    return tex


def _characters(formulas: list) -> list:
    """Each formula as HTML with ordinary characters, by pandoc."""
    paragraphs = "\n\n".join(f"${_linear(f).strip()}$" for f in formulas)
    run = subprocess.run(["pandoc", "--from", "gfm+tex_math_dollars", "--to", "html5", "--wrap", "none"],
                         input=paragraphs, capture_output=True, text=True, check=True)
    if run.stderr.strip():
        raise RuntimeError(run.stderr)
    found = re.findall(r'<p><span class="math inline">(.*?)</span></p>', run.stdout, re.S)
    if len(found) != len(formulas):
        raise RuntimeError("an inline formula was lost")
    return [_tidy(f) for f in found]


def _tidy(text: str) -> str:
    text = re.sub(r"</em>(\s?)<em>", r"\1", text).replace("\u2005", " ").replace("\u2004", " ").replace("\u2001", " ").replace("\u2003", " ")
    text = re.sub(r"<(sub|sup)>(.*?)</\1>", lambda m: f"<{m[1]}>{re.sub('</?(em|strong)>', '', m[2])}</{m[1]}>", text)
    text = re.sub(r"<sup>([\d+−-]+)</sup>", lambda m: m[1].translate(UPPER), text)
    text = re.sub(r"<sub>([\d]+)</sub>", lambda m: m[1].translate(LOWER), text)
    text = re.sub(r"<em>([ΑΒΓΔΘΛΞΠΣΦΨΩ])", r"\1<em>", text).replace("<em></em>", "").replace("*", "∗")
    text = re.sub(r"(^|[=≈(/\[]) *− *", lambda m: m[1] + (" " if m[1] in "=≈" and m[1] else "") + "−", text)
    text = re.sub(r"\s*⋅\s*", " · ", text)
    text = re.sub(r"(sin|cos|tan|exp|ln)(?=[<\d])", r"\1 ", text)
    text = re.sub(r"(?<=[\w>)])(sin|cos|tan|exp|ln)\b", r" \1", text)
    text = re.sub(r"(exp|ln)\s+\(", r"\1(", text)
    text = re.sub(r"(?<=\S)=$", " =", text.strip())  # the text goes on with the result
    return re.sub(r" {2,}", " ", text)


def _markdown(text: str) -> str:
    text = re.sub(r"</em><strong>", "</em>\u2009<strong>", text)
    text = re.sub(r"</?em>", "*", text)
    return html.unescape(re.sub(r"</?strong>", "**", text))


def _plain(text: str) -> str:
    text = re.sub(r"<sub>(.)</sub>", r"_\1", text)
    text = re.sub(r"<(sub|sup)>(.*?)</\1>", lambda m: ("_" if m[1] == "sub" else "^") + f"({m[2]})", text)
    text = html.unescape(re.sub("<.*?>", "", text)).replace("[", "(").replace("]", ")").replace('"', "")
    return re.sub(r"\(\(([^()]*)\)\)", r"(\1)", text)


TEX = r"""\documentclass[12pt,border={1pt 5pt 5pt 5pt},multi=page,varwidth=30cm]{standalone}
\usepackage{amsmath,amssymb,lmodern}\usepackage[T1]{fontenc}
\newenvironment{page}{}{}
\begin{document}
%s
\end{document}
"""


def draw_equations(key: str, formulas: list) -> list:
    """Each displayed equation as a picture with a white ground; returns their widths in points."""
    import tempfile

    pages = []
    for f in formulas:
        rows = f.split(BREAK)
        # After a wide space comes another equation; anywhere else, the rest of the same one, set in.
        body = "&" + rows[0] + "".join((r" \\[6pt] &" if before.rstrip().endswith(r"\qquad") else r" \\[6pt] &\qquad ") + row for before, row in zip(rows, rows[1:]))
        body = body.replace(r"\qquad  \\", r"\\").replace(r"\qquad \\", r"\\")
        pages.append(rf"\begin{{page}}$\displaystyle\begin{{aligned}}{body}\end{{aligned}}$\end{{page}}")
    widths = []
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "e.tex").write_text(TEX % "\n".join(pages), encoding="utf-8")
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "e.tex"], cwd=folder, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"{key}: {run.stdout[-1500:]}")
        for old in (IMAGES / "equations").glob(f"{key}-*.svg"):
            old.unlink()
        for n in range(1, len(formulas) + 1):
            path = IMAGES / "equations" / f"{key}-{n:02}.svg"
            subprocess.run(["pdftocairo", "-svg", "-f", str(n), "-l", str(n), "e.pdf", str(path)], cwd=folder, check=True)
            svg = path.read_text(encoding="utf-8")
            svg = re.sub(r"<\?xml.*?\?>\s*", "", svg)
            svg = re.sub(r"(\d+\.\d{3})\d+", r"\1", svg)
            svg = re.sub(r"(<svg [^>]*>)", r'\1\n<rect width="120%" height="120%" fill="#fff"/>', svg, count=1)
            widths.append(float(re.search(r'width="([\d.]+)', svg)[1]))
            # Points become pixels, a little larger than the text around them.
            svg = re.sub(r'(<svg [^>]*?width=")([\d.]+)(" height=")([\d.]+)', lambda m: f"{m[1]}{float(m[2]) * SCALE:.0f}{m[3]}{float(m[4]) * SCALE:.0f}", svg, count=1)
            path.write_text(svg, encoding="utf-8")
    return widths


def readable(key: str) -> str:
    """The document with no LaTeX left in it."""
    text = (SOURCE / f"{key}.md").read_text(encoding="utf-8")
    shown = DISPLAY.findall(text)
    for n, width in enumerate(draw_equations(key, shown), 1):
        if width > WIDEST:
            print(f"  {key} equation {n} is {width:.0f} points wide: add {BREAK.strip()}")
    words = iter([_plain(t) for t in _characters(shown)])
    number = iter(range(1, len(shown) + 1))
    text = DISPLAY.sub(lambda m: f"![{next(words)}](images/equations/{key}-{next(number):02}.svg)", text)
    inline = sorted(set(INLINE.findall(text)))
    characters = dict(zip(inline, map(_markdown, _characters(inline))))
    lines = []
    for line in text.split("\n"):
        escape = (lambda s: s.replace("|", r"\|")) if line.startswith("|") else (lambda s: s)
        lines.append(INLINE.sub(lambda m: escape(characters[m[1]]), line))
    note = f"<!-- Built by docs/make_theory.py from source/{key}.md: change the text there. {fingerprint(key)} -->\n\n"
    return note + "\n".join(lines)


def main() -> None:
    if sys.argv[1:] == ["numbers"]:
        for key, words in quoted().items():
            print(key, *words, sep="\n    ")
        return
    PAGES.mkdir(exist_ok=True)
    (IMAGES / "equations").mkdir(parents=True, exist_ok=True)
    for key in KEYS:
        globals()[f"draw_{key}"]()
        if (SOURCE / f"{key}.md").exists():
            page = build(key)
            (PAGES / f"{key}.html").write_text(page, encoding="utf-8")
            (READING / f"{key}.md").write_text(readable(key), encoding="utf-8")
            print(f"{key}: {len(page) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
