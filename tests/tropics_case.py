"""A made-up cyclone, with a forecast file and model fields that agree with each other. Not a test."""

from datetime import datetime, timedelta

import numpy as np

from synoptic_charts.mixing import KNOTS
from synoptic_charts.tropics import vortex
from synoptic_charts.tropics.environment import LEVELS, Grid
from synoptic_charts.tropics.potential import mixing_ratio, saturation
from synoptic_charts.tropics.scene import Fields

CYCLE = datetime(2026, 9, 10, 0)
# Hour, latitude, longitude and strongest wind in kt of the made-up truth.
WEST = [(-24, 13.0, 137.5, 45), (-12, 13.8, 135.6, 55), (0, 14.7, 133.7, 65), (12, 15.6, 131.8, 75), (24, 16.6, 129.9, 90), (36, 17.7, 128.1, 105),
        (48, 18.9, 126.6, 115), (72, 21.5, 124.6, 115), (96, 24.6, 124.4, 100), (120, 28.0, 126.6, 85)]
# Southern Hemisphere, across the date line.
SOUTH = [(-24, -13.0, 175.0, 40), (-12, -13.6, 176.6, 45), (0, -14.3, 178.2, 55), (12, -15.2, 179.7, 65), (24, -16.3, -178.7, 75), (36, -17.6, -177.0, 80),
         (48, -19.0, -175.2, 80), (72, -22.4, -171.3, 65), (96, -26.0, -167.0, 50), (120, -29.0, -162.5, 40)]


def _place(lat, lon):
    lon = (lon + 180) % 360 - 180
    return f"{round(abs(lat) * 10)}{'N' if lat >= 0 else 'S'}, {round(abs(lon) * 10)}{'E' if lon >= 0 else 'W'}"


def at(truth, hour):
    h, lat, lon, wind = np.array(truth, dtype=float).T
    lon = np.degrees(np.unwrap(np.radians(lon)))
    return tuple(float(np.interp(hour, h, v)) for v in (lat, lon, wind))


def lines(code, truth, name="MADEUP", official="JTWC", members=20, chips=True):
    """A forecast file as the centers write it."""
    basin, number = code[:2], code[2:4]
    out = []

    def add(run, source, tau, lat, lon, wind, radii=True, extra=""):
        pressure = round(1008 - vortex.usual_deficit(wind / KNOTS))
        start = f"{basin}, {number}, {run:%Y%m%d%H}, 03, {source:>4}, {tau:3d}, {_place(lat, lon)}, {round(wind):3d}, {pressure}, TY"
        for level, far in ((34, 140), (50, 75), (64, 40)):
            if not radii or wind < level + 5:
                if level == 34:
                    out.append(start + ",  34, NEQ,    0,    0,    0,    0" + extra)
                continue
            out.append(start + f",  {level}, NEQ, {far}, {far - 10}, {round(far * 0.7)}, {far - 20}" + extra)

    tail = f", 1008,  200,  25,   0,   0,   W,   0,    ,   0,   0, {name:>10}, D,"
    for h in range(-24, 1, 6):
        add(CYCLE + timedelta(hours=h), "CARQ", 0, *at(truth, h), extra=tail)
    for tau in (0, 12, 24, 36, 48, 72, 96, 120):
        lat, lon, wind = at(truth, tau)
        add(CYCLE, official, tau, lat, lon, wind)
        if chips:
            add(CYCLE, "CHIP", tau, lat, lon, 0.95 * wind, radii=False)
        add(CYCLE, "AVNO", tau, lat + 0.004 * tau, lon + 0.006 * tau, 0.75 * wind, radii=False)
        add(CYCLE, "HFSA", tau, lat - 0.003 * tau, lon - 0.004 * tau, min(1.05 * wind + 0.1 * tau, 150), radii=False)
        add(CYCLE, "DSHP", tau, lat, lon, wind + 0.05 * tau, radii=False)
        rng = np.random.default_rng(3)
        for n in range(1, members + 1):
            along, across = rng.normal(0, 0.014, 2) * tau
            add(CYCLE, f"AP{n:02d}", tau, lat + across, lon + along, 0.7 * wind, radii=False)
    return "\n".join(out) + "\n"


def air(shear_ms=2.5):
    """Sea and air over the whole world: warm in the tropics, with more shear poleward."""
    lat, lon = np.arange(-90, 91.0), np.arange(-180, 180.0)
    y, _ = np.meshgrid(lat, lon, indexing="ij")
    sea = 273.15 + 30 - 0.0035 * y**2
    values = {"sea": sea, "pressure": np.full(y.shape, 1010.0)}
    for p in LEVELS:
        z = 7.6 * np.log(1000 / p)
        t = np.maximum(sea - 1.5 - 5.9 * z - 0.08 * max(z - 8, 0) ** 2, 197)
        values[f"t{p}"] = t
        values[f"r{p}"] = mixing_ratio(saturation(t) * np.interp(p, [100, 300, 600, 850, 1000], [0.1, 0.4, 0.6, 0.8, 0.8]), p)
    change = shear_ms * (1 + (np.abs(y) / 25) ** 3)
    values.update(u850=np.full(y.shape, -3.0), v850=np.zeros(y.shape), u250=-3.0 + change, v250=np.zeros(y.shape))
    return Grid(lat, lon, values)


def fields(truth, factor=0.75, models=("GFS", "ECMWF"), island=None):
    """Winds and pressure of two models that hold a weaker, slightly displaced storm."""
    track = [at(truth, h) for h in range(0, 121, 6)]
    x = [t[1] for t in track]
    y = [t[0] for t in track]
    lat, lon = np.arange(np.floor(min(y)) - 14, np.ceil(max(y)) + 14.1, 0.25), np.arange(np.floor(min(x)) - 14, np.ceil(max(x)) + 14.1, 0.25)
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    winds = {}
    for n, model in enumerate(models):
        winds[model] = {}
        for k, h in enumerate(range(0, 121, 6)):
            cy, cx, kt = track[k]
            cy, cx = cy + 0.004 * h * (1 - 2 * n), cx + 0.006 * h * (1 - 2 * n)
            peak = factor * kt / KNOTS
            r, bearing = vortex.polar(yy, xx, (cy, cx))
            u, v = vortex.on_map(vortex.holland(r, peak, 70, vortex.usual_deficit(peak), cy), r, bearing, peak, 70, cy, (-4.0, 2.0))
            p = 1010 - vortex.usual_deficit(peak) * (1 - np.exp(-((70 / np.maximum(r, 1)) ** 1.2)))
            winds[model][h] = Grid(lat, lon, {"pressure": p, "east": u, "north": v - 1.0})
    land = np.zeros(yy.shape)
    if island:
        land[(np.abs(yy - island[0]) < 1) & (np.abs(xx - island[1]) < 1)] = 1
    return Fields(CYCLE, winds, {h: air() for h in range(0, 121, 12)}, Grid(lat, lon, {"land": land}))
