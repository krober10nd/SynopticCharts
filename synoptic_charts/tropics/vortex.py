"""The wind of a tropical cyclone from a few numbers: how strong, how large, how fast it moves.

Three shapes, all for 1-minute wind at 10 m over water:

- ``holland``: Holland (1980), from the central pressure and the radius of maximum wind.
- ``fit_quadrants``: the same shape bent in each quadrant until it passes through the reported radii of
  34, 50 and 64 kt, as in the generalized asymmetric Holland model used with ADCIRC.
- ``complete``: Chavas, Lin and Emanuel (2015). Outside, air sinks at the rate that radiation cools it, and
  that sets how angular momentum falls toward the center (Emanuel 2004). Inside, the outflow's
  stratification sets it (Emanuel and Rotunno 2011). The two meet where their slopes agree, so strength and
  one radius decide everything else.

The motion of the storm adds 55% of its speed, turned 20 degrees toward the low (Lin and Chavas 2012), and
fades outward with the storm's own wind. Distances are in km and winds in m/s.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Sequence, Tuple

import numpy as np

from ..dynamics.sphere import ROTATION_RATE
from ..mixing import KNOTS

AIR = 1.15  # kg/m3
REDUCTION = 0.9  # 10 m wind over the wind above the boundary layer
MOTION_SHARE, MOTION_TURN = 0.55, 20.0
DRAG, SINKING = 1.5e-3, 2e-3  # outer region: drag coefficient, and radiative subsidence in m/s
EXCHANGE = 1.0  # enthalpy over drag coefficient in the inner region
# Chosen on past storms (evaluation/radii.py): the usual outer size, how much it differs between storms, and how far 50 and
# 64 kt usually reach as a share of 34 kt.
TYPICAL_OUTER_KM, OUTER_SPREAD = 1100.0, 0.3
SIZE_H = np.inf  # letting the size drift to the usual one gained no more than 2%, so it is kept
LOPSIDED_H = 24.0  # makes no difference to the scores, but without it the wind would jump after the last report
USUAL_SHARE = {50: 0.45, 64: 0.22}
RADII_ERROR = 0.25  # of a reported radius, mostly from satellites
LEVELS_KT = (34, 50, 64)
QUADRANTS = (45.0, 135.0, 225.0, 315.0)  # NE, SE, SW, NW, degrees clockwise from north
KM = 111.195  # per degree


def coriolis(lat: float) -> float:
    """Its size, not less than at 5 degrees, where these balances stop making sense."""
    return 2 * ROTATION_RATE * np.sin(np.radians(max(abs(lat), 5.0)))


# ---- Holland

def _holland(r, peak, radius, lat, shape):
    """Gradient wind for a pressure that falls as exp(-(radius/r)^shape), scaled so that its peak is ``peak``."""
    f = coriolis(lat) * 1e3  # per km, so that f r is in m/s
    ratio = (radius / np.maximum(r, 0.1)) ** shape
    force = peak**2 + f * radius * peak  # what the pressure gradient gives at the radius of maximum wind
    turn = f * np.maximum(r, 0.1) / 2
    return np.sqrt(force * ratio * np.exp(1 - ratio) + turn**2) - turn


def shape_factor(peak: float, radius: float, deficit: float, lat: float) -> float:
    """Holland's B, from the wind and the pressure deficit in hPa; kept between 1 and 2.5."""
    top = peak / REDUCTION
    return float(np.clip((top**2 + coriolis(lat) * radius * 1e3 * top) * AIR * np.e / (100 * max(deficit, 1.0)), 1.0, 2.5))


def holland(r, peak: float, radius: float, deficit: float, lat: float) -> np.ndarray:
    return _holland(np.asarray(r, dtype=float), peak, radius, lat, shape_factor(peak, radius, deficit, lat))


@dataclass
class Quadrants:
    """Holland's shape for each quadrant, with a radius of maximum wind that changes outward."""

    peak: float
    lat: float
    shape: float
    knots: Tuple[Tuple[np.ndarray, np.ndarray], ...]  # for each quadrant: (distances, radius parameter there)

    def profile(self, r, quadrant: int) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        return _holland(r, self.peak, np.interp(r, *self.knots[quadrant]), self.lat, self.shape)

    def __call__(self, r, bearing) -> np.ndarray:
        """Wind at a distance and bearing (degrees clockwise from north), between the middles of the quadrants."""
        at = ((np.asarray(bearing) - 45.0) % 360) / 90
        low = np.floor(at).astype(int) % 4
        share = at - np.floor(at)
        each = np.stack([self.profile(r, q) for q in range(4)])
        pick = lambda q: np.take_along_axis(each, q[None], 0)[0]  # noqa: E731
        return pick(low) * (1 - share) + pick((low + 1) % 4) * share


def fit_quadrants(peak: float, radius: float, deficit: float, lat: float, radii: Dict[int, Sequence[float]],
                  motion: Tuple[float, float] = (0.0, 0.0)) -> Quadrants:
    """Bend Holland's shape through reported wind radii.

    Args:
        peak: Of the circular part of the wind.
        radii: {34: (NE, SE, SW, NW), ...} in km; 0 where that wind is not reached.
        motion: East and north, m/s. Its part is taken out of the reported wind first.
    """
    shape = shape_factor(peak, radius, deficit, lat)
    knots = []
    for q, bearing in enumerate(QUADRANTS):
        distances, parameter = [radius], [radius]
        for level in sorted(radii, reverse=True):
            far = float(radii[level][q] or 0)
            wanted = level / KNOTS - _along(bearing, peak, level / KNOTS, motion, lat)
            if far <= distances[-1] * 1.05 or not 0 < wanted < 0.98 * peak:
                continue
            low, high = 0.5, far  # the farther out the peak, the more wind at this distance
            if _holland(far, peak, low, lat, shape) > wanted:
                continue
            for _ in range(50):
                middle = 0.5 * (low + high)
                low, high = (middle, high) if _holland(far, peak, middle, lat, shape) < wanted else (low, middle)
            distances.append(far)
            parameter.append(0.5 * (low + high))
        knots.append((np.array(distances), np.array(parameter)))
    return Quadrants(peak, lat, shape, tuple(knots))


def _along(bearing: float, peak: float, wind: float, motion, lat: float) -> float:
    """How much the storm's motion adds to the circling wind at a bearing, where that wind is ``wind``."""
    east, north = _drift(motion, lat)
    turn = 1 if lat >= 0 else -1
    a = np.radians(bearing)
    return float((-east * np.cos(a) + north * np.sin(a)) * turn * min(wind / peak, 1))


# ---- Chavas, Lin and Emanuel

@lru_cache(maxsize=1)
def _outer_table(rows: int = 1200) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Angular momentum of the outer region over its value at the edge, for each distance and each gamma.

    dm/dx = gamma (m - x^2)^2 / (1 - x^2), from the edge inward, where gamma = drag f r0 / sinking.
    """
    gamma = np.geomspace(0.5, 400, 160)
    x = np.linspace(1, 0, rows + 1)
    h = x[1] - x[0]
    slope = lambda s, m: gamma * (m - s**2) ** 2 / (1 - s**2)  # noqa: E731
    out = np.ones((rows + 1, gamma.size))
    out[1] = 1 - gamma * h**2 + 0 * gamma  # the first step by series: the equation is 0/0 at the edge
    out[1] = np.maximum(out[1], x[1] ** 2)
    for n in range(1, rows):
        s, m = x[n], out[n]
        k1 = slope(s, m)
        k2 = slope(s + h / 2, m + h / 2 * k1)
        k3 = slope(s + h / 2, m + h / 2 * k2)
        k4 = slope(s + h, m + h * k3)
        out[n + 1] = np.maximum(m + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), x[n + 1] ** 2)
    return x[::-1], gamma, out[::-1]


def _outer(edge: float, lat: float) -> Tuple[np.ndarray, np.ndarray]:
    """Distances in km and angular momentum in m2/s of the outer region, out to its edge."""
    x, gammas, table = _outer_table()
    gamma = DRAG * coriolis(lat) * edge * 1e3 / SINKING
    at = np.interp(np.log(gamma), np.log(gammas), np.arange(gammas.size))
    low = min(int(at), gammas.size - 2)
    m = table[:, low] * (1 - (at - low)) + table[:, low + 1] * (at - low)
    return x * edge, m * 0.5 * coriolis(lat) * (edge * 1e3) ** 2


def _inner(r, peak, radius, lat):
    most = radius * 1e3 * peak + 0.5 * coriolis(lat) * (radius * 1e3) ** 2
    ratio = (r / radius) ** 2
    return most * (2 * ratio / (2 - EXCHANGE + EXCHANGE * ratio)) ** (1 / (2 - EXCHANGE))


@dataclass
class Complete:
    """The merged profile. ``radius``: of maximum wind; ``joint``: where the regions meet; ``edge``: where the wind ends."""

    peak: float
    lat: float
    radius: float
    joint: float
    edge: float

    def __call__(self, r) -> np.ndarray:
        r = np.maximum(np.asarray(r, dtype=float), 0.1)
        x, outer = _outer(self.edge, self.lat)
        m = np.where(r < self.joint, _inner(r, self.peak, self.radius, self.lat), np.interp(r, x, outer))
        wind = m / (r * 1e3) - 0.5 * coriolis(self.lat) * r * 1e3
        return np.where(r < self.edge, np.maximum(wind, 0), 0)


def complete_from_edge(peak: float, edge: float, lat: float) -> Complete:
    """The profile for a strength and an outer edge: the inner region just touches the outer one."""
    r, outer = _outer(edge, lat)
    r, outer = r[1:-1], outer[1:-1]
    low, high = 0.5, 0.6 * edge
    for _ in range(26):  # to a few meters
        middle = 0.5 * (low + high)
        # Beyond the peak only, since inside it the outer solution means nothing.
        above = np.any((_inner(r, peak, middle, lat) > outer) & (r > middle))
        low, high = (low, middle) if above else (middle, high)
    gap = np.where(r > low, (outer - _inner(r, peak, low, lat)) / outer, np.inf)
    return Complete(peak, lat, low, float(r[int(np.argmin(gap))]), edge)


def usual_deficit(peak: float) -> float:
    """How far the center is below its surroundings, hPa, for a wind (Atkinson and Holliday 1977). For when no pressure is known."""
    return float((peak * KNOTS / 6.7) ** (1 / 0.644))


# ---- On a map

def _drift(motion, lat: float) -> Tuple[float, float]:
    """The part of the wind that comes from the storm's motion, at its strongest."""
    a = np.radians(MOTION_TURN if lat >= 0 else -MOTION_TURN)
    u, v = (MOTION_SHARE * c for c in motion)
    return u * np.cos(a) - v * np.sin(a), u * np.sin(a) + v * np.cos(a)


def circular_part(strongest: float, motion) -> float:
    """The storm's strongest wind without what its motion adds; at least half of it."""
    return max(strongest - MOTION_SHARE * float(np.hypot(*motion)), 0.5 * strongest)


def polar(lat, lon, center: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Distance in km and bearing in degrees from a center."""
    north = (np.asarray(lat) - center[0]) * KM
    east = ((np.asarray(lon) - center[1] + 180) % 360 - 180) * KM * np.cos(np.radians((np.asarray(lat) + center[0]) / 2))
    return np.hypot(north, east), np.degrees(np.arctan2(east, north)) % 360


def inflow_angle(r, radius: float) -> np.ndarray:
    """Degrees that surface wind turns toward the center: 10 inside the peak, 25 from 1.2 times as far (Sobey et al. 1977)."""
    x = np.asarray(r) / radius
    return np.interp(x, [0, 1, 1.2], [0, 10, 25])


def on_map(speed, r, bearing, peak: float, radius: float, center_lat: float, motion) -> Tuple[np.ndarray, np.ndarray]:
    """East and north wind from the circling speed at each point, with inflow and the storm's motion."""
    turn = 1 if center_lat >= 0 else -1
    a, i = np.radians(bearing), np.radians(inflow_angle(r, radius))
    # Circling, counterclockwise in the north; then turned inward.
    around_e, around_n = -np.cos(a) * turn, np.sin(a) * turn
    inward_e, inward_n = -np.sin(a), -np.cos(a)
    drift = _drift(motion, center_lat)
    share = np.clip(speed / peak, 0, 1)
    return (speed * (np.cos(i) * around_e + np.sin(i) * inward_e) + share * drift[0],
            speed * (np.cos(i) * around_n + np.sin(i) * inward_n) + share * drift[1])


def drawn_radii(speed, peak: float, radius: float, lat: float, motion, levels: Sequence[float] = LEVELS_KT) -> np.ndarray:
    """The farthest that each wind (kt) reaches in each quadrant, in km, read off the wind as it is drawn: (level, quadrant).

    Args:
        speed: Circling wind from distance and bearing.
    """
    r, bearing = np.meshgrid(np.concatenate([np.arange(2, 400, 4.0), np.arange(400, 1200, 10.0)]), np.arange(3.75, 360, 7.5), indexing="ij")
    wind = np.hypot(*on_map(speed(r, bearing), r, bearing, peak, radius, lat, motion)) * KNOTS
    quadrant = (bearing[0] // 90).astype(int)
    far = np.stack([np.where(wind >= level, r, 0).max(axis=0) for level in levels])
    return np.stack([far[:, quadrant == q].max(axis=1) for q in range(4)], axis=1)


@dataclass
class Size:
    """What the reported 34 kt radii say about a storm. ``edge``: km; ``lopsided``: reported radii over drawn ones, by quadrant."""

    edge: float = TYPICAL_OUTER_KM
    lopsided: Tuple[float, ...] = (1.0,) * 4

    def later(self, hours: float) -> "Size":
        """The same storm some hours on: as large, and less lopsided."""
        keep, fade = np.exp(-hours / SIZE_H), np.exp(-hours / LOPSIDED_H)
        return Size(TYPICAL_OUTER_KM * (self.edge / TYPICAL_OUTER_KM) ** keep, tuple(x**fade for x in self.lopsided))

    def radii(self, strongest: float, shape: Complete, motion) -> Dict[int, Tuple[float, ...]]:
        """Reported-style radii for a profile, in km, of the winds (kt) that the storm has."""
        far = drawn_radii(lambda r, a: shape(r), shape.peak, shape.radius, shape.lat, motion, (34,))[0] * self.lopsided
        return usual_shares({34: tuple(map(float, far))}, strongest) if far.any() else {}


def usual_shares(radii: Dict[int, Tuple[float, ...]], strongest: float) -> Dict[int, Tuple[float, ...]]:
    """Radii with the missing ones of 50 and 64 kt filled in from those of 34 kt, where the storm has such wind (m/s)."""
    return {**{k: tuple(share * x for x in radii[34]) for k, share in USUAL_SHARE.items() if strongest * KNOTS > k}, **radii}


def size_from_radii(peak: float, lat: float, radii: Sequence[float], motion) -> Size:
    """The outer size whose wind, as drawn, reaches as far as the 34 kt radii (km) on average.

    In a weak storm the radius of 34 kt says little about the outer size, and a small error in it would mean a storm twice
    as large. So it is weighed against the usual size, by how uncertain each of them is.
    """
    edges = np.geomspace(150, 3000, 14)
    shapes = [complete_from_edge(peak, edge, lat) for edge in edges]
    drawn = np.array([drawn_radii(lambda r, a: shape(r), peak, shape.radius, lat, motion, (34,))[0] for shape in shapes])
    fine = np.linspace(np.log(edges[0]), np.log(edges[-1]), 300)
    each = np.array([np.interp(fine, np.log(edges), d) for d in drawn.T])
    miss = np.log((each.mean(axis=0) + 10) / (np.mean(radii) + 10)) / RADII_ERROR
    best = int(np.argmin(miss**2 + ((fine - np.log(TYPICAL_OUTER_KM)) / OUTER_SPREAD) ** 2))
    return Size(float(np.exp(fine[best])), tuple(np.clip((np.asarray(radii) + 10) / (each[:, best] + 10), 0.4, 2.5).tolist()))


def set_into(vortex, field, r, within: float):
    """A vortex inside a model's own wind: alone to ``within`` km, gone by 2.5 times as far."""
    x = np.clip((r / within - 1) / 1.5, 0, 1)
    w = 1 - x * x * (3 - 2 * x)
    return tuple(np.where(np.isfinite(b), w * a + (1 - w) * b, a) for a, b in zip(vortex, field))
