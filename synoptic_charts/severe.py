"""Ingredients for severe thunderstorms: instability, wind shear, low-level turning and inhibition.

Instability and inhibition are the model's own, for the most unstable air in the lowest
180 mb (ECMWF publishes no inhibition). Everything about the wind is worked out here:

- Shear: the wind at 6 km, or 1 km, above ground less the wind at 10 m.
- Storm motion: of a rotating storm that moves to the right of the mean wind (Bunkers and others 2000).
- Helicity: how much the inflow of that storm turns with height below 3 km or 1 km. It is
  twice the area that the wind profile sweeps out around the storm motion.
- Potential: sqrt(2 CAPE) times the 6 km shear. The first factor is the speed a parcel would reach with
  no drag, mixing or weight of rain, so it is an index and not a forecast of anything measured.

These say what a storm could become, not whether one forms. No chance is given, because
none has been scored yet (``evaluation/severe.py``).
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from .mixing import KNOTS, Columns

# Pressure levels fetched only for wind and height, to reach 6 km above high ground.
UPPER = {"GFS": [450, 400, 350], "ECMWF": [400, 300]}
TOP_M, STEP_M = 6000.0, 250.0
DEVIATION = 7.5  # m/s to the right of the mean wind
# What counts as enough. From collections of observed storms; see docs/theory/severe.md.
SOME_CAPE, SOME_POTENTIAL = 250.0, 300.0  # J/kg; m2/s2, below which nothing is pointed at
ORGANIZED_KT, SUPERCELL_KT = 25, 40
TURNING = 150.0  # m2/s2 below 3 km
CAPPED = 100.0  # J/kg


@dataclass
class Storms:
    """Ingredients at each place. The wind parts are NaN where the profile does not reach high enough."""

    cape: np.ndarray  # J/kg, most unstable
    shear: np.ndarray  # m/s, over 6 km
    low_shear: np.ndarray  # m/s, over 1 km
    helicity: np.ndarray  # m2/s2, below 3 km
    low_helicity: np.ndarray  # m2/s2, below 1 km
    east: np.ndarray  # the 6 km shear as a vector, m/s
    north: np.ndarray
    potential: np.ndarray  # m2/s2
    inhibition: Optional[np.ndarray] = None  # J/kg, positive


def to_heights(z: np.ndarray, values: np.ndarray, targets: Sequence[float]) -> np.ndarray:
    """Straight-line interpolation in height for every column at once.

    Args:
        z: (level, ...) increasing upward, with NaN where a level is missing.
        targets: Heights wanted. Below the lowest level its value is used; above the highest, NaN.
    """
    targets = np.asarray(targets, dtype=float)
    out = np.full((targets.size, *z.shape[1:]), np.nan)
    last_z, last = np.full(z.shape[1:], -np.inf), values[0]
    for k in range(z.shape[0]):
        there = np.isfinite(z[k]) & np.isfinite(values[k])
        for n, t in enumerate(targets):
            inside = there & (last_z < t) & (t <= z[k])
            if inside.any():
                with np.errstate(invalid="ignore", divide="ignore"):
                    part = np.where(np.isfinite(last_z), (t - last_z) / (z[k] - last_z), 1.0)
                out[n] = np.where(inside, last + part * (values[k] - last), out[n])
        last_z, last = np.where(there, z[k], last_z), np.where(there, values[k], last)
    return out


def storm_motion(u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Motion of a right-moving storm, from winds every ``STEP_M`` up to ``TOP_M``."""
    layers = int(500 / STEP_M) + 1  # the lowest and highest 500 m
    mean = [0.5 * (c[1:] + c[:-1]).mean(axis=0) for c in (u, v)]
    du, dv = (c[-layers:].mean(axis=0) - c[:layers].mean(axis=0) for c in (u, v))
    size = np.hypot(du, dv)
    with np.errstate(invalid="ignore", divide="ignore"):
        # Without shear there is no side to turn to, so the storm goes with the mean wind.
        right = [np.where(size > 1e-6, DEVIATION * part / size, 0.0) for part in (dv, -du)]
    return mean[0] + right[0], mean[1] + right[1]


def helicity(u: np.ndarray, v: np.ndarray, cu: np.ndarray, cv: np.ndarray, top: float) -> np.ndarray:
    """Storm-relative helicity from the ground to ``top``, m2/s2."""
    n = int(round(top / STEP_M)) + 1
    a, b = u[:n] - cu, v[:n] - cv
    return (a[1:] * b[:-1] - a[:-1] * b[1:]).sum(axis=0)


def make_storms(columns: Columns, upper: Mapping[int, Tuple[np.ndarray, np.ndarray, np.ndarray]], terrain: np.ndarray,
                cape: np.ndarray, inhibition: Optional[np.ndarray] = None) -> Storms:
    """Work out the ingredients.

    Args:
        columns: Profiles near the ground, as for wind mixing.
        upper: Height above sea level (m) and wind (m/s) on pressure levels (hPa) above those.
        terrain: Height of the ground, m, in the same reckoning as ``upper``.
        inhibition: Either sign; models give it as negative.
    """
    order = sorted(upper, reverse=True)
    z = np.concatenate([columns.height, np.stack([upper[p][0] - terrain for p in order])])
    # A level at or below the one before it would run backward; it can only come from high ground.
    highest = np.fmax.accumulate(np.where(np.isfinite(z), z, -np.inf), axis=0)
    z[1:] = np.where(z[1:] > highest[:-1] + 1, z[1:], np.nan)
    targets = np.arange(0, TOP_M + 1, STEP_M)
    u, v = (to_heights(z, np.concatenate([low, np.stack([upper[p][n] for p in order])]), targets)
            for n, low in ((1, columns.u), (2, columns.v)))
    east, north = u[-1] - u[0], v[-1] - v[0]
    cu, cv = storm_motion(u, v)
    one = int(round(1000 / STEP_M))
    cape = np.maximum(np.asarray(cape, dtype=float), 0)
    shear = np.hypot(east, north)
    return Storms(
        cape, shear, np.hypot(u[one] - u[0], v[one] - v[0]), helicity(u, v, cu, cv, 3000), helicity(u, v, cu, cv, 1000),
        east, north, np.sqrt(2 * cape) * shear, None if inhibition is None else np.abs(np.asarray(inhibition, dtype=float)))


def storms_from(time, columns: Columns, model: str) -> Optional[Storms]:
    """The ingredients at one downloaded time (``data.fields.TimeFields``), or None if the model lacks a field."""
    cape = time.near.get("unstable cape")
    levels = [500] + UPPER[model]
    if cape is None or any((name, p) not in time.aloft for name in ("height", "u", "v") for p in levels):
        return None
    # The ground is where the lowest level above it says: its height above sea level less that above ground.
    above = sorted(set(p for name, p in time.aloft if name == "height") & set(_levels(model)), reverse=True)
    terrain = np.full(cape.shape, np.nan)
    for k, p in enumerate(_levels(model), 1):
        if p in above:
            terrain = np.where(np.isnan(terrain), time.aloft["height", p] - columns.height[k], terrain)
    return make_storms(columns, {p: tuple(time.aloft[name, p] for name in ("height", "u", "v")) for p in levels}, terrain,
                       cape, time.near.get("inhibition"))


def _levels(model: str) -> list:
    from .mixing import LEVELS

    return sorted(LEVELS[model], reverse=True)


def describe_storms(cape: float, shear: float, turning: float, inhibition: Optional[float], wet: Optional[bool]) -> Tuple[str, str]:
    """The numbers at a place, and what they would allow. Shear in kt."""
    numbers = f"Instability {round(cape, -1):.0f} J/kg, wind shear {shear:.0f} kt over 6 km"
    numbers += f", helicity {round(turning, -1):.0f} m²/s² below 3 km" if np.isfinite(turning) else ""
    numbers += f", inhibition {round(inhibition, -1):.0f} J/kg" if inhibition is not None and np.isfinite(inhibition) else ""
    if shear >= SUPERCELL_KT:
        kind = "Enough shear for rotating storms" + (", with strong turning of the wind near the ground" if turning >= TURNING else "")
    elif shear >= ORGANIZED_KT:
        kind = "Enough shear for organized clusters and lines"
    else:
        kind = "Little shear, so storms would be brief and poorly organized"
    said = [kind]
    if inhibition is not None and inhibition >= CAPPED:
        said.append("strong inhibition may keep them from forming")
    if wet is not None:
        said.append("the model has rain there" if wet else "the model has no rain there")
    text = said[0] + ("; " + ", and ".join(said[1:]) if said[1:] else "")
    return numbers + ".", text + "."


def knots(value):
    return value * KNOTS
