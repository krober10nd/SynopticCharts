"""How strong a cyclone becomes along a given track, by two equations (Emanuel 2017, FAST).

    dV/dt = (Cd / 2h) [alpha beta Vp^2 m^3 - (1 - gamma m^3) V^2]
    dm/dt = (Cd / 2h) [(1 - m) V - 2.2 S m]

``V`` is the circling wind at the surface, in m/s, and ``m`` how close the core is to saturation, 0 to 1. The
sea warms the storm up to its potential intensity ``Vp``; friction slows it. The storm moistens its own core,
faster the stronger it is, and shear ``S`` (250 against 850 mb) brings in dry air. ``alpha`` is less than one
where the storm stirs up cold water: slow storms, over a thin warm layer.

Over land ``Vp`` is zero and the drag is higher. The paper does not say by how much; it is doubled here, because
storms then weaken inland at the observed rate of Kaplan and DeMaria (1995), which the tests check.

The model sees no eyewall replacement, no interaction with troughs beyond their shear, and no dry air except
through shear, for which the paper uses one constant everywhere. Its author's error over the 2004 Atlantic season was about 18 kt.

``intensity.js`` repeats this for the what-if sliders, and the tests hold the two together.
"""

from dataclasses import dataclass, replace
from typing import Dict, NamedTuple, Optional

import numpy as np

DRAG = 1.2e-3
DEPTH_M = 1400.0  # of the boundary layer
EFFICIENCY = 0.33  # (sea - outflow) / sea
KAPPA = 0.1
VENTILATION = 2.2
BETA = 1 - EFFICIENCY - KAPPA
RATE = DRAG / (2 * DEPTH_M)  # per m
# A usual tropical ocean. The paper takes these from a monthly climatology, which is not in yet.
LAYER_M, STRATIFICATION = 40.0, 10.0  # depth of the mixed layer; cooling below it, K per 100 m
STEP_S = 600.0
WEAKEST = 5.0  # m/s
LAND_DRAG = 2.0  # times the drag over water


@dataclass(frozen=True)
class Path:
    """What a storm meets, at given hours."""

    hours: np.ndarray
    potential: np.ndarray  # m/s at 10 m
    shear: np.ndarray  # m/s
    motion: np.ndarray  # m/s
    land: np.ndarray  # share of land under the center, 0 to 1
    layer: float = LAYER_M
    stratification: float = STRATIFICATION

    def at(self, hour: float) -> Dict[str, float]:
        return {k: float(np.interp(hour, self.hours, getattr(self, k))) for k in ("potential", "shear", "motion", "land")}


class Run(NamedTuple):
    hours: np.ndarray
    wind: np.ndarray  # circling, m/s
    moisture: np.ndarray


def ocean(potential, wind, motion, layer=LAYER_M, stratification=STRATIFICATION):
    """alpha: how much of the sea's heating is left after the storm has stirred it."""
    z = 0.01 * stratification**-0.4 * layer * np.maximum(motion, 0) * potential / np.maximum(wind, WEAKEST)
    return 1 - 0.87 * np.exp(-z)


def terms(wind, moisture, here: Dict[str, float], layer=LAYER_M, stratification=STRATIFICATION) -> Dict[str, float]:
    """What strengthens and weakens a storm now, in m/s per hour. ``total`` is their sum.

    ``sea``: heating with a saturated core and no cooling of the sea, less friction. The rest are what is lost
    to cold water stirred up, to dry air in the core, and to land.
    """
    vp = here["potential"]
    a = ocean(vp, wind, here["motion"], layer, stratification)

    def tendency(a, m, land):
        drag = 1 + (LAND_DRAG - 1) * land
        return RATE * (a * BETA * (vp * (1 - land)) ** 2 * m**3 - drag * (1 - (EFFICIENCY + a * KAPPA) * m**3) * wind**2) * 3600

    whole, stirred, dried = tendency(1.0, 1.0, 0.0), tendency(a, 1.0, 0.0), tendency(a, moisture, 0.0)
    total = tendency(a, moisture, here["land"])
    return {"sea": whole, "cooling": stirred - whole, "dryness": dried - stirred, "land": total - dried, "total": total}


def _slopes(wind, moisture, here, layer, stratification):
    vp = here["potential"] * (1 - here["land"])
    # Over land there is no water to stir.
    a = ocean(here["potential"], wind, here["motion"], layer, stratification)
    cube, drag = moisture**3, 1 + (LAND_DRAG - 1) * here["land"]
    return (RATE * (a * BETA * vp**2 * cube - drag * (1 - (EFFICIENCY + a * KAPPA) * cube) * wind**2),
            RATE * ((1 - moisture) * wind - VENTILATION * here["shear"] * moisture))


def simulate(path: Path, wind: float, moisture: float, until: Optional[float] = None) -> Run:
    """Follow a storm along its path, from the first hour, with fourth-order Runge-Kutta steps of 10 minutes."""
    start, end = float(path.hours[0]), float(path.hours[-1] if until is None else until)
    n = int(round((end - start) * 3600 / STEP_S))
    v, m = max(wind, WEAKEST), float(np.clip(moisture, 0, 1))
    winds, wet = [v], [m]
    meets = [path.at(start + k * STEP_S / 7200) for k in range(2 * n + 1)]  # every half step
    for k in range(n):
        a, b, c = meets[2 * k : 2 * k + 3]
        slope = lambda v, m, here: _slopes(max(v, WEAKEST), min(max(m, 0), 1), here, path.layer, path.stratification)  # noqa: E731
        k1 = slope(v, m, a)
        k2 = slope(v + STEP_S / 2 * k1[0], m + STEP_S / 2 * k1[1], b)
        k3 = slope(v + STEP_S / 2 * k2[0], m + STEP_S / 2 * k2[1], b)
        k4 = slope(v + STEP_S * k3[0], m + STEP_S * k3[1], c)
        v = max(v + STEP_S / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), WEAKEST)
        m = min(max(m + STEP_S / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]), 0), 1)
        winds.append(v)
        wet.append(m)
    return Run(start + np.arange(n + 1) * STEP_S / 3600, np.array(winds), np.array(wet))


def moisture_from_change(wind: float, change: float, here: Dict[str, float], layer=LAYER_M, stratification=STRATIFICATION) -> float:
    """The core moisture that explains how fast the wind has been changing (m/s per hour).

    Moisture cannot be observed directly, so the recent past tells it, as in the paper's own tests.
    """
    vp = here["potential"] * (1 - here["land"])
    a = ocean(here["potential"], wind, here["motion"], layer, stratification)
    drag = 1 + (LAND_DRAG - 1) * here["land"]
    gain = a * BETA * vp**2 + drag * (EFFICIENCY + a * KAPPA) * wind**2
    return float(np.clip((change / 3600 / RATE + drag * wind**2) / gain, 0, 1) ** (1 / 3))


def moisture_from_humidity(humidity: float) -> float:
    """A first guess where there is no past: the paper's 1.2 times the relative humidity at 600 mb, at most 1."""
    return float(np.clip(1.2 * humidity, 0, 1))


def changed(path: Path, potential: float = 0.0, shear: float = 0.0, layer: Optional[float] = None) -> Path:
    """The same path with every value shifted: a what-if."""
    return replace(path, potential=np.maximum(path.potential + potential, 0), shear=np.maximum(path.shear + shear, 0),
                   layer=path.layer if layer is None else layer)
