"""How strong a cyclone becomes along a given track, by two equations (Emanuel 2017, FAST).

    dV/dt = (Cd / 2h) [alpha beta Vp^2 m^3 - (1 - gamma m^3) V^2]
    dm/dt = (Cd / 2h) [(1 - m) V - 2.2 S m]        (2.2 as published)

``V`` is the circling wind at the surface, in m/s, and ``m`` how close the core is to saturation, 0 to 1. The
sea warms the storm up to its potential intensity ``Vp``; friction slows it. The storm moistens its own core,
faster the stronger it is, and shear ``S`` (250 against 850 mb) brings in dry air. ``alpha`` is less than one
where the storm stirs up cold water: slow storms, over a thin warm layer.

Over land ``Vp`` is zero and the drag is higher. The paper does not say by how much; it is doubled here, because
storms then weaken inland at the observed rate of Kaplan and DeMaria (1995), which the tests check.

The mixed layer and the cooling below it are the usual ones for the month (World Ocean Atlas 2023).

The paper's constants made strong storms far too weak here: by 24 kt after two days, over 54 storms. So four numbers
(``Settings``) were fitted to past storms, and scored on later ones: see ``evaluation/intensity.py``. The dryness of the air at
600 mb did not help, so shear counts alike everywhere. The model sees no eyewall replacement, and no interaction with
troughs beyond their shear.

``intensity.js`` repeats this for the what-if sliders, and the tests hold the two together.
"""

from dataclasses import dataclass, replace
from typing import Dict, NamedTuple, Optional

import numpy as np

DRAG = 1.2e-3
DEPTH_M = 1400.0  # of the boundary layer
EFFICIENCY = 0.33  # (sea - outflow) / sea
KAPPA = 0.1
BETA = 1 - EFFICIENCY - KAPPA
RATE = DRAG / (2 * DEPTH_M)  # per m
# A usual tropical ocean, for where none is given.
LAYER_M, STRATIFICATION = 40.0, 10.0  # depth of the mixed layer; cooling below it, K per 100 m
STEP_S = 600.0
WEAKEST = 5.0  # m/s
LAND_DRAG = 2.0  # times the paper's drag over water, whatever the pace, since it is set by the observed decay


@dataclass(frozen=True)
class Settings:
    """What the equations leave to be chosen. The defaults are the paper's."""

    ventilation: float = 2.2  # how much dry air shear brings in
    potential: float = 1.0  # times the potential intensity at 10 m
    pace: float = 1.0  # times Cd / 2h over water, for both equations
    stirring: float = 1.0  # times the exponent of alpha: above one, less cold water comes up
    dryness: float = 0.0  # 0: shear counts alike everywhere; 1: in proportion to the entropy deficit of the air at 600 mb


PUBLISHED = Settings()
# Fitted to 220 storms in all oceans, 2021 to 2023, by evaluation/intensity.py, and scored on later ones.
SETTINGS = Settings(ventilation=1.35, potential=0.93, pace=0.68, stirring=2.8)
USUAL_DEFICIT = 0.6


@dataclass(frozen=True)
class Path:
    """What a storm meets, at given hours. The ocean and the dryness of the air may be one value or one for each hour."""

    hours: np.ndarray
    potential: np.ndarray  # m/s at 10 m
    shear: np.ndarray  # m/s
    motion: np.ndarray  # m/s
    land: np.ndarray  # share of land under the center, 0 to 1
    layer: np.ndarray = LAYER_M  # m
    cooling: np.ndarray = STRATIFICATION  # K per 100 m below the layer
    deficit: np.ndarray = USUAL_DEFICIT

    def at(self, hour: float) -> Dict[str, float]:
        return {k: float(np.interp(hour, self.hours, np.broadcast_to(getattr(self, k), np.shape(self.hours)))) for k in MET}


MET = ("potential", "shear", "motion", "land", "layer", "cooling", "deficit")


class Run(NamedTuple):
    hours: np.ndarray
    wind: np.ndarray  # circling, m/s
    moisture: np.ndarray


def ocean(wind, here, settings: Settings = SETTINGS):
    """alpha: how much of the sea's heating is left after the storm has stirred it."""
    z = 0.01 * here["cooling"] ** -0.4 * here["layer"] * np.maximum(here["motion"], 0) * settings.potential * here["potential"] / np.maximum(wind, WEAKEST)
    return 1 - 0.87 * np.exp(-settings.stirring * z)


def shearing(here, settings: Settings = SETTINGS):
    """What dries the core: ventilation times shear."""
    return settings.ventilation * here["shear"] * (np.maximum(here["deficit"], 0.05) / USUAL_DEFICIT) ** settings.dryness


def slopes(wind, moisture, here, settings: Settings = SETTINGS):
    """Rates of change of wind and moisture, per second. Works on single values and on arrays."""
    vp = settings.potential * here["potential"] * (1 - here["land"])
    # Over land there is no water to stir.
    a = ocean(wind, here, settings)
    cube, drag, rate = moisture**3, 1 + (LAND_DRAG / settings.pace - 1) * here["land"], RATE * settings.pace
    return (rate * (a * BETA * vp**2 * cube - drag * (1 - (EFFICIENCY + a * KAPPA) * cube) * wind**2),
            rate * ((1 - moisture) * wind - shearing(here, settings) * moisture))


def terms(wind, moisture, here: Dict[str, float], settings: Settings = SETTINGS) -> Dict[str, float]:
    """What strengthens and weakens a storm now, in m/s per hour. ``total`` is their sum.

    ``sea``: heating with a saturated core and no cooling of the sea, less friction. The rest are what is lost
    to cold water stirred up, to dry air in the core, and to land.
    """
    sea = {**here, "land": 0.0}
    still = {**sea, "motion": 1e6}  # so fast that no cold water reaches the core
    whole, stirred, dried, total = (3600 * float(slopes(wind, m, h, settings)[0]) for m, h in ((1.0, still), (1.0, sea), (moisture, sea), (moisture, here)))
    return {"sea": whole, "cooling": stirred - whole, "dryness": dried - stirred, "land": total - dried, "total": total}


def simulate(path: Path, wind: float, moisture: float, until: Optional[float] = None, settings: Settings = SETTINGS) -> Run:
    """Follow a storm along its path, from the first hour, with fourth-order Runge-Kutta steps of 10 minutes."""
    start, end = float(path.hours[0]), float(path.hours[-1] if until is None else until)
    n = int(round((end - start) * 3600 / STEP_S))
    v, m = max(wind, WEAKEST), float(np.clip(moisture, 0, 1))
    winds, wet = [v], [m]
    meets = [path.at(start + k * STEP_S / 7200) for k in range(2 * n + 1)]  # every half step
    for k in range(n):
        a, b, c = meets[2 * k : 2 * k + 3]
        slope = lambda v, m, here: slopes(max(v, WEAKEST), min(max(m, 0), 1), here, settings)  # noqa: E731
        k1 = slope(v, m, a)
        k2 = slope(v + STEP_S / 2 * k1[0], m + STEP_S / 2 * k1[1], b)
        k3 = slope(v + STEP_S / 2 * k2[0], m + STEP_S / 2 * k2[1], b)
        k4 = slope(v + STEP_S * k3[0], m + STEP_S * k3[1], c)
        v = max(v + STEP_S / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), WEAKEST)
        m = min(max(m + STEP_S / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]), 0), 1)
        winds.append(v)
        wet.append(m)
    return Run(start + np.arange(n + 1) * STEP_S / 3600, np.array(winds), np.array(wet))


def moisture_from_change(wind, change, here, settings: Settings = SETTINGS):
    """The core moisture that explains how fast the wind has been changing (m/s per hour).

    Moisture cannot be observed directly, so the recent past tells it, as in the paper's own tests.
    """
    vp = settings.potential * here["potential"] * (1 - here["land"])
    a = ocean(wind, here, settings)
    drag = 1 + (LAND_DRAG / settings.pace - 1) * here["land"]
    gain = a * BETA * vp**2 + drag * (EFFICIENCY + a * KAPPA) * wind**2
    return np.clip((change / 3600 / (RATE * settings.pace) + drag * wind**2) / gain, 0, 1) ** (1 / 3)


def moisture_from_humidity(humidity: float) -> float:
    """A first guess where there is no past: the paper's 1.2 times the relative humidity at 600 mb, at most 1."""
    return float(np.clip(1.2 * humidity, 0, 1))


def changed(path: Path, potential: float = 0.0, shear: float = 0.0, layer: Optional[float] = None) -> Path:
    """The same path with every value shifted, and the mixed layer so many times as deep: a what-if."""
    return replace(path, potential=np.maximum(path.potential + potential, 0), shear=np.maximum(path.shear + shear, 0),
                   layer=path.layer if layer is None else path.layer * layer)
