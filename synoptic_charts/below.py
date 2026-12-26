"""What becomes of precipitation below the echoes: does it reach the ground, and as what.

Radar sees precipitation aloft. In dry air below, rain evaporates and snow sublimates, and
weak echoes never land. For a drop spectrum fixed by the rate R (Marshall and Palmer 1948),
the loss on the way down is the product of a part that depends on the air and one that depends on the rate:

    dR/dz = G(T, p) (1 - S) e(R),   so   F(R at the ground) = F(R aloft) - D,

    D = integral of G (1 - S) dz,   F(R) = integral of dR / e(R).

S is the relative humidity. D, the drying power of a column, belongs to the air alone. One pass
over the profile therefore gives the weakest echo that still lands, F(R) = D, and
what is left of any stronger one.

What evaporates also moistens and cools the air, toward its wet bulb. The water this takes is the
column's demand, in mm. So rain can begin above freezing and turn to ice.

Tried and dropped: adding up what evaporates from the echoes to moisten the model's air ahead of
time. The model already does this with its own precipitation, and counting it again made the call worse.
"""

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
from scipy.special import gamma

from .dynamics.diagnostics import DRY_AIR_GAS_CONSTANT
from .dynamics.sphere import GRAVITY
from .mixing import HEAT_CAPACITY, LATENT_HEAT, VAPOR_GAS_CONSTANT, saturation_vapor_pressure

FREEZING = 273.15
SUBLIMATION_HEAT = 2.834e6  # J/kg
VISCOSITY = 1.35e-5  # of air, m2/s
SCHMIDT = 0.6 ** (1 / 3)
HOUR = 3600.0


# ---- Loss of rain and snow in dry air

def _table(spectrum) -> Tuple[np.ndarray, np.ndarray]:
    """Rates (mm/h) and F for them, given (rate, loss) in kg/m2/s and per meter for a slope of the size spectrum."""
    slope = np.geomspace(1e6, 2e2, 1200)
    rate, loss = spectrum(slope)
    # Below the smallest rate, loss goes as a power of it, which integrates by hand.
    power = np.log(loss[1] / loss[0]) / np.log(rate[1] / rate[0])
    start = rate[0] / loss[0] / (1 - power)
    steps = np.diff(rate) * 0.5 * (1 / loss[1:] + 1 / loss[:-1])
    return np.r_[0, rate * HOUR], np.r_[0, start + np.r_[0, np.cumsum(steps)]]


def _rain(slope):
    """Marshall-Palmer drops, falling as Atlas and Ulbrich (1977): V = 386.6 D^0.67."""
    n0, a, b = 8e6, 386.6, 0.67
    rate = np.pi / 6 * 1000 * n0 * a * gamma(4 + b) / slope ** (4 + b)
    ventilated = 0.78 / slope**2 + 0.32 * SCHMIDT * np.sqrt(a / VISCOSITY) * gamma((5 + b) / 2) / slope ** ((5 + b) / 2)
    return rate, 2 * np.pi * n0 * ventilated


def _snow(slope):
    """Aggregates as in Wilson and Ballard (1999), m = 0.069 D^2 and V = 25.2 D^0.527, at -8 C.

    A flake exchanges vapor like a sphere of half its size (Westbrook et al. 2008).
    """
    n0, a, b = 2e6 * np.exp(0.12 * 8), 25.2, 0.527
    rate = 0.069 * n0 * a * gamma(3 + b) / slope ** (3 + b)
    ventilated = 0.65 / slope**2 + 0.44 * SCHMIDT * np.sqrt(a / VISCOSITY) * gamma((5 + b) / 2) / slope ** ((5 + b) / 2)
    return rate, 4 * np.pi * 0.25 * n0 * ventilated


RAIN, SNOW = _table(_rain), _table(_snow)


def left_over(rate, drying, table=RAIN):
    """Rate at the ground, mm/h, of a rate aloft."""
    return np.interp(np.interp(rate, *table) - drying, table[1], table[0], left=0)


def least_rate(drying, table=RAIN, landing=0.0):
    """The rate aloft of which ``landing`` is left, mm/h: with 0, the weakest that lands."""
    return np.interp(np.interp(landing, *table) + drying, table[1], table[0])


def rate_of(dbz, snow):
    """Liquid mm/h: Z = 200 R^1.6 for rain (Marshall and Palmer 1948), 120 S^2 for snow (Super and Holroyd 1998)."""
    z = 10 ** (np.asarray(dbz, dtype=float) / 10)
    return np.where(snow, np.sqrt(z / 120), (z / 200) ** (1 / 1.6))


def dbz_of(rate, snow):
    rate = np.maximum(rate, 1e-6)
    return 10 * np.log10(np.where(snow, 120 * rate**2, 200 * rate**1.6))


# ---- The air

def saturation_over_ice(kelvin):
    """hPa (Murray 1967)."""
    c = np.asarray(kelvin) - FREEZING
    return 6.1078 * np.exp(21.8746 * c / (c + 265.5))


def humidity_of(vapor, hpa):
    return 0.622 * vapor / (hpa - 0.378 * vapor)


def wet_bulb(kelvin, q, hpa):
    """Temperature that evaporating water into the air brings it to, K. Newton's method on the heat balance."""
    kelvin, q = np.asarray(kelvin, dtype=float), np.asarray(q, dtype=float)
    out = kelvin.copy()
    for _ in range(8):
        vapor = saturation_vapor_pressure(out)
        qs = humidity_of(vapor, hpa)
        slope = qs * 17.67 * 243.5 / (out - 29.65) ** 2 * hpa / (hpa - 0.378 * vapor)
        out = out - (HEAT_CAPACITY * (out - kelvin) + LATENT_HEAT * (qs - q)) / (HEAT_CAPACITY + LATENT_HEAT * slope)
    return np.minimum(out, kelvin)


def _conductance(kelvin, hpa, over_ice):
    """G: how fast vapor leaves for a given deficit, m s/kg. Heat conduction and vapor diffusion in series."""
    heat = np.where(over_ice, SUBLIMATION_HEAT, LATENT_HEAT)
    vapor = 100 * np.where(over_ice, saturation_over_ice(kelvin), saturation_vapor_pressure(kelvin))
    conductivity = 0.0243 + 7.3e-5 * (kelvin - FREEZING)
    diffusivity = 2.21e-5 * (kelvin / FREEZING) ** 1.94 * 1013.25 / hpa
    return 1 / (heat**2 / (conductivity * VAPOR_GAS_CONSTANT * kelvin**2) + VAPOR_GAS_CONSTANT * kelvin / (vapor * diffusivity))


@dataclass
class Air:
    """Columns from the surface up: level 0 is 2 m above ground. Levels below ground are NaN in height."""

    height: np.ndarray  # m above ground, (level, ...)
    pressure: np.ndarray  # hPa
    kelvin: np.ndarray
    q: np.ndarray  # kg/kg
    wet: np.ndarray  # wet-bulb temperature, K


def make_air(levels: Sequence[int], kelvin, humidity, surface_hpa, surface_kelvin, surface_q) -> Air:
    """From temperature (K) and relative humidity (percent, over water) on pressure levels, and the air at 2 m."""
    order = np.argsort(levels)[::-1]
    ps = np.asarray(surface_hpa, dtype=float)
    p = np.asarray(levels, dtype=float)[order].reshape(-1, *[1] * ps.ndim)
    t, rh = (np.asarray(a, dtype=float)[order] for a in (kelvin, humidity))
    p = np.concatenate([ps[None], np.broadcast_to(p, t.shape)])
    q = humidity_of(np.clip(rh, 0.5, 100) / 100 * saturation_vapor_pressure(t), p[1:])
    t, q = np.concatenate([np.broadcast_to(surface_kelvin, ps.shape)[None], t]), np.concatenate([np.broadcast_to(surface_q, ps.shape)[None], q])
    q = np.minimum(q, humidity_of(saturation_vapor_pressure(t), p))
    z = np.empty(t.shape)
    z[0] = 0
    last_z, last_t, last_p = z[0], t[0], p[0]
    for k in range(1, len(z)):
        # A level within 3 hPa of the surface adds nothing.
        under = p[k] > ps - 3
        step = DRY_AIR_GAS_CONSTANT * 0.5 * (t[k] + last_t) * 1.005 / GRAVITY * np.log(last_p / p[k])
        z[k] = np.where(under, np.nan, last_z + step)
        last_z, last_t, last_p = (np.where(under, a, b) for a, b in ((last_z, z[k]), (last_t, t[k]), (last_p, p[k])))
    return Air(z, p, t, q, wet_bulb(t, q, p))


STEP_M = 100.0  # layers for the sums
# Precipitation is followed down from here. On past dates 3 km judged best which echoes land, against 2 or
# 4 km, or starting from the moistest level (evaluation/ground.py).
TOP_M = 3000.0


@dataclass
class Column:
    """What a column does to precipitation falling through it. Everything has the shape of the map."""

    drying_snow: np.ndarray  # D of the part where it falls as snow
    drying_rain: np.ndarray  # D of the part below the melting level
    demand: np.ndarray  # mm of water to bring the air to its wet bulb
    # Melting energy aloft, freezing energy below it, and energy of warm air next to the ground, J/kg, then
    # the temperature at 2 m, C: for the air as it is, and once it has cooled to its wet bulb.
    now: np.ndarray  # (4, ...)
    cooled: np.ndarray

    def between(self, other: "Column", part) -> "Column":
        """Straight lines in time, from this one to a later one."""
        return Column(*(getattr(self, f) * (1 - part) + getattr(other, f) * part for f in FIELDS))


FIELDS = ("drying_snow", "drying_rain", "demand", "now", "cooled")


def layers(air: Air, top_m: float = TOP_M):
    """The profiles on even layers, (layer, ...): pressure, temperature, q and wet bulb."""
    middle = (np.arange(int(top_m / STEP_M)) + 0.5) * STEP_M
    shape = air.kelvin.shape[1:]
    out = [np.empty((middle.size, *shape)) for _ in range(4)]
    fields = (np.log(air.pressure), air.kelvin, air.q, air.wet)
    known = np.isfinite(air.height)
    # Walk up the levels; each layer takes the pair of levels around it.
    low_z = np.zeros(shape)
    low = [f[0] for f in fields]
    done = np.zeros((middle.size, *shape), bool)
    tall = middle.reshape(-1, *[1] * len(shape))
    for k in range(1, len(air.height)):
        z = np.where(known[k], air.height[k], low_z)
        inside = ~done & (tall <= z)
        with np.errstate(divide="ignore", invalid="ignore"):
            part = np.where(z > low_z, (tall - low_z) / (z - low_z), 0)
        for o, f, a in zip(out, fields, low):
            np.copyto(o, a + part * (np.where(known[k], f[k], a) - a), where=inside)
        done |= inside
        low = [np.where(known[k], f[k], a) for f, a in zip(fields, low)]
        low_z = z
    for o, a in zip(out, low):
        np.copyto(o, np.broadcast_to(a, o.shape), where=~done)
    out[0] = np.exp(out[0])
    return out


def _melt_and_freeze(celsius) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Energies of Bourgouin (2000) from layers, lowest first, J/kg: to melt a flake aloft, to
    freeze it again below, and of the warm air next to the ground, if there is cold air between.

    Without cold air below the warm layer, all of its energy is in the first."""
    energy = GRAVITY * celsius / FREEZING * STEP_M
    warm = celsius > 0
    ground = np.logical_and.accumulate(warm, axis=0)  # warm all the way from the ground
    near = np.where(ground, energy, 0).sum(axis=0)
    aloft = warm & ~ground
    # Cold air counts for freezing only with warm air above it.
    covered = np.logical_or.accumulate(aloft[::-1], axis=0)[::-1]
    melt = np.where(aloft, energy, 0).sum(axis=0)
    freeze = -np.where(covered & ~warm, energy, 0).sum(axis=0)
    single = melt <= 0
    return np.where(single, near, melt), freeze, np.where(single, 0, near)


def examine(air: Air, top_m: float = TOP_M) -> Column:
    """The drying power, demand and energies of columns."""
    p, t, q, wet = layers(air, top_m)
    saturated = humidity_of(saturation_vapor_pressure(t), p)
    s_water = np.clip(q / saturated, 0, 1)
    ice = saturation_over_ice(t) / saturation_vapor_pressure(t)
    s_ice = np.clip(s_water / ice, 0, 1)
    warm = wet > FREEZING
    melted = np.logical_or.accumulate(warm[::-1], axis=0)[::-1]  # some warm air at or above here
    snow, rain = (STEP_M * _conductance(t, p, over) * (1 - s) for over, s in ((True, s_ice), (False, s_water)))
    mass = 100 * p / (DRY_AIR_GAS_CONSTANT * t) * STEP_M  # of air in the layer, kg/m2
    missing = np.maximum(humidity_of(saturation_vapor_pressure(wet), p) - q, 0)
    now, cooled = (np.stack([*_melt_and_freeze(a - FREEZING), ground[0] - FREEZING]) for a, ground in ((t, air.kelvin), (wet, air.wet)))
    return Column(np.where(melted, 0, snow).sum(axis=0), np.where(melted, rain, 0).sum(axis=0),
                  (mass * missing).sum(axis=0), now, cooled)


# Median cooling toward the wet bulb 2 to 3 hours after precipitation began, at airports (evaluation/ground.py).
COOLED = 2 / 3
RAIN_KIND, FREEZING_KIND, SLEET_KIND, SNOW_KIND = 0, 1, 2, 3
KINDS = ("rain", "freezing rain", "sleet", "snow")


def kinds(column: Column, cooled=1.0) -> np.ndarray:
    """Type at the ground after Bourgouin (2000), as an index into KINDS.

    Args:
        cooled: How far evaporation has cooled the air: 0 as it is, 1 to its wet bulb.
    """
    melt, freeze, near, surface = column.now * (1 - cooled) + column.cooled * cooled
    out = np.full(melt.shape, SNOW_KIND)
    single = (freeze <= 0) & (near <= 0)
    out = np.where(single & (melt >= 9.4), RAIN_KIND, out)
    double = ~single & (melt >= 2)
    out = np.where(double, np.where(freeze > 56 + 0.66 * melt, SLEET_KIND, np.where(surface > 0, RAIN_KIND, FREEZING_KIND)), out)
    out = np.where(near > 9.4, RAIN_KIND, out)
    # However thin the cold air at the ground, rain freezes on what it touches.
    return np.where((out == RAIN_KIND) & (surface <= 0), FREEZING_KIND, out)


def least_echo(column: Column) -> np.ndarray:
    """The weakest echo of which anything lands, dBZ."""
    return dbz_of(least_rate(column.drying_snow, SNOW, least_rate(column.drying_rain, RAIN)), kinds(column) == SNOW_KIND)


def landing(column: Column, dbz) -> Tuple[np.ndarray, np.ndarray]:
    """Rates aloft and at the ground, mm/h of liquid, for echoes of a strength."""
    aloft = rate_of(dbz, kinds(column) == SNOW_KIND)
    return aloft, left_over(left_over(aloft, column.drying_snow, SNOW), column.drying_rain, RAIN)


def shifted(column: Column, celsius, wet) -> Column:
    """With the temperature and the wet bulb at 2 m moved by so many C, as airports suggest. The air above stays as it was."""
    now, cooled = column.now.copy(), column.cooled.copy()
    now[3] += celsius
    cooled[3] = np.minimum(cooled[3] + wet, now[3])
    return Column(column.drying_snow, column.drying_rain, column.demand, now, cooled)


# Chance that rain beginning in air above freezing brings snow, sleet or freezing rain within 3 hours, fitted on winter dates
# before July 2024 (evaluation/ground.py): a constant, then weights of the wet bulb at 2 m (C), of the logs of 1 + the energy
# of all warm air (J/kg) once it has cooled and as it is, and of how much warmer than the model airports around have the air and
# its wet bulb (C); then the same without airports.
ICE_WITH_AIRPORTS = (2.155, -0.267, -0.350, -0.390, -0.301, -0.444)
ICE_WITHOUT = (1.933, -0.245, -0.339, -0.396)


def would_rain(column: Column) -> np.ndarray:
    """Where it would fall as rain, in air above freezing, if evaporation did not cool it."""
    return (kinds(column, 0) == RAIN_KIND) & (column.now[3] > 0)


def ice_signs(column: Column) -> np.ndarray:
    """What the chance of ice goes by, (sign, ...), for the model's own air."""
    return np.stack([column.cooled[3], np.log1p(column.cooled[0] + column.cooled[2]), np.log1p(column.now[0] + column.now[2])])


def chance_of_ice(column: Column, off=None) -> np.ndarray:
    """0 to 1; NaN where the model would not have rain to begin with, or its air is unknown.

    Args:
        off: How much warmer airports have the air and its wet bulb at 2 m, C, (2, ...); None without airports.
    """
    signs = ice_signs(column)
    weights = ICE_WITHOUT if off is None else ICE_WITH_AIRPORTS
    total = weights[0] + sum(w * s for w, s in zip(weights[1:], signs if off is None else [*signs, *off]))
    return np.where(would_rain(column) & np.isfinite(total), 1 / (1 + np.exp(-np.clip(total, -40, 40))), np.nan)
