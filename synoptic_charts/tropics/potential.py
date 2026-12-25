"""Potential intensity: the strongest wind that the sea and the air above it can sustain.

The method is that of Bister and Emanuel (2002), with the tropical cyclone as a heat engine: warmed at the
sea surface, cooled at the outflow, with friction in the boundary layer turned back into heat. Whole maps of
columns are worked out together. Parcels rise reversibly, keeping their condensate. The heat capacity of
liquid water is the reduced value of Emanuel's own codes, 2500 J/(kg K); the true one would add about 3%.

The tests hold it to the tcpyPI package (Gilford 2021), which uses the same theory.
"""

from typing import NamedTuple

import numpy as np

DRY_HEAT, VAPOR_HEAT, LIQUID_HEAT = 1005.7, 1870.0, 2500.0  # J/(kg K)
VAPOR_GAS = 461.5  # J/(kg K)
DRY_GAS = 287.04
EPSILON = DRY_GAS / VAPOR_GAS
VAPORIZATION = 2.501e6  # J/kg, at 0 C
FREEZING = 273.15
EXCHANGE = 0.9  # ratio of the enthalpy to the drag coefficient
SURFACE = 0.8  # 10 m wind as a share of the gradient wind
TOP_HPA = 50.0


class Potential(NamedTuple):
    wind: np.ndarray  # m/s at 10 m
    pressure: np.ndarray  # hPa at the center
    outflow: np.ndarray  # K


def saturation(temperature):
    """Saturation vapor pressure over water, hPa."""
    c = temperature - FREEZING
    return 6.112 * np.exp(17.67 * c / (243.5 + c))


def mixing_ratio(vapor, pressure):
    return EPSILON * vapor / (pressure - vapor)


def heat_of(temperature):
    return VAPORIZATION + (VAPOR_HEAT - LIQUID_HEAT) * (temperature - FREEZING)


def density_temperature(temperature, total, vapor):
    return temperature * (1 + vapor / EPSILON) / (1 + total)


def entropy(temperature, ratio, pressure):
    """Of moist air per kg of dry air, J/K (Emanuel 1994, eq. 4.5.9)."""
    vapor = pressure * ratio / (EPSILON + ratio)
    humidity = np.minimum(vapor / saturation(temperature), 1)
    return ((DRY_HEAT + ratio * LIQUID_HEAT) * np.log(temperature) - DRY_GAS * np.log(pressure - vapor)
            + heat_of(temperature) * ratio / temperature - ratio * VAPOR_GAS * np.log(humidity))


def lift(temperature, ratio, start, pressure, guess):
    """Temperature and vapor of a parcel brought reversibly to other pressures, condensate kept.

    ``pressure`` and ``guess`` are (level, column); the rest is by column.
    """
    held = entropy(temperature, ratio, start)
    vapor = pressure * ratio / (EPSILON + ratio)
    log = np.log(vapor / 6.112)
    cloud = FREEZING + 243.5 * log / (17.67 - log)  # where the parcel would saturate at this pressure
    dry = held >= entropy(cloud, ratio, pressure)
    # Below cloud only the temperature changes.
    clear = cloud.copy()
    for _ in range(5):
        clear = clear + np.where(dry, (held - entropy(clear, ratio, pressure)) * clear / (DRY_HEAT + ratio * VAPOR_HEAT), 0)
    t = np.array(guess, dtype=float)
    for n in range(40):
        most = np.minimum(saturation(t), 0.6 * pressure)
        r = mixing_ratio(most, pressure)
        heat = heat_of(t)
        slope = (DRY_HEAT + ratio * LIQUID_HEAT + heat**2 * r / (VAPOR_GAS * t**2)) / t
        now = (DRY_HEAT + ratio * LIQUID_HEAT) * np.log(t) - DRY_GAS * np.log(pressure - most) + heat * r / t
        step = np.where(dry, 0, (0.3 if n < 2 else 1.0) * (held - now) / slope)
        t = np.maximum(t + np.clip(step, -40, 40), 120)
        if n > 2 and np.abs(step).max(initial=0) < 1e-4:
            break
    t = np.where(dry, clear, t)
    return t, np.where(dry, ratio, mixing_ratio(np.minimum(saturation(t), 0.6 * pressure), pressure))


def cape(parcel, ratio, start, temperature, ratios, pressure):
    """Convective available potential energy (J/kg) and the temperature where the parcel stops rising.

    The most work over all heights at which it could stop. ``pressure`` falls with height, by level only.
    """
    p = pressure[:, None] * np.ones_like(temperature)
    above = p <= start  # the parcel's own level counts
    warm, vapor = lift(parcel, ratio, start, np.where(above, p, start), np.where(above, temperature, parcel))
    around = density_temperature(temperature, ratios, ratios)
    excess = np.where(above, density_temperature(warm, ratio, vapor) - around, 0)
    # At the parcel's own pressure the surroundings lie between two levels.
    first = np.argmax(above, axis=0)
    column = np.arange(temperature.shape[1])
    under = np.maximum(first - 1, 0)
    share = np.where(first > 0, np.log(start / pressure[first]) / np.log(np.where(first > 0, pressure[under], 2 * pressure[first]) / pressure[first]), 0)
    beside = around[first, column] + share * (around[under, column] - around[first, column])
    air = temperature[first, column] + share * (temperature[under, column] - temperature[first, column])

    lower_b, lower_t, lower_p = density_temperature(parcel, ratio, ratio) - beside, air, np.array(start, dtype=float)
    work, best, stop = np.zeros_like(lower_t), np.zeros_like(lower_t), np.full_like(lower_t, np.nan)
    for k in range(len(pressure)):
        on = above[k]
        depth = np.where(on, np.log(lower_p / p[k]), 0)
        b = excess[k]
        ends = on & (lower_b > 0) & (b <= 0)
        part = np.where(ends, lower_b / np.where(ends, lower_b - b, 1), 0)
        peak = work + 0.5 * DRY_GAS * depth * part * lower_b
        better = ends & (peak > best)
        best = np.where(better, peak, best)
        stop = np.where(better, lower_t + part * (temperature[k] - lower_t), stop)
        work = work + 0.5 * DRY_GAS * depth * (lower_b + b)
        lower_b, lower_t, lower_p = (np.where(on, new, old) for new, old in ((b, lower_b), (temperature[k], lower_t), (p[k], lower_p)))
    better = (lower_b > 0) & (work > best)
    return np.where(better, work, best), np.where(better, lower_t, stop)


def potential_intensity(sea, sea_level, pressure, temperature, ratios, exchange: float = EXCHANGE, surface: float = SURFACE) -> Potential:
    """Potential intensity of many columns at once.

    Args:
        sea: Sea surface temperature, K, of any shape.
        sea_level: Sea-level pressure, hPa, of the same shape.
        pressure: Levels in hPa, falling with height.
        temperature, ratios: K and kg/kg, (level, *shape).

    Returns:
        NaN where the sea is missing or below 5 C.
    """
    pressure = np.asarray(pressure, dtype=float)
    if np.any(np.diff(pressure) >= 0):
        raise ValueError("Pressure must fall with height")
    sea = np.asarray(sea, dtype=float)
    shape = sea.shape
    keep = pressure >= TOP_HPA
    p = pressure[keep]
    t = np.asarray(temperature, dtype=float)[keep].reshape(len(p), -1)
    r = np.maximum(np.nan_to_num(np.asarray(ratios, dtype=float)[keep].reshape(len(p), -1)), 1e-7)
    level, warm = np.broadcast_to(np.asarray(sea_level, dtype=float), shape).ravel(), sea.ravel()
    wind, center, outflow = (np.full(warm.size, np.nan) for _ in range(3))
    good = np.flatnonzero((warm > FREEZING + 5) & np.isfinite(level) & np.isfinite(t).all(axis=0))
    if good.size:
        wind[good], center[good], outflow[good] = _solve(warm[good], level[good], p, t[:, good], r[:, good], exchange, surface)
    return Potential(wind.reshape(shape), center.reshape(shape), outflow.reshape(shape))


def _solve(sea, level, p, t, r, exchange, surface):
    lowest_t, lowest_r = t[0], r[0]
    around, _ = cape(lowest_t, lowest_r, np.full_like(sea, p[0]), t, r, p)
    mean = 0.5 * (density_temperature(lowest_t, lowest_r, lowest_r) + density_temperature(sea, *(mixing_ratio(saturation(sea), 1000.0),) * 2))
    center = np.full_like(sea, 970.0)
    done = np.zeros(sea.shape, bool)
    for n in range(60):
        start = np.minimum(center, 1000.0)
        # Air flowing in keeps its vapor as the pressure falls, so its mixing ratio rises.
        near = EPSILON * lowest_r * level / (start * (EPSILON + lowest_r) - lowest_r * level)
        inside, _ = cape(lowest_t, near, start, t, r, p)
        full = mixing_ratio(saturation(sea), start)
        saturated, outflow = cape(sea, full, start, t, r, p)
        mean = 0.5 * (density_temperature(lowest_t, lowest_r, lowest_r) + density_temperature(sea, full, full))
        ratio = sea / np.where(np.isfinite(outflow), outflow, lowest_t)
        gain = np.maximum(saturated - inside, 0)
        new = level * np.exp(-np.maximum(inside - around + 0.5 * exchange * ratio * gain, 0) / (DRY_GAS * mean))
        done = np.abs(new - center) < 0.05
        # Halfway steps later on settle columns that would swing between two answers.
        center = new if n < 20 else 0.5 * (center + new)
        if done.all():
            break
    # The eye turns as a solid body, near enough: its wind rises with the square of the distance.
    eye = level * np.exp(-np.maximum(inside - around + 0.75 * exchange * ratio * gain, 0) / (DRY_GAS * mean))
    wind = surface * np.sqrt(exchange * ratio * gain)
    bad = ~done | (center < 400)
    return np.where(bad, np.nan, wind), np.where(bad, np.nan, eye), np.where(bad, np.nan, outflow)
