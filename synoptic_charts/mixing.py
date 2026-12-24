"""How much of the low-level wind could mix down to the surface.

Air from the surface rises until its surroundings are 0.5 K warmer (in virtual
potential temperature, Tv). The strongest wind in that layer is what mixing could
carry down.

How good it is. In eight New York and New England windstorms that played no part
in choosing the method, its average error was 7.9 kt, against 9.2 kt for the GFS
model's own gust. The gain is largest with a strong jet and absent with a modest
one (evaluation/storms.py). Eight in ten observed peaks fell between OBSERVED_BELOW
under and OBSERVED_ABOVE over the estimate.

What was dropped. A second estimate let shear deepen the layer to where the bulk
Richardson number passes 0.25. In strong wind that test is nearly always met, and
it averaged about 40 kt too high with 60 kt or more aloft.

Cloud. Saturated air that is lifted releases latent heat, so the part of the
increase in Tv that follows a moist adiabat offers no resistance. That part is
subtracted first, in proportion to the cloudy share of
each layer (``latent_allowance``). Where the air is dry, nothing changes.

``profile.js`` repeats the calculation for the place a reader taps, and the
tests hold the two together.
"""

import base64
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np

from .dynamics.diagnostics import DRY_AIR_GAS_CONSTANT, KAPPA
from .dynamics.sphere import GRAVITY

EXCESS_K = 0.5
CLOUD_HUMIDITY = 90.0  # percent; cloud starts to form within a grid cell above this
LATENT_HEAT = 2.5e6  # J/kg
HEAT_CAPACITY = DRY_AIR_GAS_CONSTANT / KAPPA  # J/(kg K)
VAPOR_GAS_CONSTANT = 461.5
TOP_M = 3000.0  # nothing above this is considered
JET_TOP_M = 1500.0  # "aloft" means the strongest wind below this
KNOTS = 1.943844
# Observed peak less estimate, 10th and 90th percentiles over the eight test storms, kt.
OBSERVED_BELOW, OBSERVED_ABOVE = 11, 12
TESTED_JET_KT = 35  # those storms were scored only with at least this much wind aloft

# Pressure levels published by each model, hPa.
LEVELS = {
    "GFS": [1000, 975, 950, 925, 900, 850, 800, 750, 700, 650],
    "ECMWF": [1000, 925, 850, 700, 600],
}


@dataclass
class Columns:
    """Profiles above ground. Level 0 is the surface: 2 m air, 10 m wind."""

    lat: np.ndarray
    lon: np.ndarray
    height: np.ndarray  # m above ground, (level, lat, lon); NaN below ground
    theta_v: np.ndarray  # K
    u: np.ndarray  # m/s
    v: np.ndarray
    humidity: np.ndarray  # relative, percent
    allowance: np.ndarray  # K; the rise in theta_v that condensation makes free
    gust: Optional[np.ndarray] = None  # the model's own, m/s
    cape: Optional[np.ndarray] = None  # J/kg
    cloud: Optional[np.ndarray] = None  # percent of the sky


@dataclass
class Mixed:
    """What the mixing calculation gives at each place."""

    depth: np.ndarray  # m
    wind: np.ndarray  # strongest wind in that layer, m/s
    jet: np.ndarray  # strongest wind below JET_TOP_M, m/s
    jet_height: np.ndarray  # m
    warming: np.ndarray  # surface warming for mixing to reach the jet, K
    dry_warming: np.ndarray  # the same, if condensation is ignored


def saturation_vapor_pressure(kelvin):
    """Over water, hPa (Bolton 1980)."""
    c = np.asarray(kelvin) - 273.15
    return 6.112 * np.exp(17.67 * c / (c + 243.5))


def relative_humidity(q, kelvin, hpa):
    vapor = q * hpa / (0.622 + 0.378 * q)
    return np.clip(100 * vapor / saturation_vapor_pressure(kelvin), 0, 100)


def moist_theta_v_gradient(kelvin, hpa):
    """Rise of theta_v with height along a moist adiabat, K/m. Condensate rains out."""
    vapor = saturation_vapor_pressure(kelvin)
    r = 0.622 * vapor / (hpa - vapor)
    dry = GRAVITY / HEAT_CAPACITY
    moist = GRAVITY * (1 + LATENT_HEAT * r / (DRY_AIR_GAS_CONSTANT * kelvin)) / (
        HEAT_CAPACITY + LATENT_HEAT**2 * r / (VAPOR_GAS_CONSTANT * kelvin**2)
    )
    theta = kelvin * (1000 / hpa) ** KAPPA
    # Warming by latent heat, less the vapor lost: dq = -(cp / L)(dry - moist) dz.
    return theta * (dry - moist) * ((1 + 0.608 * r) / kelvin - 0.608 * HEAT_CAPACITY / LATENT_HEAT)


def cloud_fraction(humidity):
    """Cloudy share of a grid cell from its mean relative humidity (Sundqvist 1989)."""
    clear = np.clip((100.0 - np.asarray(humidity)) / (100.0 - CLOUD_HUMIDITY), 0, 1)
    return 1 - np.sqrt(clear)


def latent_allowance(height, kelvin, hpa, humidity):
    """Rise in theta_v above the surface that cloudy air does not resist, K."""
    rate = cloud_fraction(humidity) * moist_theta_v_gradient(kelvin, hpa)
    out = np.zeros(height.shape)
    last_z, last_rate, total = height[0], rate[0], np.zeros(height.shape[1:])
    for k in range(1, height.shape[0]):
        valid = np.isfinite(height[k])
        step = np.where(valid, 0.5 * (rate[k] + last_rate) * (height[k] - last_z), 0)
        total = total + step
        out[k] = np.where(valid, total, np.nan)
        last_z, last_rate = np.where(valid, height[k], last_z), np.where(valid, rate[k], last_rate)
    return out


def make_columns(
    lat, lon, levels: Sequence[int],
    height, temperature, q, u, v,
    surface: Mapping[str, np.ndarray],
) -> Columns:
    """Assemble profiles from pressure-level and surface fields.

    Args:
        levels: Pressure levels in hPa, matching the first axis of the fields.
        height, temperature, q, u, v: (level, lat, lon), in m, K, kg/kg, m/s.
        surface: "pressure" (Pa), "temperature" (2 m, K), "q" (2 m, kg/kg),
            "u" and "v" (10 m, m/s); optionally "gust" (m/s), "cape" and "cloud".
    """
    order = np.argsort(levels)[::-1]
    p = np.asarray(levels, dtype=float)[order]
    height, temperature, q, u, v = (np.asarray(a, dtype=float)[order] for a in (height, temperature, q, u, v))
    ps = np.asarray(surface["pressure"], dtype=float) / 100

    # Height above ground from the hypsometric equation, starting at the surface:
    # it needs no terrain file, and stays consistent with the model's pressure.
    tv = temperature * (1 + 0.608 * q)
    tv_below = np.broadcast_to(surface["temperature"] * (1 + 0.608 * surface["q"]), ps.shape)
    p_below, z = ps, np.zeros(ps.shape)
    above_ground = np.empty(height.shape)
    for k in range(p.size):
        below = p[k] >= ps - 1
        step = DRY_AIR_GAS_CONSTANT * 0.5 * (tv[k] + tv_below) / GRAVITY * np.log(p_below / p[k])
        level = z + step
        above_ground[k] = np.where(below, np.nan, level)
        z = np.where(below, z, level)
        tv_below = np.where(below, tv_below, tv[k])
        p_below = np.where(below, p_below, p[k])

    # A level closer to the ground than the 10 m wind adds nothing.
    valid = above_ground > 20
    exner = (1000 / p[:, None, None]) ** KAPPA

    def stack(bottom, values):
        return np.concatenate([np.asarray(bottom, dtype=float)[None], np.where(valid, values, np.nan)])

    z = stack(np.full(ps.shape, 10.0), above_ground)
    humidity = stack(relative_humidity(surface["q"], surface["temperature"], ps),
                     relative_humidity(q, temperature, p[:, None, None]))
    pressure = np.concatenate([ps[None], np.broadcast_to(p[:, None, None], temperature.shape)])
    allowance = latent_allowance(z, stack(surface["temperature"], temperature), pressure, humidity)
    return Columns(
        np.asarray(lat, dtype=float), np.asarray(lon, dtype=float), z,
        stack(surface["temperature"] * (1 + 0.608 * surface["q"]) * (1000 / ps) ** KAPPA, tv * exner),
        stack(surface["u"], u), stack(surface["v"], v),
        humidity, allowance, surface.get("gust"), surface.get("cape"), surface.get("cloud"),
    )


def _layer(z, speed, measure, limit):
    """Depth of, and strongest wind in, the layer below where measure passes limit."""
    depth, wind = np.full(z.shape[1:], np.nan), speed[0].copy()
    last_m, last_z, last_speed = np.zeros(depth.shape), z[0].copy(), speed[0].copy()
    done = np.zeros(depth.shape, dtype=bool)
    for k in range(1, z.shape[0]):
        valid = np.isfinite(z[k])
        zk, sk, mk = (np.where(valid, a, 0.0) for a in (z[k], speed[k], measure[k]))
        open_ = valid & ~done
        crosses = open_ & (mk > limit)
        with np.errstate(divide="ignore", invalid="ignore"):
            part = np.clip(np.where(crosses, (limit - last_m) / (mk - last_m), 0), 0, 1)
        top = last_z + part * (zk - last_z)
        over = open_ & ~crosses & (zk > TOP_M)
        depth = np.where(crosses, np.minimum(top, TOP_M), np.where(over, TOP_M, depth))
        wind = np.where(crosses, np.maximum(wind, last_speed + part * (sk - last_speed)), wind)
        wind = np.where(open_ & ~crosses & ~over, np.maximum(wind, sk), wind)
        done |= crosses | over
        last_m, last_z, last_speed = (np.where(valid, a, b) for a, b in ((mk, last_m), (zk, last_z), (sk, last_speed)))
    return np.where(np.isnan(depth), np.minimum(last_z, TOP_M), depth), wind


def mix(columns: Columns, warming: float = 0.0) -> Mixed:
    """Depth and strength of mixing, optionally with a warmer surface."""
    z = columns.height
    # Levels below ground must not count, whatever values they hold.
    dry_theta = np.where(np.isfinite(z), columns.theta_v, np.nan)
    theta = dry_theta - columns.allowance
    speed = np.hypot(columns.u, columns.v)
    base = theta[0] + warming
    difference = theta - base
    difference[0] = 0
    depth, wind = _layer(z, speed, difference, EXCESS_K)

    # Strongest wind in the lowest JET_TOP_M, and the most stable air below it.
    near = np.where(np.isfinite(z) & (z <= JET_TOP_M), speed, -np.inf)
    level = near.argmax(axis=0)[None]

    def needed(profile):
        warmest = np.fmax.accumulate(profile - profile[0], axis=0)
        return np.maximum(np.take_along_axis(warmest, level, 0)[0] - EXCESS_K, 0)

    return Mixed(depth, wind, np.take_along_axis(speed, level, 0)[0], np.take_along_axis(z, level, 0)[0],
                 needed(theta), needed(dry_theta))


def pack_columns(columns: Columns, region: dict, coarse_levels: bool, most: int = 6000) -> dict:
    """Encode the profiles inside a region for the page."""
    west, east, south, north = region["extent"]
    rows = np.flatnonzero((columns.lat >= south - 0.5) & (columns.lat <= north + 0.5))
    cols = np.flatnonzero((columns.lon >= west - 0.5) & (columns.lon <= east + 0.5))
    stride = int(np.ceil(np.sqrt(rows.size * cols.size / most)))
    rows, cols = rows[::stride], cols[::stride]
    index = np.ix_(rows, cols)

    def encode(values, scale, offset=0.0):
        scaled = np.rint((np.asarray(values, dtype=float) - offset) * scale)
        whole = np.where(np.isfinite(scaled), np.clip(scaled, -32000, 32000), -32768).astype("<i2")
        return base64.b64encode(np.ascontiguousarray(whole).tobytes()).decode()

    def cut(field):
        return np.stack([level[index] for level in field])

    packed = {
        "lat": [round(float(x), 3) for x in columns.lat[rows]],
        "lon": [round(float(x), 3) for x in columns.lon[cols]],
        "levels": int(columns.height.shape[0]), "coarse": coarse_levels,
        "z": encode(cut(columns.height), 1), "theta": encode(cut(columns.theta_v), 100, 300),
        "u": encode(cut(columns.u), 100), "v": encode(cut(columns.v), 100), "rh": encode(cut(columns.humidity), 10),
        "allowance": encode(cut(columns.allowance), 100),
    }
    for name in ("gust", "cape"):
        field = getattr(columns, name)
        packed[name] = None if field is None else encode(field[index], 100 if name == "gust" else 1)
    return packed
