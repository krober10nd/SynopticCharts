"""The weather at one place, day by day, and what is behind it.

Everything comes from the times already prepared for the maps, so nothing more is
downloaded and the words match the charts. A day's icon shows whatever affects
people most. Its blurb is assembled from computed numbers; no language model.

Precipitation type follows Bourgouin (2000): the energy available to melt a
falling flake, and to freeze the drop again below, from the wet-bulb profile.
"""

import json
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone, tzinfo
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calculations.features import find_closed_minima
from .dynamics.diagnostics import DRY_AIR_GAS_CONSTANT, KAPPA
from .dynamics.sphere import GRAVITY
from .explain import SPECS, _distance_km
from .severe import CAPPED, ORGANIZED_KT, SOME_CAPE, SUPERCELL_KT, TURNING
from .frames import restore
from .mixing import KNOTS, LEVELS, saturation_vapor_pressure

FREEZING = 273.15
NEAR_KM = 200.0  # the dynamics are looked at this far around the place
SYSTEM_KM = {"L": 700.0, "H": 900.0}  # how far away a low or high is still mentioned
# The mixing estimate beat the model's own gust only with at least this much wind aloft.
MIXING_JET_KT = 50

# Levels that count as affecting people. Local National Weather Service criteria differ.
GUST_KT, STRONG_GUST_KT = 40, 50
COLD_C, HOT_C = -26.0, 37.8  # as felt: about -15 and 100 degrees Fahrenheit
HEAVY_RAIN_MM, SNOW_MM, ICE_MM, WET_MM = 25.0, 2.5, 0.25, 1.0  # a day, as liquid
STORM_CAPE = 500.0  # J/kg, while it is raining
STORM_KM = 40.0  # a thunderstorm this close counts as here
SEVERE_POTENTIAL = 500.0  # m2/s2; instability and shear together, before the day's words mention organized storms

KINDS = ("rain", "snow", "sleet", "freezing rain")


# ---------------------------------------------------------------- one place, one time


def wet_bulb(celsius, humidity):
    """Stull (2011), degrees Celsius; humidity in percent."""
    t, rh = np.asarray(celsius, dtype=float), np.clip(humidity, 5, 100)
    tw = (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331)
          + 0.00391838 * rh**1.5 * np.arctan(0.023101 * rh) - 4.686035)
    return np.minimum(tw, t)  # the fit can pass the air temperature near saturation


def profile_temperature(model: str, height, theta_v, humidity) -> Tuple[np.ndarray, np.ndarray]:
    """Air temperature (K) and pressure (hPa) of a stored profile, surface first.

    Surface pressure is not stored; it follows from the first level above ground.
    """
    pressure = np.array([np.nan, *sorted(LEVELS[model], reverse=True)])
    first = 1 + int(np.argmax(np.isfinite(height[1:])))
    above = theta_v[first] * (pressure[first] / 1000) ** KAPPA
    surface = 1000.0
    for _ in range(8):
        mean = 0.5 * (above + theta_v[0] * (surface / 1000) ** KAPPA)
        surface = pressure[first] * np.exp(GRAVITY * height[first] / (DRY_AIR_GAS_CONSTANT * mean))
    pressure[0] = surface
    virtual = theta_v * (pressure / 1000) ** KAPPA
    kelvin = virtual.copy()
    for _ in range(4):
        vapor = humidity / 100 * saturation_vapor_pressure(kelvin)
        kelvin = virtual / (1 + 0.608 * 0.622 * vapor / (pressure - 0.378 * vapor))
    return kelvin, pressure


def precipitation_kind(height, wet) -> str:
    """Rain, snow, sleet or freezing rain, from a wet-bulb profile in degrees Celsius."""
    ok = np.isfinite(height) & np.isfinite(wet)
    z = np.arange(0.0, height[ok].max() + 1, 25.0)
    t = np.interp(z, height[ok], wet[ok])
    warm = t > 0
    if not warm.any():
        return "snow"
    energy = GRAVITY * t / FREEZING * 25.0  # J/kg in each layer
    top = np.flatnonzero(warm)[-1]
    if warm[: top + 1].all():
        return "snow" if energy[: top + 1].sum() < 9.4 else "rain"  # the middle of the uncertain range
    # A warm layer with cold air below it: what melts, and what freezes again.
    cold = np.flatnonzero(~warm[: top + 1])[-1]
    melt = energy[cold + 1 : top + 1].sum()
    below = np.flatnonzero(warm[:cold])
    bottom = below[-1] + 1 if below.size else 0
    freeze = -energy[bottom : cold + 1].sum()
    if bottom and energy[:bottom].clip(0).sum() > 9.4:
        return "rain"
    if melt < 2:
        return "snow"
    if freeze > 56 + 0.66 * melt:
        return "sleet"
    # Drops freeze on contact only where the surface itself is below freezing.
    return "rain" if warm[0] else "freezing rain"


def feels_like(celsius, wind_kt, humidity):
    """National Weather Service wind chill or heat index, in degrees Celsius."""
    f, mph = celsius * 1.8 + 32, wind_kt * 1.15078
    chill = 35.74 + 0.6215 * f - 35.75 * mph**0.16 + 0.4275 * f * mph**0.16
    r = humidity
    heat = (-42.379 + 2.04901523 * f + 10.14333127 * r - 0.22475541 * f * r - 6.83783e-3 * f**2 - 5.481717e-2 * r**2
             + 1.22874e-3 * f**2 * r + 8.5282e-4 * f * r**2 - 1.99e-6 * f**2 * r**2)
    return (np.where((f <= 50) & (mph >= 3), chill, np.where(f >= 80, heat, f)) - 32) / 1.8


@dataclass
class Moment:
    """One forecast time at one place."""

    lead: int
    valid: datetime  # UTC
    temperature: float  # degrees Celsius
    feels: float
    wind: float  # kt, 10 m
    gust: float  # kt
    jet: float  # kt, strongest in the lowest 1500 m
    cloud: float  # 0 to 1
    cape: float
    precipitation: float  # mm over the last `hours`
    hours: int
    kind: str
    advection: float  # average 850 mb temperature advection near the place, K per 6 h
    dynamics: Dict[str, float]  # the stronger parts of each map near the place, in its own units
    sinking: float  # the same for sinking air, positive
    parts: Tuple[float, float]  # vorticity and temperature advection, where the forcing for rising air is strongest
    systems: List[Tuple[str, float, float, float]] = field(default_factory=list)  # "L" or "H", km, bearing, hPa
    severe: Dict[str, float] = field(default_factory=dict)  # ingredients where they overlap most within STORM_KM; kt


def bearing(lat1, lon1, lat2, lon2) -> float:
    """Direction from the first place to the second, degrees clockwise from north."""
    a, b, d = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return float(np.degrees(np.arctan2(np.sin(d) * np.cos(b), np.cos(a) * np.sin(b) - np.sin(a) * np.cos(b) * np.cos(d))) % 360)


def at_the_ground(model: str, column: Dict[str, np.ndarray], gust, cape, rain, mixed: float, jet: float) -> dict:
    """The parts of a ``Moment`` that people feel, from one profile. Past forecasts are read by this too.

    Args:
        column: "height", "theta_v", "humidity", "u" and "v", surface first.
        gust: The model's own, m/s, or None.
        rain: mm, or None.
        mixed, jet: kt.
    """
    kelvin, _ = profile_temperature(model, column["height"], column["theta_v"], column["humidity"])
    celsius = kelvin - FREEZING
    wind = float(np.hypot(column["u"][0], column["v"][0])) * KNOTS
    own = None if gust is None or not np.isfinite(gust) else float(gust) * KNOTS
    return {
        "temperature": float(celsius[0]), "wind": wind, "jet": jet,
        "feels": float(feels_like(float(celsius[0]), wind, float(column["humidity"][0]))),
        "gust": max(wind, mixed if own is None or jet >= MIXING_JET_KT else own),
        "cape": 0.0 if cape is None or not np.isfinite(cape) else float(cape),
        "precipitation": 0.0 if rain is None or not np.isfinite(rain) else float(rain),
        "kind": precipitation_kind(column["height"], wet_bulb(celsius, column["humidity"])),
    }


@lru_cache(maxsize=2000)
def read_moment(path: str, lat: float, lon: float) -> Optional[Moment]:
    """Read one stored time at a place. Only what is needed is unpacked."""
    with np.load(Path(path)) as file:
        about = json.loads(str(file["about"]))
        scales = about["scales"]
        if "columns/height" not in scales or "surface/mslp" not in scales:
            return None
        lats, lons = file["lat"], file["lon"]
        i, j = int(np.argmin(np.abs(lats - lat))), int(np.argmin(np.abs(lons - lon)))
        # A box wide enough for the averages, and a wider one for highs and lows.
        def box(km):
            tall = km / 111.2
            wide = tall / np.cos(np.radians(lat))
            rows = np.flatnonzero(np.abs(lats - lat) <= tall)
            cols = np.flatnonzero(np.abs(lons - lon) <= wide)
            return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)

        def get(name, *where):
            return restore(file[name][(..., *where)], *scales[name]) if name in scales else None

        column = {n: get(f"columns/{n}", i, j) for n in ("height", "theta_v", "humidity", "u", "v")}
        gust, cape, cloud = (get(f"columns/{n}", i, j) for n in ("gust", "cape", "cloud"))
        mixed, jet = float(get("mixed/wind", i, j)) * KNOTS, float(get("mixed/jet", i, j)) * KNOTS
        rain = get("surface/precipitation", i, j)
        near = box(NEAR_KM)
        close = _distance_km(*np.meshgrid(lats[near[0]], lons[near[1]], indexing="ij"), lat, lon) <= NEAR_KM
        dynamics, advection, sinking, parts = {}, float("nan"), 0.0, (0.0, 0.0)
        for spec in SPECS:
            values = get(f"{spec.key}/total", *near)[close] * spec.scale
            some = np.isfinite(values).any()
            # Ascent and descent lie side by side, so an average would cancel them.
            dynamics[spec.key] = float(np.nanpercentile(values, 90)) if some else float("nan")
            if spec.key == "temperature_advection" and some:
                advection = float(np.nanmean(values))
            if spec.key == "ascent" and some:
                sinking = -float(np.nanpercentile(values, 10))
                strongest = values >= dynamics["ascent"]
                parts = tuple(float(np.nanmean((get(f"ascent/term/{name}", *near)[close] * spec.scale)[strongest]))
                              for name in ("Vorticity advection", "Temperature advection"))
        severe = {}
        if "storms/potential" in scales:
            around = box(STORM_KM)
            here = _distance_km(*np.meshgrid(lats[around[0]], lons[around[1]], indexing="ij"), lat, lon) <= STORM_KM
            potential, unstable = get("storms/potential", *around), get("storms/cape", *around)
            potential = np.where(here & (unstable >= SOME_CAPE), potential, np.nan)
            if np.isfinite(potential).any():
                at = np.unravel_index(np.nanargmax(potential), potential.shape)
                severe = {"potential": float(potential[at]), "cape": float(unstable[at]), "shear": float(get("storms/shear", *around)[at]) * KNOTS,
                          "helicity": float(get("storms/helicity", *around)[at])}
                held = get("storms/inhibition", *around)
                if held is not None:
                    severe["inhibition"] = float(held[at])
        # Wider than is mentioned, since a center counts only if its isobar closes.
        wide = box(2 * max(SYSTEM_KM.values()))
        pressure, y, x = get("surface/mslp", *wide), lats[wide[0]], lons[wide[1]]
    systems = []
    for letter, sign in (("L", 1), ("H", -1)):
        for a, b in find_closed_minima(sign * pressure, y, x, 2.0):
            km = float(_distance_km(lat, lon, y[a], x[b]))
            if km <= SYSTEM_KM[letter]:
                systems.append((letter, km, bearing(lat, lon, y[a], x[b]), float(pressure[a, b])))

    ground = at_the_ground(about["model"], column, gust, cape, rain, mixed, jet)
    if cloud is None or not np.isfinite(cloud):
        # Estimate it from humidity, which misses anything above the profile.
        part = 1 - np.sqrt(np.clip((100 - column["humidity"][1:]) / 20, 0, 1))
        cloud = 100 * (1 - np.nanprod(np.where(np.isfinite(part), 1 - part, 1)))
    return Moment(
        lead=about["lead"], valid=datetime.fromisoformat(about["cycle"]) + timedelta(hours=about["lead"]),
        cloud=float(cloud) / 100, hours=about["hours"], advection=advection, dynamics=dynamics, sinking=sinking,
        parts=parts, systems=systems, severe=severe, **ground)


# ---------------------------------------------------------------- days


@dataclass
class Units:
    metric: bool = False

    def temperature(self, c):
        return f"{round(c) if self.metric else round(c * 1.8 + 32)}°".replace("-", "−")

    def liquid(self, mm):
        return f"{mm:.0f} mm" if self.metric else f"{mm / 25.4:.1f} in" if mm >= 2.54 else f"{mm / 25.4:.2f} in"

    def depth(self, mm):
        """Snow at 10 to 1."""
        size, unit = (mm, "cm") if self.metric else (mm / 2.54, "in")
        return f"roughly {size:.0f} {unit}" if size >= 1 else f"under 1 {unit}"


COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]


def direction(degrees: float) -> str:
    return COMPASS[int(degrees / 45 + 0.5) % 8]


def clock(t: datetime) -> str:
    return {0: "midnight", 12: "noon"}.get(t.hour, f"{t.hour % 12 or 12} {'AM' if t.hour < 12 else 'PM'}")


def impacts(amounts: Dict[str, float], storm: bool, gust: float, coldest: float, hottest: float) -> List[str]:
    """Icons that apply, most important first. Those before "" affect people.

    Forecast and observed days are judged by this same rule when the days are scored.

    Args:
        amounts: Liquid for each of ``KINDS``, mm.
        gust: The day's strongest, kt.
        coldest, hottest: As felt, degrees Celsius.
    """
    checks = [
        ("ice", amounts["freezing rain"] + amounts["sleet"] >= ICE_MM),
        ("storm", storm),
        ("snow", amounts["snow"] >= SNOW_MM),
        ("wind", gust >= STRONG_GUST_KT),
        ("downpour", amounts["rain"] >= HEAVY_RAIN_MM),
        ("cold", coldest <= COLD_C),
        ("hot", hottest >= HOT_C),
        ("wind", gust >= GUST_KT),
        ("", True),
        ("snow", amounts["snow"] >= WET_MM and amounts["snow"] >= amounts["rain"]),
        ("rain", sum(amounts.values()) >= WET_MM),
    ]
    return list(dict.fromkeys(name for name, applies in checks if applies))


def _hits(day: "Day") -> List[str]:
    m = day.moments
    light = [x.cloud for x in m if 8 <= x.valid.hour <= 18] or [x.cloud for x in m]
    sky = float(np.mean(light))
    storm = any(x.cape >= STORM_CAPE and x.precipitation >= 1 and x.kind == "rain" for x in m)
    return impacts(day.amounts, storm, day.gust.gust, min(x.feels for x in m), max(x.feels for x in m)) + [
        "sun" if sky < 0.3 else "part" if sky < 0.7 else "cloud"]


@dataclass
class Day:
    moments: List[Moment]  # times in the reader's clock
    before: List[Moment]  # the 24 hours before

    def __post_init__(self):
        self.amounts = {k: sum(m.precipitation for m in self.moments if m.kind == k) for k in KINDS}
        self.gust = max(self.moments, key=lambda m: m.gust)
        self.icons = _hits(self)

    @property
    def icon(self) -> str:
        return next(i for i in self.icons if i)

    @property
    def also(self) -> str:
        """A second icon, only if it is one that affects people."""
        worst = self.icons[: self.icons.index("")]
        return worst[1] if len(worst) > 1 else ""


LABELS = {
    "ice": "Freezing rain or sleet", "storm": "Thunderstorms possible", "snow": "Snow", "wind": "Strong wind",
    "downpour": "Heavy rain", "cold": "Dangerous cold", "hot": "Dangerous heat", "rain": "Rain", "sun": "Mostly clear",
    "part": "Partly cloudy", "cloud": "Cloudy",
}
WET = {"ice", "storm", "snow", "downpour", "rain"}
PARTS = {"vorticity advection": "cyclonic vorticity advection increasing with height", "temperature advection": "warm advection"}
ASK = {"wind": "gusts at the ground", "cold": "temperature at the ground", "hot": "temperature at the ground", "snow": "snow",
       "ice": "freezing rain", "storm": "instability"}
TREND = {"wind": "wind10", "cold": "t2m", "hot": "t2m"}


def _kinds(day: Day) -> List[str]:
    """Kinds of precipitation that amount to something, in order of appearance."""
    return list(dict.fromkeys(m.kind for m in day.moments if m.precipitation >= 0.2 and day.amounts[m.kind] >= ICE_MM))


def _wet_sentence(day: Day, units: Units) -> str:
    wet = [m for m in day.moments if m.precipitation >= 0.2]
    kinds = _kinds(day) or [wet[0].kind]
    if len(kinds) > 1 and wet[-1].kind != kinds[-1]:
        words = " and ".join([", ".join(kinds[:-1]), kinds[-1]]) + " at times"
    else:
        words = ", then ".join(kinds)
    begin, end = wet[0].valid - timedelta(hours=wet[0].hours), wet[-1].valid
    whole = (end - begin) >= timedelta(hours=21)
    text = f"{words[0].upper()}{words[1:]} {'through the day' if whole else f'between {clock(begin)} and {clock(end)}'}, "
    text += f"a total of {units.liquid(sum(day.amounts.values()))}"
    if day.amounts["snow"] >= 1:
        text += f"{' as liquid' if len(kinds) == 1 else ''}, with {units.depth(day.amounts['snow'])} of snow at 10 to 1"
    return text + "."


def _system_sentence(day: Day, letter: str) -> str:
    found = [(km, angle, hpa, m) for m in day.moments for kind, km, angle, hpa in m.systems if kind == letter]
    if not found:
        return ""
    km, angle, hpa, m = min(found, key=lambda f: f[0])
    name = "low" if letter == "L" else "high"
    where = "overhead" if km < 60 else f"{round(km, -1):.0f} km to the {direction(angle)}"
    return f"A {hpa:.0f} hPa {name} is closest at {clock(m.valid)}, {where}."


def _lift(moment: Moment) -> Tuple[str, str]:
    """What the large-scale flow does to the air near the place, and the map that shows it.

    Vorticity and temperature advection are parts of one forcing, and Q-vectors the
    same forcing again, so they are never listed as separate reasons.
    """
    floors = {s.key: s.floor for s in SPECS}
    front = moment.dynamics["frontogenesis"] >= floors["frontogenesis"]
    if moment.dynamics["ascent"] >= floors["ascent"]:
        (small, minor), (large, major) = sorted(zip(moment.parts, PARTS))
        why = f"mostly from {PARTS[major]}, with {minor} working against it" if small < -0.25 * large else (
            f"from {PARTS[major]} and {PARTS[minor]} together" if small > 0.5 * large else f"mostly from {PARTS[major]}")
        return (f"the large-scale flow makes the air rise, {why}"
                + (". Frontogenesis at 850 mb can focus it into bands" if front else ""), "ascent")
    if front:
        return "the large-scale flow does little, but frontogenesis at 850 mb can lift the air in bands", "frontogenesis"
    return "the large-scale flow does little to lift the air, so look to showers, moisture or local effects", ""


def _advection(day: Day) -> Tuple[float, int]:
    """Average 850 mb temperature advection over the day before the extreme, K per 6 hours."""
    values = [m.advection for m in day.before + day.moments if np.isfinite(m.advection)]
    return (float(np.mean(values)), len(values)) if values else (float("nan"), 0)


def _severe(day: Day) -> Optional[Moment]:
    """The time when instability and shear overlap most near the place, if enough for organized storms."""
    ready = [m for m in day.moments if m.severe.get("potential", 0) >= SEVERE_POTENTIAL and m.severe["shear"] >= ORGANIZED_KT]
    return max(ready, key=lambda m: m.severe["potential"], default=None)


def _severe_sentence(moment: Moment, raining: bool) -> str:
    s = moment.severe
    kind = "rotating, long-lived storms" if s["shear"] >= SUPERCELL_KT else "organized clusters or lines of storms"
    text = (f"{'Within 40 km around' if raining else 'If a storm forms around'} {clock(moment.valid)}, {'' if raining else 'it would meet '}"
            f"{round(s['cape'], -1):.0f} J/kg of instability and {s['shear']:.0f} kt of wind shear over 6 km{' are' if raining else ','} enough for {kind}")
    if s["shear"] >= SUPERCELL_KT and s["helicity"] >= TURNING:
        text += ", with strong turning of the wind near the ground"
    if s.get("inhibition", 0) >= CAPPED:
        text += f"; inhibition of {round(s['inhibition'], -1):.0f} J/kg may hold them back"
    return text + ". How often that comes true has not been scored yet, so no chance is given."


def describe(day: Day, units: Units) -> dict:
    """The blurb for a day, and the chart that goes with it."""
    icon, said, severe = day.icon, [], _severe(day)
    gusts = f"Gusts near {round(day.gust.gust):.0f} kt around {clock(day.gust.valid)}."
    if icon in WET:
        heaviest = max(day.moments, key=lambda m: m.precipitation)
        key = heaviest
        if icon in ("ice", "snow"):
            worst = [m for m in day.moments if (m.kind == "snow") == (icon == "snow") and m.kind != "rain"]
            key = max(worst, key=lambda m: m.precipitation)
            if not _lift(key)[1]:  # the dynamics may have done their work earlier in the storm
                key = heaviest
        said.append(_wet_sentence(day, units))
        if icon == "storm" and not severe:
            most = max(day.moments, key=lambda m: m.cape if m.precipitation >= 1 else 0)
            key = most
            said.append(f"Instability (convective available potential energy) reaches {round(most.cape, -1):.0f} J/kg while it rains.")
        if day.gust.gust >= GUST_KT:
            said.append(gusts)
        said.append(_system_sentence(day, "L"))
        (reason, panel), it = _lift(key), key.kind if len(_kinds(day)) > 1 else "it"
        said.append(f"When {it} is heaviest, around {clock(key.valid)}, {reason}.")
        panel = panel or "surface"
        if icon == "storm" and severe:
            key, panel = severe, "severe"
    elif icon == "wind":
        key, panel = day.gust, "mixing"
        said += [gusts, _system_sentence(day, "L")]
        text = f"The strongest wind in the lowest 1500 m is {key.jet:.0f} kt then"
        share = key.gust / key.jet if key.jet > 0 else 0
        said.append(text + (", and most of it can mix down." if share >= 0.75 else ", but stable air holds much of it aloft."))
    elif icon in ("cold", "hot"):
        key = (min if icon == "cold" else max)(day.moments, key=lambda m: m.feels)
        panel = "temperature_advection"
        said.append(f"It feels like {units.temperature(key.feels)} around {clock(key.valid)}, with the air at "
                    f"{units.temperature(key.temperature)} and {key.wind:.0f} kt of wind.")
        rate, count = _advection(day)
        if count and abs(rate) >= 0.5:
            said.append(f"{'Warm' if rate > 0 else 'Cold'} advection at 850 mb has averaged {abs(rate):.1f} K per 6 hours since the day before.")
        elif count:
            said.append("There is little advection at 850 mb, so the air is already in place and local heating or cooling decides the rest.")
        said.append(_system_sentence(day, "H"))
    else:
        key, panel = min(day.moments, key=lambda m: abs(m.valid.hour - 15)), "surface"
        said.append({"sun": "Mostly clear", "part": "Partly cloudy", "cloud": "Cloudy"}[icon]
                    + (f", with a trace of {max(day.amounts, key=day.amounts.get)}" if sum(day.amounts.values()) >= 0.2 else " and dry") + ".")
        said.append(_system_sentence(day, "H") or _system_sentence(day, "L"))
        if key.sinking >= next(s.floor for s in SPECS if s.key == "ascent") > key.dynamics["ascent"]:
            said.append("The large-scale flow makes the air sink, which helps keep it dry.")
            panel = "ascent"
        rate, count = _advection(day)
        if count and abs(rate) >= 1:
            said.append(f"{'Warm' if rate > 0 else 'Cold'} advection at 850 mb averages {abs(rate):.1f} K per 6 hours.")
    if severe:
        said.append(_severe_sentence(severe, icon == "storm"))
    if key.lead > 72 and day.icons[0]:
        said.append("This far ahead the details will change; see how it moved from run to run.")
    return {"text": " ".join(s for s in said if s), "lead": key.lead, "panel": panel,
            "ask": "severe thunderstorm potential" if icon == "storm" and severe else ASK.get(icon, "precipitation" if icon in WET else "sea-level pressure"),
            "trend": TREND.get(icon, "precip" if icon in WET else "t2m")}


def group_days(paths: Sequence[Optional[str]], leads: Sequence[int], cycle: datetime, lat: float, lon: float,
               zone: Optional[tzinfo] = None, read=read_moment) -> Dict[date, dict]:
    """The times of a run at a place, by day: "total" and "ready" counts, and a "day" once all are ready.

    Args:
        paths: The stored time for each lead, or None where it is not ready.
        zone: Whose midnight divides the days; this computer's unless given.
    """
    def here(t):
        return t.replace(tzinfo=timezone.utc).astimezone(zone).replace(tzinfo=None)

    groups, moments = {}, []
    for lead, path in zip(leads, paths):
        valid = here(cycle + timedelta(hours=lead))
        # A time at midnight closes the day before: its precipitation fell there.
        when = (valid - timedelta(minutes=1)).date() if lead else valid.date()
        group = groups.setdefault(when, {"total": 0, "moments": []})
        group["total"] += 1
        moment = read(path, round(lat, 3), round(lon, 3)) if path else None
        if moment is not None:
            moment = replace(moment, lead=lead, valid=valid)
            group["moments"].append(moment)
            moments.append(moment)
    for group in groups.values():
        found = group.pop("moments")
        group["ready"], group["day"] = len(found), None
        if found and len(found) == group["total"]:
            first = found[0]
            group["day"] = Day(found, [m for m in moments if timedelta(0) < first.valid - m.valid <= timedelta(hours=24)])
    return groups


def days_at(paths: Sequence[Optional[str]], leads: Sequence[int], cycle: datetime, lat: float, lon: float,
            metric: bool = False, zone: Optional[tzinfo] = None, read=read_moment, compare=None) -> List[dict]:
    """Each day of a run at a place.

    Args:
        paths: The stored time for each lead, or None where it is not ready.
        zone: Whose midnight divides the days; this computer's unless given.
        compare: Given a whole day, says what followed similar forecasts (``past.compare``).
    """
    units, out = Units(metric), []
    for when, group in group_days(paths, leads, cycle, lat, lon, zone, read).items():
        entry = {"date": when.isoformat(), "ready": group["ready"], "total": group["total"]}
        # A few hours at either end of the run are not a day.
        if group["total"] < 3:
            continue
        day = group["day"]
        if day:
            total = sum(day.amounts.values())
            entry.update(
                icon=day.icon, also=day.also, label=LABELS[day.icon] + (f"; {LABELS[day.also][0].lower()}{LABELS[day.also][1:]}" if day.also else ""),
                high=units.temperature(max(m.temperature for m in day.moments)), low=units.temperature(min(m.temperature for m in day.moments)),
                wet=units.liquid(total) if total >= ICE_MM else "", gust=round(day.gust.gust) if day.gust.gust >= 25 else None,
                partial=group["total"] < 8, hazard=bool(day.icons[0]), **describe(day, units))
            if compare and not entry["partial"]:
                entry["past"] = compare(day)
        out.append(entry)
    return out
