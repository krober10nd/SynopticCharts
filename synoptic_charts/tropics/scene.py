"""One cyclone, worked out for the page: its track, its strength by each source, its wind, and what surrounds it.

The page draws winds itself, from the profiles given here every 6 hours, so that it can show any moment, any
place and the peak over the whole forecast without a new download.
"""

import base64
import gzip
import json
import logging
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..exceptions import DataFetchError
from ..mixing import KNOTS
from . import environment as around
from . import intensity as fast
from . import vortex
from .environment import Center, Grid
from .storms import TRACKLESS, Fix, Storm, Track, fetch_file, find_active, join, make_track, read_storm

logger = logging.getLogger("synoptic_charts.tropics.scene")

LAST, EVERY, SPARSE = 120, 6, 12  # hours: how far, wind, sea and air
AROUND_DEG, STEP = 8.0, 0.25  # of the model wind kept around the storm
DISTANCES = np.unique(np.round(np.concatenate([np.arange(0, 60, 2.5), np.arange(60, 200, 7.5), np.geomspace(200, 1400, 40)]), 1))  # km
FORGET_H = 24.0  # the reported core size matters less and less
PAST_H = 72
# What would change the forecast most.
SHEAR_STEP, POTENTIAL_STEP = 5 / KNOTS, 10 / KNOTS
FULL = "%Y-%m-%dT%H:%M:%SZ"
# How far off the intensity model was on storms of 2024 to 2026, which it was not fitted to: from evaluation/scores/cyclones.json.
RECORD = {"hours": (24, 48, 72, 96, 120), "error": (12.9, 16.9, 19.4, 20.5, 21.7), "bias": (-2.2, -3.9, -4.4, -6.1, -6.3), "storms": (237, 195, 148, 113, 87)}


@dataclass
class Fields:
    """Model fields by lead time in hours from the cycle of the American run."""

    cycle: datetime
    winds: Dict[str, Dict[int, Grid]]  # by model
    air: Dict[int, Grid]
    land: Grid


def _pack(values) -> dict:
    from ..frames import quantize

    whole, scale, offset = quantize(values)
    return {"data": base64.b64encode(whole.tobytes()).decode(), "scale": scale, "offset": offset}


def _list(values, digits: int = 1) -> list:
    return [None if not np.isfinite(v) else round(float(v), digits) for v in np.atleast_1d(np.asarray(values, dtype=float))]


# ---- The track that is followed, and strength along it

def choose_track(storm: Storm, centers: Dict[int, Center], cycle: datetime) -> Tuple[str, List[Fix]]:
    """The official forecast if it looks a day ahead; otherwise the American model's own track."""
    now = storm.now
    day = now.time + timedelta(hours=24)
    who, ahead = storm.official
    if ahead and ahead[-1].time >= day:
        return who, join(now, ahead)
    if "GFS" in storm.models and storm.models["GFS"][-1].time >= day:
        return "GFS", join(now, storm.models["GFS"])
    own = [Fix(cycle + timedelta(hours=h), c.lat, (c.lon + 180) % 360 - 180, c.wind, c.pressure) for h, c in sorted(centers.items())]
    if own and own[-1].time > now.time:
        return "GFS", join(now, own)
    raise DataFetchError(f"No forecast track for {storm.name or storm.code}")


def past_change(storm: Storm) -> Optional[float]:
    """How fast the wind changed over the last 12 hours, m/s per hour; None without a position that long ago."""
    now = storm.now
    before = [f for f in storm.history if timedelta(hours=9) <= now.time - f.time <= timedelta(hours=15) and f.wind]
    if not before or not now.wind:
        return None
    first = min(before, key=lambda f: abs((now.time - f.time) - timedelta(hours=12)))
    return (now.wind - first.wind) / ((now.time - first.time).total_seconds() / 3600)


def meet(tracks: Sequence[Track], start: float, fields: Fields) -> List[Tuple[fast.Path, around.Surroundings, np.ndarray]]:
    """What each track runs into, hour by hour, from ``start`` on; and the values it came from, every 12 hours."""
    leads = sorted(fields.air)
    spans, points = [], []
    for track in tracks:
        end = min(track.hours[-1], leads[-1])
        mine = [h for h in leads if start - SPARSE < h <= end + SPARSE] or leads[:1]
        spans.append((len(points), mine, end))
        points += [(h, *map(float, track.at(h))) for h in mine]
    found = around.surroundings(fields.air, points)
    out = []
    for track, (first, mine, end) in zip(tracks, spans):
        part = around.Surroundings(*(getattr(found, k)[first : first + len(mine)] for k in found.__dataclass_fields__))
        hours = np.arange(start, max(end, start + 1) + 0.01, 1.0)
        lat, lon = track.at(hours)
        potential = part.potential
        known = np.isfinite(potential)
        # Where there is no sea near, the last value stands: land takes care of the rest.
        filled = np.interp(mine, np.array(mine)[known], potential[known]) if known.any() else np.zeros(len(mine))
        layer, cooling = around.ocean_along(lat, lon, fields.cycle.month)
        out.append((fast.Path(hours, np.interp(hours, mine, filled), np.interp(hours, mine, part.shear), np.array([np.hypot(*track.motion(h)) for h in hours]),
                              around.land_share(fields.land, lat, lon), layer, cooling, np.interp(hours, mine, _known(part.deficit))), part, np.array(mine)))
    return out


def _known(values, otherwise: float = fast.USUAL_DEFICIT) -> np.ndarray:
    """Gaps, where there is no sea near, filled along the track."""
    good = np.isfinite(values)
    return np.interp(np.arange(values.size), np.flatnonzero(good), values[good]) if good.any() else np.full(values.size, otherwise)


def run_fast(storm: Storm, track: Track, path: fast.Path, humidity: float) -> Tuple[fast.Run, np.ndarray, dict]:
    """The intensity model from the storm's present state. Gives the run, the strongest wind it means, and how it began."""
    start = float(path.hours[0])
    motion = track.motion(start)
    strongest = storm.now.wind or 15.0
    circling = vortex.circular_part(strongest, motion)
    change = past_change(storm)
    if change is None:
        wet, how = fast.moisture_from_humidity(humidity), "humidity"
    else:
        wet, how = float(fast.moisture_from_change(circling, change, path.at(start))), "past"
    run = fast.simulate(path, circling, wet)
    return run, run.wind + _added(track, run.hours, strongest - circling), {"wind": circling, "moisture": wet, "how": how, "change": change}


def _added(track: Track, hours, now: float) -> np.ndarray:
    """What the storm's motion adds to its strongest wind: the share of its speed, starting from what is seen now."""
    share = np.array([vortex.MOTION_SHARE * np.hypot(*track.motion(h)) for h in hours])
    return share + (now - share[0]) * np.exp(-(np.asarray(hours) - hours[0]) / FORGET_H)


# ---- The wind

def usual_radii(profile, level: int, pattern: Sequence[float]) -> Tuple[float, ...]:
    """Reported-style radii for a profile, uneven in the way last reported."""
    far = vortex.reach(profile, level / KNOTS) / vortex.QUADRANT_MEAN
    return tuple(far * p for p in pattern)


def wind_profiles(storm: Storm, track: Track, hours: Sequence[float], strongest: Sequence[float], ahead: List[Fix], base: datetime) -> List[dict]:
    """The three shapes at each hour. Radii are the official ones where given, and otherwise keep the storm's outer size."""
    now = storm.now
    reported = {round((f.time - base).total_seconds() / 3600, 2): f for f in [now, *ahead] if f.radii.get(34) and all(f.radii[34])}
    known = sorted(reported)
    first = reported[known[0]].radii[34] if known else (1.0,) * 4
    edge, pattern, out = None, np.array(first) / np.mean(first), []
    core = press = None
    for h, wind in zip(hours, strongest):
        lat, lon = map(float, track.at(h))
        motion = track.motion(h)
        peak = vortex.circular_part(float(wind), motion)
        radii: Dict[int, Tuple[float, ...]] = {}
        before, after = [k for k in known if k <= h + 0.01], [k for k in known if k >= h - 0.01]
        if before and after:
            a, b = reported[before[-1]], reported[after[0]]
            share = 0.0 if before[-1] == after[0] else (h - before[-1]) / (after[0] - before[-1])
            for level in vortex.LEVELS_KT:
                if level in a.radii and level in b.radii:
                    radii[level] = tuple((1 - share) * x + share * y for x, y in zip(a.radii[level], b.radii[level]))
        if 34 in radii and peak * KNOTS > 42:  # nearer to 34 kt its radius says little about the outer size
            shape = vortex.complete(peak, lat, vortex.QUADRANT_MEAN * float(np.mean(radii[34])))
            edge, pattern = shape.edge, np.array(radii[34]) / np.mean(radii[34])
        else:
            shape = vortex.complete_from_edge(peak, edge or vortex.TYPICAL_OUTER_KM, lat)
            radii = {k: usual_radii(shape, k, pattern) for k in vortex.LEVELS_KT if peak * KNOTS > 1.03 * k}
        if core is None:  # how the report differs from what is usual, once, at the start
            core = float(np.clip((now.radius or shape.radius) / shape.radius, 0.3, 3))
            press = float(np.clip((now.around - now.pressure) / vortex.usual_deficit(max(wind, 10)), 0.5, 2)) if now.around and now.pressure else 1.0
        fade = np.exp(-(h - hours[0]) / FORGET_H)
        radius = shape.radius * core**fade
        deficit = vortex.usual_deficit(max(wind, 10)) * press**fade
        bent = vortex.fit_quadrants(peak, radius, deficit, lat, radii, motion)
        out.append({"lat": lat, "lon": lon, "motion": motion, "peak": peak, "radius": {"holland": radius, "quadrants": radius, "complete": shape.radius},
                    "holland": vortex.holland(DISTANCES, peak, radius, deficit, lat), "complete": shape(DISTANCES),
                    "quadrants": np.stack([bent.profile(DISTANCES, q) for q in range(4)]), "radii": radii, "reported": bool(before and after),
                    "edge": shape.edge, "deficit": deficit})
    return out


def model_wind(grids: Dict[int, Grid], centers: Dict[int, Center]) -> dict:
    """A model's wind around its own center, on a grid that moves with the storm; and its mean around circles."""
    offsets = np.arange(-AROUND_DEG, AROUND_DEG + 1e-6, STEP)
    leads, frames, rings = sorted(centers), [], []
    a = np.radians(np.arange(0, 360, 10))
    for lead in leads:
        c, g = centers[lead], grids[lead]
        y, x = np.meshgrid(c.lat + offsets, c.lon + offsets / np.cos(np.radians(c.lat)), indexing="ij")
        frames.append({"east": _pack(g.sample("east", y, x) * KNOTS), "north": _pack(g.sample("north", y, x) * KNOTS)})
        r = np.arange(0, 801, 25.0)[:, None] / vortex.KM
        speed = np.hypot(*(g.sample(k, c.lat + r * np.cos(a), c.lon + r * np.sin(a) / np.cos(np.radians(c.lat))) for k in ("east", "north")))
        rings.append(_list(speed.mean(axis=1) * KNOTS))
    return {"hours": leads, "lat": _list([centers[h].lat for h in leads], 3), "lon": _list([centers[h].lon for h in leads], 3),
            "peak": _list([centers[h].wind * KNOTS for h in leads]), "pressure": _list([centers[h].pressure for h in leads]),
            "radius": _list([centers[h].radius for h in leads], 0), "size": len(offsets), "step": STEP, "frames": frames, "rings": rings}


# ---- Words

def compass(degrees: float) -> str:
    return ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"][int((degrees % 360 + 22.5) // 45) % 8]


def signed(value: float) -> str:
    return f"{value:+.0f}".replace("-", "−")


def category(wind_kt: float) -> str:
    names = [(137, "category 5"), (113, "category 4"), (96, "category 3"), (83, "category 2"), (64, "category 1"), (34, "tropical storm"), (0, "tropical depression")]
    return next(name for least, name in names if wind_kt >= least)


def tell(result: dict) -> List[str]:
    """A few sentences on where the intensity model and the numerical models part, and why."""
    said = []
    fast_series = result["series"]["fast"]
    hours, winds = np.array(fast_series["hours"]), np.array(fast_series["wind"], dtype=float)
    top = int(np.argmax(winds))
    now = winds[0]
    if winds[top] > now + 5:
        said.append(f"The intensity model takes the storm from {now:.0f} to {winds[top]:.0f} kt by {hours[top] - hours[0]:.0f} hours from now, {category(winds[top])}.")
    else:
        said.append(f"The intensity model has the storm at its strongest now, at {now:.0f} kt, and {winds[-1]:.0f} kt by {hours[-1] - hours[0]:.0f} hours from now.")
    gaps = []
    for key in ("official", "CHIPS", "GFS", "ECMWF", "HAFS-A", "HAFS-B"):
        s = result["series"].get(key)
        if not s:
            continue
        both = [(h, w) for h, w in zip(s["hours"], s["wind"]) if w is not None and hours[0] + 12 <= h <= min(hours[-1], hours[0] + 96)]
        if both:
            h, w = max(both, key=lambda q: abs(q[1] - np.interp(q[0], hours, winds)))
            gaps.append((key, h, w, float(np.interp(h, hours, winds)) - w))
    if gaps:
        official = [g for g in gaps if g[0] == "official"]
        key, h, w, gap = (official or [g for g in gaps if g[0] == "CHIPS"] or sorted(gaps, key=lambda g: -abs(g[3])))[0]
        name = "European model" if key == "ECMWF" else result["series"][key]["label"]
        if abs(gap) < 10:
            said.append(f"It stays within 10 kt of the {name} forecast through 4 days.")
        else:
            said.append(f"It differs most from the {name} forecast {h - hours[0]:.0f} hours from now: {w + gap:.0f} kt against {w:.0f}.")
        coarse = [g for g in gaps if g[0] in ("GFS", "ECMWF") and g[3] > 15 and g[2] + g[3] > 80]
        if coarse:
            said.append("The " + " and the ".join({"ECMWF": "European model"}.get(g[0], g[0]) for g in coarse) + (" is" if len(coarse) == 1 else " are") + " weaker, partly because a global grid "
                        "cannot hold the wind of a small, strong core.")
    if "official" not in result["series"]:
        said.append("There is no official forecast in the public files for this storm. See the warning center for its ocean.")
    what = result["budget"]
    if what["hours"]:
        k = min(range(len(what["hours"])), key=lambda n: abs(what["hours"][n] - hours[0] - 24))
        holds = sorted((what[name][k], label) for name, label in (("dryness", "dry air that shear brings into the core"), ("cooling", "cold water the storm stirs up"), ("land", "land")))
        if holds[0][0] < -0.1:
            second = f", then {holds[1][1]}" if holds[1][0] < 0.4 * holds[0][0] else ""
            said.append(f"What holds it back most a day from now is {holds[0][1]}{second}.")
    said += result["matters"]["text"]
    return said


def what_matters(path: fast.Path, begin: dict, run: fast.Run) -> dict:
    """How far the wind 72 hours on moves with a plausible error in each input."""
    end = min(float(run.hours[0]) + 72, float(run.hours[-1]))
    at = lambda r: float(np.interp(end, r.hours, r.wind)) * KNOTS  # noqa: E731
    base = at(run)

    def moved(**change):
        return at(fast.simulate(fast.changed(path, **change), begin["wind"], begin["moisture"], end)) - base

    found = [
        {"name": "Shear", "by": "5 kt more or less", "low": moved(shear=SHEAR_STEP), "high": moved(shear=-SHEAR_STEP)},
        {"name": "Potential intensity", "by": "10 kt less or more", "low": moved(potential=-POTENTIAL_STEP), "high": moved(potential=POTENTIAL_STEP)},
        {"name": "Core moisture now", "by": "0.1 less or more", **{k: at(fast.simulate(path, begin["wind"], min(max(begin["moisture"] + d, 0), 1), end)) - base
                                                                   for k, d in (("low", -0.1), ("high", 0.1))}},
        {"name": "Wind now", "by": "5 kt less or more", **{k: at(fast.simulate(path, begin["wind"] + d / KNOTS, begin["moisture"], end)) - base
                                                           for k, d in (("low", -5), ("high", 5))}},
        {"name": "Ocean mixed layer", "by": "half or twice as deep", "low": moved(layer=0.5), "high": moved(layer=2.0)},
    ]
    for f in found:
        f["low"], f["high"] = round(f["low"], 1), round(f["high"], 1)
    found.sort(key=lambda f: -max(abs(f["low"]), abs(f["high"])))
    first = found[0]
    ahead = f"{end - float(run.hours[0]):.0f}"
    text = [f"Of its inputs, {first['name'][0].lower() + first['name'][1:]} matters most: {first['by']} moves the wind {ahead} hours from now by {signed(first['low'])} or {signed(first['high'])} kt."]
    return {"hour": end, "inputs": found, "text": text}


# ---- All together

def work_out(storm: Storm, fields: Fields) -> dict:
    """Everything the page shows for one storm. Hours count from the cycle of the American run.

    Raises:
        DataFetchError: If there is no track to follow.
    """
    base, now = fields.cycle, storm.now
    start = (now.time - base).total_seconds() / 3600
    hour = lambda f: (f.time - base).total_seconds() / 3600  # noqa: E731
    past = make_track([f for f in storm.history if now.time - f.time <= timedelta(hours=PAST_H)], base, None)
    past.lon -= past.lon[-1] - now.lon
    recent = past.motion(past.hours[-1] - 3) if past.hours.size > 1 else (0.0, 0.0)

    centers = {name: around.follow(grids, (now.lat, now.lon), recent, min(grids) - start) for name, grids in fields.winds.items() if grids}
    who, fixes = choose_track(storm, centers.get("GFS", {}), base)
    track = make_track(fixes, base, now.lon)

    # Every other track, and the ensemble's.
    tracks = {name: make_track(join(now, ahead), base, now.lon) for name, ahead in storm.models.items()}
    for name, found in centers.items():
        if len(found) > 1:
            tracks[name] = around.track_of(found)
    members = {n: make_track(join(now, ahead), base, now.lon) for n, ahead in storm.members.items()}
    members = {n: t for n, t in members.items() if t.hours.size > 2 and t.hours[-1] > start + 12}

    met = meet([track, *members.values()], start, fields)
    path, sampled, at = met[0]
    run, strongest, begin = run_fast(storm, track, path, float(np.nan_to_num(sampled.humidity[0], nan=0.6)))
    spread = [run_fast(storm, t, p, float(np.nan_to_num(s.humidity[0], nan=0.6)))[:2] for t, (p, s, _) in zip(members.values(), met[1:])]

    six = slice(None, None, int(EVERY / 2 * 3600 / fast.STEP_S))  # every 3 hours
    series = {"fast": {"label": "Intensity model", "hours": _list(run.hours[six], 2), "wind": _list(strongest[six] * KNOTS), "moisture": _list(run.moisture[six], 3)},
              "past": {"label": "Analyzed", "hours": _list(past.hours, 2), "wind": _list(past.wind * KNOTS),
                       "lat": _list(past.lat, 2), "lon": _list(past.lon, 2)}}
    if storm.official[1]:
        ahead = make_track(storm.official[1], base, now.lon)
        series["official"] = {"label": storm.official[0], "hours": _list(ahead.hours, 2), "wind": _list(ahead.wind * KNOTS), "lat": _list(ahead.lat, 2), "lon": _list(ahead.lon, 2)}
    for name in [*storm.models, *(n for n in centers if n not in storm.models)]:
        if name in centers and len(centers[name]) > 1:
            t = tracks[name]
        elif name in storm.models:
            t = make_track(storm.models[name], base, now.lon)
        else:
            continue
        series[name] = {"label": name, "hours": _list(t.hours, 2), "wind": _list(t.wind * KNOTS), **({} if name in TRACKLESS else {"lat": _list(t.lat, 2), "lon": _list(t.lon, 2)})}
    plume = None
    if len(spread) >= 10:
        every = np.arange(run.hours[0], max(r.hours[-1] for r, _ in spread) + 0.1, 6.0)
        table = np.array([np.where(every <= r.hours[-1] + 0.1, np.interp(every, r.hours, w), np.nan) for r, w in spread]) * KNOTS
        enough = np.isfinite(table).sum(axis=0) >= 10
        low, middle, high = np.nanpercentile(table[:, enough], [10, 50, 90], axis=0)
        plume = {"hours": _list(every[enough], 2), "low": _list(low), "middle": _list(middle), "high": _list(high), "members": len(spread)}

    # What the storm meets, and what each part does to it.
    every = np.arange(run.hours[0], run.hours[-1] + 0.1, 6.0)
    budget: Dict[str, list] = {"hours": _list(every, 2)}
    parts = [fast.terms(float(np.interp(h, run.hours, run.wind)), float(np.interp(h, run.hours, run.moisture)), path.at(h)) for h in every]
    for name in ("sea", "cooling", "dryness", "land", "total"):
        budget[name] = _list([p[name] * KNOTS for p in parts], 2)
    mine = at <= track.hours[-1] + 0.1
    met_with = {"hours": _list(at[mine], 0), "potential": _list(sampled.potential[mine] * KNOTS, 0), "shear": _list(sampled.shear[mine] * KNOTS, 0),
                "toward": [compass(d) for d in sampled.shear_toward[mine]], "sea": _list(sampled.sea[mine] - 273.15), "humidity": _list(100 * sampled.humidity[mine], 0), "layer": _list(np.interp(at[mine], path.hours, path.layer), 0),
                "outflow": _list(sampled.outflow[mine] - 273.15, 0)}

    # The wind: as strong as the official forecast says where there is one, and otherwise as the model here does, which
    # was closer than CHIPS on the storms of 2024 to 2026.
    hours = [h for h in range(0, LAST + 1, EVERY) if start <= h <= track.hours[-1]]
    if not hours or hours[0] > start:
        hours = [round(start, 2), *hours]
    name, guide = who, [f for f in storm.official[1] if f.wind and f.time > now.time] if who == storm.official[0] else []
    own = lambda h: float(np.interp(h, run.hours, strongest))  # noqa: E731
    if guide:
        t, w = np.array([start, *map(hour, guide)]), np.array([now.wind or own(start), *(f.wind for f in guide)])
        # Beyond its last hour, the tendency of the model here from there on.
        winds = [float(np.interp(h, t, w)) if h <= t[-1] else max(float(w[-1]) + own(h) - own(t[-1]), fast.WEAKEST) for h in hours]
    else:
        winds, name = [own(h) for h in hours], "the intensity model"
    shapes = wind_profiles(storm, track, hours, winds, storm.official[1], base)
    vortices = {"hours": hours, "distances": _list(DISTANCES), "from": name,
                **{k: [round(s[k], 3) for s in shapes] for k in ("lat", "lon", "peak", "edge")}, "motion": [[round(c, 2) for c in s["motion"]] for s in shapes],
                "radius": {k: [round(s["radius"][k], 1) for s in shapes] for k in ("holland", "quadrants", "complete")},
                "holland": [_list(s["holland"] * KNOTS) for s in shapes], "complete": [_list(s["complete"] * KNOTS) for s in shapes],
                "quadrants": [[_list(q * KNOTS) for q in s["quadrants"]] for s in shapes],
                "radii": [{str(k): _list(v, 0) for k, v in s["radii"].items()} for s in shapes], "reported": [s["reported"] for s in shapes],
                "strongest": _list(np.array(winds) * KNOTS)}

    # The map covers the tracks that matter.
    shown = [past, track, *(t for n, t in tracks.items() if n in ("GFS", "ECMWF"))]
    y = np.concatenate([t.lat[t.hours <= LAST + 1] for t in shown])
    x = np.concatenate([t.lon[t.hours <= LAST + 1] for t in shown])
    box = _frame(float(x.min()), float(x.max()), float(y.min()), float(y.max()))
    air = {}
    for lead in sorted(fields.air):
        g = around.maps_of(fields.air[lead], (box[0] - 1, box[1] + 1, max(box[2] - 1, -60), min(box[3] + 1, 60)))
        air[lead] = {"potential": _pack(g.values["potential"] * KNOTS), "shear": _pack(g.values["shear"] * KNOTS),
                     "east": _pack(g.values["shear_east"] * KNOTS), "north": _pack(g.values["shear_north"] * KNOTS)}
        air_grid = {"south": float(g.lat[0]), "west": float(g.lon[0]), "rows": g.lat.size, "columns": g.lon.size,
                    "step": [float(g.lat[1] - g.lat[0]), float(g.lon[1] - g.lon[0])]}

    result = {
        "code": storm.code, "name": storm.name, "basin": storm.basin, "cycle": base.strftime(FULL), "now": now.time.strftime(FULL), "start": round(start, 2),
        "wind": round((now.wind or 0) * KNOTS), "pressure": now.pressure, "lat": now.lat, "lon": now.lon,
        "motion": {"speed": round(float(np.hypot(*recent)) * KNOTS), "toward": compass(np.degrees(np.arctan2(*recent)))},
        "issued": {k: v.strftime(FULL) for k, v in storm.issued.items()}, "followed": who, "extent": box,
        "series": series, "plume": plume,
        "members": [{"lat": _list(t.lat, 2), "lon": _list(t.lon, 2), "hours": _list(t.hours, 1)} for t in members.values()],
        "path": {"hours": _list(path.hours, 2), "potential": _list(path.potential, 2), "shear": _list(path.shear, 2), "motion": _list(path.motion, 2),
                 "land": _list(path.land, 3), "layer": _list(path.layer), "cooling": _list(path.cooling), "deficit": _list(path.deficit, 3), "settings": asdict(fast.SETTINGS)},
        "begin": {"wind": round(begin["wind"], 3), "moisture": round(begin["moisture"], 4), "how": begin["how"], "change": begin["change"] and round(begin["change"] * KNOTS * 12)},
        "added": _list(strongest[six] - run.wind[six], 3),
        "budget": budget, "met": met_with, "matters": what_matters(path, begin, run), "vortex": vortices,
        "record": RECORD, "models": {name: model_wind(fields.winds[name], found) for name, found in centers.items() if len(found) > 1},
        "air": {"grid": air_grid, "hours": sorted(air), "frames": [air[h] for h in sorted(air)]},
    }
    result["text"] = tell(result)
    return result


def _frame(west, east, south, north, margin=6.0) -> List[float]:
    """A map extent around the tracks, neither tiny nor a thin strip."""
    west, east, south, north = west - margin, east + margin, south - margin, north + margin
    high = max(north - south, 18.0, 0.55 * (east - west))
    wide = max(east - west, 1.2 * high)
    x, y = (west + east) / 2, float(np.clip((south + north) / 2, -58 + high / 2, 58 - high / 2)) if high < 116 else 0.0
    return [round(v, 2) for v in (x - wide / 2, x + wide / 2, max(y - high / 2, -60), min(y + high / 2, 60))]


# ---- Fetching

def fetch_fields(cycle: datetime, boxes: Sequence[Sequence[float]], config, other: Optional[datetime] = None) -> List[Fields]:
    """What every storm needs, one ``Fields`` for each box, downloading each global field once.

    Args:
        other: Cycle of the European run; left out if it cannot be had.
    """
    leads = list(range(0, LAST + 1, EVERY))

    def surface(model, run):
        def one(lead):
            whole = around.fetch_surface(model, run, lead, config, land=model == "GFS" and lead == 0)
            return [around.cut(whole, box) for box in boxes]
        return one

    american = around.fetch_many(surface("GFS", cycle), leads)
    european: Dict[int, list] = {}
    if other is not None:
        late = int((cycle - other).total_seconds() / 3600)
        try:
            found = around.fetch_many(surface("ECMWF", other), [t for t in range(0, LAST + late + 1, EVERY)])
            european = {lead - late: grids for lead, grids in found.items() if lead >= late}
        except DataFetchError as error:
            logger.warning(f"Without the European model: {error}")
    air = around.fetch_many(lambda lead: around.fetch_around(cycle, lead, config), [t for t in leads if t % SPARSE == 0])
    out = []
    for n in range(len(boxes)):
        first = american[0][n]
        winds = {"GFS": {lead: grids[n] for lead, grids in american.items()}}
        if european:
            winds["ECMWF"] = {lead: grids[n] for lead, grids in european.items()}
        out.append(Fields(cycle, winds, air, Grid(first.lat, first.lon, {"land": first.values["land"]})))
    return out


def box_for(storm: Storm, margin: float = 14.0) -> List[float]:
    """Wide enough for every forecast of the storm."""
    now = storm.now
    ahead = [f for found in (storm.official[1], *storm.models.values()) for f in found if f.time - now.time <= timedelta(hours=LAST + 24)]
    if not ahead:
        return [now.lon - 40, now.lon + 40, max(now.lat - 25, -60), min(now.lat + 25, 60)]
    lon = now.lon + (np.array([f.lon for f in [now, *ahead]]) - now.lon + 180) % 360 - 180
    lat = np.array([f.lat for f in [now, *ahead]])
    return [float(lon.min() - margin), float(lon.max() + margin), max(float(lat.min() - margin), -70.0), min(float(lat.max() + margin), 70.0)]


def cycles(now: datetime) -> Tuple[datetime, datetime]:
    """The newest American run, and the newest full European one, that should be out."""
    ready = lambda hours, every: (now - timedelta(hours=hours)).replace(minute=0, second=0, microsecond=0) - timedelta(hours=(now - timedelta(hours=hours)).hour % every)  # noqa: E731
    first = ready(5, 6)
    return first, min(ready(9, 12), first)


def make_scenes(config, now: Optional[datetime] = None, code: Optional[str] = None) -> dict:
    """Every active storm, or one that is named, worked out from the newest runs or those of a past time.

    Returns:
        {"time", "note", "storms": results of ``work_out``, "failed": [[name, reason], ...]}
    """
    clock = now or datetime.now(timezone.utc).replace(tzinfo=None)
    if code:
        storms, note = [read_storm(code, fetch_file(code, clock), clock)], ""
        if clock - storms[0].now.time > timedelta(days=2):
            raise DataFetchError(f"{code.upper()} was over by then. Its last position is from {storms[0].now.time:%d %B %Y, %H} UTC; give a time before that.")
    else:
        storms, note = find_active(clock)
    out = {"time": clock.strftime(FULL), "note": note, "storms": [], "failed": []}
    if not storms:
        return out
    american, european = cycles(clock)
    for storm, fields in zip(storms, fetch_fields(american, [box_for(s) for s in storms], config, european)):
        try:
            out["storms"].append(work_out(storm, fields))
        except DataFetchError as error:
            logger.warning(f"{storm.code}: {error}")
            out["failed"].append([storm.name or storm.code, str(error)])
    return out


def save_scenes(scenes: dict, path) -> None:
    with open(path, "wb") as file:
        file.write(gzip.compress(json.dumps(scenes, allow_nan=False).encode(), 6, mtime=0))


def load_scenes(path) -> dict:
    return json.loads(gzip.decompress(Path(path).read_bytes()))


# ---- The page

def mercator(extent: Sequence[float]) -> dict:
    """The projection of a storm's map, in units of the Earth's radius."""
    west, east, south, north = extent
    up = lambda lat: float(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))  # noqa: E731
    return {"kind": "mercator", "lon0": (west + east) / 2, "y0": up(south), "width": float(np.radians(east - west)), "height": up(north) - up(south),
            "middle": (south + north) / 2}


def for_page(result: dict) -> dict:
    """A storm with the map under it."""
    from .. import base

    under = base.world(result["extent"])
    return {**result, "projection": mercator(result["extent"]), "base": {"coarse": {k: under[k] for k in ("coast", "nations")}}, "cities": under["cities"]}


def render_page(page: Optional[dict] = None) -> str:
    """The page: with storms inside it, or empty for the app to fill."""
    from string import Template

    from ..viewer import _card

    here = Path(__file__).parent.parent
    pack = lambda value: json.dumps(value, ensure_ascii=False).replace("</", "<\\/")  # noqa: E731
    read = lambda name: (here / name).read_text(encoding="utf-8")  # noqa: E731
    return Template(read("tropics.html")).substitute(mapjs=read("map.js"), vortexjs=read("vortex.js"), intensityjs=read("intensity.js"),
                                                     data=pack(page), cards=pack({k: _card(k) for k in ("intensity", "vortex")}))


def create_tropics_page(output_path, config=None, code: Optional[str] = None, now: Optional[datetime] = None) -> str:
    """Download every active storm, or one, and write a self-contained page.

    Args:
        code: Such as AL142024, for one storm.
        now: A past time, UTC.

    Raises:
        DataFetchError: If there is no storm, or none could be worked out.
    """
    from ..config import Config

    config = config or Config()
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    scenes = make_scenes(config, now, code)
    if not scenes["storms"]:
        raise DataFetchError("; ".join(f"{n}: {why}" for n, why in scenes["failed"]) or "There are no tropical cyclones now. " + scenes["note"])
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_page({**scenes, "storms": [for_page(s) for s in scenes["storms"]]}), encoding="utf-8")
    return str(path)
