"""What happened near each airport, and what was forecast near it, in space and time.

    python evaluation/nearby.py stations evaluation/nearby.json   # the airports around the 20
    python evaluation/nearby.py observe 2021 results/             # their reports, one year
    python evaluation/nearby.py forecast 0 18 results/            # the GFS around the 20, first of 18 shares of the days
    python evaluation/nearby.py table results/ archive.npz        # added to the archive

A forecast of a day at a place cannot be expected to match to the mile and the minute, so each
hazard is looked for within RADII km and SLACK hours as well as exactly.

Settled before any result was seen:

* Observed: any airport within the radius whose own height is within 300 m, so that a mountain top does not
  count for a valley. Only those that report peak winds, which leaves out simpler stations with doubtful gusts.
* Forecast: any GFS grid point over land within the radius, and always the nearest one. Over the sea gusts are
  stronger, and nobody at the airport feels them.
* The limits are the same at every distance. For gusts, thunder, cold and heat the day is made longer
  at both ends by the slack. Rain, snow and ice are 24-hour amounts, so the 24 hours are moved
  by up to the slack instead: a longer day would collect more.
* Every combination is kept, one bit each, so the choice can change without collecting again.
"""

import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import days  # noqa: E402
import past  # noqa: E402
from days import INCH, OFFICIAL, STATIONS, ZONE, _get, _kinds, _number  # noqa: E402

RADII, SLACK = (0, 40, 80), (0, 6, 12)  # km and hours
HAZARDS = ("ice", "storm", "snow", "wind", "gale", "downpour", "cold", "hot")
STATES = ("NY", "NJ", "CT", "RI", "MA", "NH", "VT", "ME", "PA", "MD", "DE", "VA", "DC", "WV")
NETWORK = "https://mesonet.agron.iastate.edu/geojson/network/{}_ASOS.geojson"
HIGHER = 300.0  # m
AROUND = Path(__file__).parent / "nearby.json"


def bit(radius: int, slack: int) -> int:
    """The bit that says it happened within this distance and time."""
    return RADII.index(radius) * len(SLACK) + SLACK.index(slack)


def distance_km(lat, lon, lats, lons):
    a, b, c, d = map(np.radians, (lat, lon, np.asarray(lats, float), np.asarray(lons, float)))
    return 12742 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))


def midnight(day: date) -> datetime:
    """When a day begins in the Northeast, in UTC."""
    return datetime(day.year, day.month, day.day, tzinfo=ZONE).astimezone(timezone.utc).replace(tzinfo=None)


def judge(times, peaks: dict, amounts: dict, begin: datetime, end: datetime, step: int) -> dict:
    """{hazard: (slack, point)}: whether each point reached each limit in a day, given the slack.

    Args:
        times: UTC, every ``step`` hours; each covers the step before it.
        peaks: (time, point): "gust" (kt), "storm" (true or false), "cold" and "hot" (as felt, degrees Celsius).
        amounts: (time, point): "rain", "snow" and "ice", liquid in mm.
    """
    from synoptic_charts.daily import COLD_C, GUST_KT, HEAVY_RAIN_MM, HOT_C, ICE_MM, SNOW_MM, STRONG_GUST_KT

    def between(a, b):
        return np.array([a < t <= b for t in times])

    out = {h: [] for h in HAZARDS}
    for slack in SLACK:
        wide = between(begin - timedelta(hours=slack), end + timedelta(hours=slack))
        moved = [between(begin + timedelta(hours=k), end + timedelta(hours=k)) for k in range(-slack, slack + 1, step)]
        gust = np.nanmax(peaks["gust"][wide], axis=0, initial=-np.inf)
        total = {k: np.max([np.nansum(v[m], axis=0) for m in moved], axis=0) for k, v in amounts.items()}
        out["wind"].append(gust >= GUST_KT)
        out["gale"].append(gust >= STRONG_GUST_KT)
        out["storm"].append(peaks["storm"][wide].any(axis=0))
        out["cold"].append(np.nanmin(peaks["cold"][wide], axis=0, initial=np.inf) <= COLD_C)
        out["hot"].append(np.nanmax(peaks["hot"][wide], axis=0, initial=-np.inf) >= HOT_C)
        out["downpour"].append(total["rain"] >= HEAVY_RAIN_MM - 1e-3)
        out["snow"].append(total["snow"] >= SNOW_MM - 0.01)
        out["ice"].append(total["ice"] >= ICE_MM - 1e-3)
    return {k: np.array(v) for k, v in out.items()}


# ---------------------------------------------------------------- what was observed


def stations(output: str) -> None:
    """The airports within the largest radius of the 20."""
    found = {}
    for state in STATES:
        try:
            features = json.loads(_get(NETWORK.format(state)))["features"]
        except Exception as error:  # noqa: BLE001
            print("No network for", state, repr(error)[:100])
            continue
        for f in features:
            p, (lon, lat) = f["properties"], f["geometry"]["coordinates"][:2]
            found[p.get("sid") or f["id"]] = {"at": [lat, lon], "height": p.get("elevation"), "ends": p.get("archive_end")}
        time.sleep(1)
    print(len(found), "airports in all")
    out = {}
    for name, about in found.items():
        near = {s: float(distance_km(*at, *about["at"])) for s, at in STATIONS.items()}
        near = {s: round(km, 1) for s, km in near.items() if km <= max(RADII) and s != name
                and abs((about["height"] or 0) - (found[s]["height"] or 0)) <= HIGHER}
        gone = about["ends"] and str(about["ends"])[:10] < past.START.isoformat()
        if (near or name in STATIONS) and not gone:
            out[name] = {"at": about["at"], "near": near}
    missing = set(STATIONS) - set(out)
    assert not missing, missing
    print(len(out), "near the 20:", {s: sum(s in o["near"] for o in out.values()) for s in STATIONS})
    Path(output).write_text(json.dumps(out, indent=0))


def hourly(reports: list, official: dict, begin: datetime, hours: int):
    """One airport's reports as (hour, 1) arrays for ``judge``, each hour ending at begin + n; and hours with a temperature."""
    from collections import Counter

    from synoptic_charts.daily import feels_like

    peaks = {"gust": np.full(hours, np.nan), "storm": np.zeros(hours, bool), "cold": np.full(hours, np.nan), "hot": np.full(hours, np.nan)}
    amounts, warm = {k: np.zeros(hours) for k in ("rain", "snow", "ice")}, np.zeros(hours, bool)

    def slot(t):
        return int(np.ceil((t - begin).total_seconds() / 3600))

    thunder = [r["time"] for r in reports if "TS" in r["codes"]]
    for r in reports:
        n = slot(r["time"])
        if not 0 <= n < hours:
            continue
        warm[n] |= r["tmpf"] is not None
        peaks["storm"][n] |= "TS" in r["codes"]
        for _, v in r["winds"]:
            peaks["gust"][n] = np.fmax(peaks["gust"][n], v)
        if None not in (r["tmpf"], r["sknt"], r["relh"]):
            felt = float(feels_like((r["tmpf"] - 32) / 1.8, r["sknt"], r["relh"]))
            peaks["cold"][n], peaks["hot"][n] = np.fmin(peaks["cold"][n], felt), np.fmax(peaks["hot"][n], felt)
    # Peak gusts between reports; one far above any other wind near it, without thunder, is a sensor error.
    winds = np.array([[(t - begin).total_seconds() / 3600, v] for r in reports for t, v in r["winds"]]).reshape(-1, 2)
    storms = np.array([(t - begin).total_seconds() / 3600 for t in thunder])
    for t, v in {p for r in reports for p in r["peaks"]}:
        n, at = slot(t), (t - begin).total_seconds() / 3600
        if 0 <= n < hours:
            around = winds[np.abs(winds[:, 0] - at) <= 1, 1]
            if v <= 2 * max(around, default=v) or (np.abs(storms - at) <= 12).any():
                peaks["gust"][n] = np.fmax(peaks["gust"][n], v)
    # Gauges count up from one hourly report to the next.
    if reports:
        minute, groups = Counter(r["time"].minute for r in reports).most_common(1)[0][0], {}
        for r in reports:
            ends = r["time"].replace(minute=minute) + timedelta(hours=r["time"].minute > minute)
            groups.setdefault(slot(ends), []).append(r)
        for n, group in groups.items():
            liquid = max((r["liquid"] or 0 for r in group), default=0) * INCH
            if liquid > 0 and 0 <= n < hours:
                celsius = next(((r["tmpf"] - 32) / 1.8 for r in group if r["tmpf"] is not None), None)
                kinds = _kinds(" ".join(r["codes"] for r in group), celsius)
                for kind in kinds:
                    amounts["ice" if kind in ("sleet", "freezing rain") else kind][n] += liquid / len(kinds)
    # The official daily totals decide how much; the hourly reports only when, and what kind.
    snowing = {slot(r["time"]) for r in reports if "SN" in r["codes"]}
    for name, day in official.items():
        a, b = (int((midnight(date.fromisoformat(name) + timedelta(days=k)) - begin).total_seconds() // 3600) + 1 for k in (0, 1))
        if a < 0 or b > hours:
            continue
        own, now = slice(a, b), slice(a, b)
        measured, liquid, depth = sum(v[now].sum() for v in amounts.values()), day.get("precip"), day.get("snow")
        if liquid is not None and measured > 0:
            for v in amounts.values():
                v[own] *= liquid * INCH / measured
        if depth is not None:
            fell = amounts["snow"][own]
            if fell.sum() > 0:
                amounts["snow"][own] = fell * depth * INCH / 10 / fell.sum()
            else:
                when = [n for n in range(a, b) if n in snowing] or list(range(a, b))
                amounts["snow"][when] = depth * INCH / 10 / len(when)
    return {k: v[:, None] for k, v in peaks.items()}, {k: v[:, None] for k, v in amounts.items()}, warm


def fetch(names: list, begin: datetime, end: datetime) -> dict:
    every, days.STATIONS = days.STATIONS, dict.fromkeys(names)
    try:
        return days.fetch_reports(begin, end)
    finally:
        days.STATIONS = every


def official_of(name: str, year: int) -> dict:
    rows = json.loads(_get(f"{OFFICIAL}?station=K{name}&year={year}"))["results"]
    return {r["valid"]: {k: _number(r.get(k)) for k in ("precip", "snow")} for r in rows}


def observed(name: str, reports: list, official: dict, wanted: list) -> dict:
    """{hazard: for each day, bits of SLACK, or -1 where the day is unknown} at one airport."""
    begin = midnight(wanted[0]) - timedelta(hours=24)
    hours = int((midnight(wanted[-1]) - begin).total_seconds() // 3600) + 72
    peaks, amounts, warm = hourly(reports, official, begin, hours)
    times, out = np.array([begin + timedelta(hours=n) for n in range(hours)]), {h: [] for h in HAZARDS}
    for day in wanted:
        a, b = midnight(day), midnight(day + timedelta(days=1))
        first = int((a - begin).total_seconds() // 3600)
        near = slice(first - 13, first + 40)
        if warm[first + 1 : first + 25].sum() < 20:
            for h in HAZARDS:
                out[h].append(-1)
            continue
        found = judge(times[near], {k: v[near] for k, v in peaks.items()}, {k: v[near] for k, v in amounts.items()}, a, b, 1)
        for h in HAZARDS:
            out[h].append(int(sum(int(found[h][n, 0]) << n for n in range(len(SLACK)))))
    return out


def observe(year: int, folder: str) -> None:
    Path(folder).mkdir(parents=True, exist_ok=True)
    around, out = json.loads(AROUND.read_text()), {}
    wanted = [d for d in past.DAYS if d.year == year]
    for name in around:
        begun = time.time()
        reports = fetch([name], midnight(wanted[0]) - timedelta(hours=14), midnight(wanted[-1]) + timedelta(hours=40)).get(name, [])
        if name not in STATIONS and not any(r["peaks"] for r in reports):
            print(year, name, len(reports), "reports, no peak winds: left out", flush=True)
            continue
        official = {**official_of(name, year), **(official_of(name, year + 1) if wanted[-1].month == 12 and year < past.END.year else {})}
        out[name] = {"official": bool(official), **observed(name, reports, official, wanted)}
        print(year, name, len(reports), "reports,", sum(v >= 0 for v in out[name]["wind"]), "days,", f"{time.time() - begun:.0f} s", flush=True)
        time.sleep(1)
    (Path(folder) / f"near-observed-{year}.json").write_text(json.dumps({"first": wanted[0].isoformat(), "count": len(wanted), "airports": out}))


# ---------------------------------------------------------------- what was forecast


@lru_cache(maxsize=1)
def spots():
    """Grid points around the 20: (rows, columns), the airport each belongs to, and its distance; the nearest as 0 km."""
    rows, columns, owner, km = [], [], [], []
    near = past.nearest(STATIONS.values())
    for n, (lat, lon) in enumerate(STATIONS.values()):
        i, j = near[0][n], near[1][n]
        for a in range(i - 4, i + 5):
            for b in range(j - 5, j + 6):
                away = float(distance_km(lat, lon, 90 - a / 4, b / 4 - 360))
                if (a, b) == (i, j) or away <= max(RADII):
                    rows.append(a), columns.append(b), owner.append(n), km.append(0.0 if (a, b) == (i, j) else away)
    return (np.array(rows), np.array(columns)), np.array(owner), np.array(km)


@lru_cache(maxsize=1)
def land() -> np.ndarray:
    points, _, km = spots()
    found = past.read_time(datetime(2026, 12, 1, 12), 24, ":LAND:surface:", points)
    return (next(iter(found.values())) >= 0.5) | (km == 0)


def one(task) -> list:
    """One day from one run: [day, ahead, problem, {hazard: bits for each airport}]."""
    from synoptic_charts.daily import STORM_CAPE

    name, ahead = task
    day = date.fromisoformat(name)
    cycle, a, b = datetime(day.year, day.month, day.day, 12) - timedelta(days=ahead), midnight(day), midnight(day + timedelta(days=1))
    leads = [t for t in range(3, 169, 3) if a - timedelta(hours=max(SLACK)) < cycle + timedelta(hours=t) <= b + timedelta(hours=max(SLACK))]
    try:
        use = land()
        points, owner, km = spots()
        points, owner, km = (points[0][use], points[1][use]), owner[use], km[use]
        first = past.read_time(cycle, leads[0] - 3, ":APCP:surface:0-", points)
        if first is None:
            return [name, ahead, "missing", None]
        total, rows = first["tp", 0, 0, leads[0] - 3], []
        for lead in leads:
            found = past.read_time(cycle, lead, past.wanted(), points)
            if found is None:
                return [name, ahead, "missing", None]
            rows.append(past.ground(found, lead, total))
            total = found["tp", 0, 0, lead]
    except Exception as error:  # noqa: BLE001
        traceback.print_exc()
        return [name, ahead, repr(error)[:200], None]

    def field(value):
        return np.array([[value(p) for p in r] for r in rows], dtype=float)

    peaks = {"gust": field(lambda p: p["gust"]), "cold": field(lambda p: p["feels"]), "hot": field(lambda p: p["feels"]),
             "storm": field(lambda p: p["cape"] >= STORM_CAPE and p["precipitation"] >= 1 and p["kind"] == "rain") > 0}
    amounts = {k: field(lambda p: p["precipitation"] * (p["kind"] in kinds)) for k, kinds in (  # noqa: B023
        ("rain", ("rain",)), ("snow", ("snow",)), ("ice", ("sleet", "freezing rain")))}
    found = judge([cycle + timedelta(hours=t) for t in leads], peaks, amounts, a, b, 3)
    return [name, ahead, "", {h: [int(sum(int(found[h][n][(owner == s) & (km <= r)].any()) << bit(r, t) for r in RADII for n, t in enumerate(SLACK)))
                                  for s in range(len(STATIONS))] for h in HAZARDS}]


def forecast(share: int, shares: int, folder: str) -> None:
    Path(folder).mkdir(parents=True, exist_ok=True)
    tasks = [(d.isoformat(), k) for d in past.DAYS[share::shares] for k in past.AHEAD]
    begun, rows = time.time(), []
    with ProcessPoolExecutor(5) as pool:
        for n, row in enumerate(pool.map(one, tasks), 1):
            rows.append(row)
            if row[2]:
                print("PROBLEM", *row[:3], flush=True)
            if n % 20 == 0:
                print(n, "of", len(tasks), f"{(time.time() - begun) / n:.1f} s each", flush=True)
    (Path(folder) / f"near-forecast-{share:02d}.json").write_text(json.dumps(rows))
    print("DONE", len(rows), "with problems:", sum(bool(r[2]) for r in rows), f"{time.time() - begun:.0f} s")


# ---------------------------------------------------------------- together


def together(forecasts: list, airports: list, wanted: list) -> dict:
    """The bits as the archive keeps them: "said/near ..." (ahead, day, airport) and "seen/near ..." (day, airport)."""
    gap, names, around = -32768, list(STATIONS), json.loads(AROUND.read_text())
    out = {f"said/near {h}": np.full((len(past.AHEAD), len(wanted), len(names)), gap, "<i2") for h in HAZARDS}
    out.update({f"seen/near {h}": np.full((len(wanted), len(names)), gap, "<i2") for h in HAZARDS})
    for name, ahead, problem, found in forecasts:
        if not problem:
            for h, bits in found.items():
                out[f"said/near {h}"][past.AHEAD.index(ahead), (date.fromisoformat(name) - wanted[0]).days] = bits
    for part in airports:
        first = (date.fromisoformat(part["first"]) - wanted[0]).days
        here = slice(first, first + part["count"])
        for n, place in enumerate(names):
            if place not in part["airports"]:
                continue
            for h in HAZARDS:
                own = np.array(part["airports"][place][h])
                bits = np.zeros(len(own), int)
                for other, seen in part["airports"].items():
                    km = 0.0 if other == place else around[other]["near"].get(place)
                    if km is not None:
                        v = np.maximum(np.array(seen[h]), 0)
                        for r in RADII:
                            if km <= r:
                                bits |= v << (RADII.index(r) * len(SLACK))
                out[f"seen/near {h}"][here, n] = np.where(own >= 0, bits, gap)
    return out


def add(about: dict, whole: dict, near: dict) -> tuple:
    """The archive's own numbers with the bits beside them."""
    steps = {**about["steps"], **{k: 1 for k in near}}
    return {**about, "steps": steps, "near": {"km": list(RADII), "hours": list(SLACK)}}, {**whole, **near}


def lately(wanted: list) -> dict:
    """The bits for some recent days, for the weekly update."""
    around = json.loads(AROUND.read_text())
    with ProcessPoolExecutor(5) as pool:
        forecasts = list(pool.map(one, [(d.isoformat(), k) for d in wanted for k in past.AHEAD]))
    if any(r[2] and r[2] != "missing" for r in forecasts):
        raise SystemExit(f"Forecasts nearby could not be read, so nothing was added: {[r[:3] for r in forecasts if r[2]][:10]}")
    names, airports = list(around), {}
    for n in range(0, len(names), 20):
        reports = fetch(names[n : n + 20], midnight(wanted[0]) - timedelta(hours=14), midnight(wanted[-1]) + timedelta(hours=40))
        for name in names[n : n + 20]:
            years = sorted({d.year for d in (*wanted, wanted[-1] + timedelta(days=1))})
            official = {k: v for y in years for k, v in official_of(name, y).items()} if around[name]["official"] else {}
            airports[name] = observed(name, reports.get(name, []), official, wanted)
    return together(forecasts, [{"first": wanted[0].isoformat(), "count": len(wanted), "airports": airports}], wanted)


def table(folder: str, archive: str) -> None:
    """Adds the bits to the archive, and keeps in ``nearby.json`` only the airports that were used."""
    from synoptic_charts.past import complete, happened, read, said_so

    def files(pattern):
        return [json.loads(p.read_text()) for p in sorted(Path(folder).rglob(pattern))]

    about, whole = read(archive)
    whole = {k: v for k, v in whole.items() if "near" not in k}
    parts, around = files("near-observed-*.json"), json.loads(AROUND.read_text())
    near = together([r for f in files("near-forecast-*.json") for r in f], parts, past.DAYS)
    # At no distance and no slack this must be what the archive already says.
    plain = {k: np.where(v == -32768, np.nan, v * about["steps"][k]) for k, v in whole.items() }
    seen, said = happened({k[5:]: v for k, v in plain.items() if k.startswith("seen/")}), said_so(complete({k[5:]: v for k, v in plain.items() if k.startswith("said/")}))
    for h in HAZARDS:
        for kind, old in (("said", said[h].astype(float)), ("seen", seen[h])):
            new = near[f"{kind}/near {h}"]
            both = (new != -32768) & np.isfinite(old)
            a, b = (new & 1)[both] == 1, old[both] == 1
            print(f"{kind} {h:9s} known {both.mean():.1%}  archive {b.sum()}, here {a.sum()}, both {(a & b).sum()}")
    used = {n: {**about_it, "official": any(p["airports"].get(n, {}).get("official") for p in parts)}
            for n, about_it in around.items() if any(n in p["airports"] for p in parts)}
    AROUND.write_text(json.dumps(used, separators=(",", ":")).replace("},\"", "},\n\"") + "\n")
    print(len(used), "airports used,", sum(v["official"] for v in used.values()), "with official daily totals")
    past.write(*add(about, whole, near), archive)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    acts = {"stations": (stations, 1), "observe": (lambda y, f: observe(int(y), f), 2), "forecast": (lambda a, b, f: forecast(int(a), int(b), f), 3), "table": (table, 2)}
    if what not in acts or len(rest) != acts[what][1]:
        sys.exit(__doc__)
    acts[what][0](*rest)
