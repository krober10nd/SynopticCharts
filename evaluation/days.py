"""Score the day view on past days in the Northeast against airport reports.

    python evaluation/days.py run 0 12 results/     # the first of 12 shares of the days
    python evaluation/days.py score results/

Everything here was settled before any result was seen:

* STORMS were picked by hand for their impacts, so they show what the day view
  misses. ORDINARY days come from the calendar alone (the 10th and 25th of each
  month for a year), so they show how often it cries wolf. They are never mixed.
* A day runs from midnight to midnight in the Northeast. The forecast is the
  12 UTC GFS run 1, 2 or 4 days before, read by the app's own code.
* What was observed gets its icons from the same rule and limits as the
  forecast (``daily.impacts``), with two differences. Snow counts from the
  official snowfall at 10 to 1 where there is one, because gauges at airports
  catch too little snow. A thunderstorm counts when the airport reported one.
* Sky cover is not scored: airports do not see cloud above 12,000 feet.

Two rules about the observations were added after the first runs. Hourly gauge readings
were sometimes far off (11 inches in freezing rain where the official total was
1.6), so the official daily total is used, and the hourly reports only divide it
between rain, snow, sleet and freezing rain. And a peak gust more than double any
other wind reported within the hour is dropped unless there was thunder: Boston's
sensor gave 121 kt in the blizzard of February 2026.

If the day view is changed because of these scores, add fresh days to test it.
"""

import csv
import io
import json
import sys
import tempfile
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np

STORMS = {
    "2021-09-01": "remnants of Ida", "2021-10-27": "coastal storm", "2022-01-29": "blizzard", "2022-02-04": "ice and sleet",
    "2022-04-19": "late coastal storm", "2023-02-04": "extreme cold", "2023-02-23": "ice", "2023-03-14": "coastal storm",
    "2023-07-10": "Vermont floods", "2023-08-07": "severe thunderstorms", "2023-09-29": "New York floods",
    "2024-01-07": "snow", "2024-02-13": "snow", "2024-06-20": "heat", "2024-08-18": "Connecticut floods",
    "2024-12-11": "wind and rain", "2025-01-21": "cold", "2025-02-16": "wind and mixed precipitation", "2025-06-24": "heat",
    "2025-12-19": "wind and rain", "2026-01-25": "snow and sleet", "2026-02-23": "blizzard",
}
ORDINARY = [f"{y}-{m:02d}-{d}" for y, m in [(2024, 12)] + [(2025, m) for m in range(1, 12)] for d in (10, 25)]
DAYS = [*STORMS, *ORDINARY]
AHEAD = [1, 2, 4]
ZONE = ZoneInfo("America/New_York")
STATIONS = {
    "ISP": (40.794, -73.102), "JFK": (40.639, -73.764), "LGA": (40.779, -73.880), "EWR": (40.683, -74.169),
    "BDR": (41.158, -73.129), "BDL": (41.938, -72.682), "PVD": (41.722, -71.433), "BOS": (42.361, -71.010),
    "PWM": (43.642, -70.304), "CON": (43.195, -71.502), "BTV": (44.468, -73.150), "ALB": (42.748, -73.803),
    "SYR": (43.111, -76.104), "BUF": (42.941, -78.736), "BGM": (42.208, -75.981), "MDT": (40.193, -76.763),
    "PHL": (39.873, -75.227), "ACY": (39.452, -74.567), "DCA": (38.847, -77.035), "CAR": (46.871, -68.017),
}
REPORTS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
OFFICIAL = "https://mesonet.agron.iastate.edu/json/cli.py"
INCH = 25.4

# ---------------------------------------------------------------- what was observed


def _get(url: str) -> str:
    for wait in (5, 20, 60, None):
        try:
            with urlopen(Request(url, headers={"User-Agent": "SynopticCharts"}), timeout=60) as reply:
                return reply.read().decode("utf-8")
        except OSError as error:
            if wait is None:
                raise
            print("Trying again:", error, flush=True)
            time.sleep(wait)


def _number(value):
    """A number, None if missing, and 0 for a trace."""
    if value in ("T", "0.0001"):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_reports(text: str) -> dict:
    """Airport reports by station, in time order, times in UTC."""
    out = {}
    for row in csv.DictReader(line for line in io.StringIO(text) if not line.startswith("#")):
        at = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M")
        winds = [(at, v) for v in (_number(row["sknt"]), _number(row["gust"])) if v is not None]
        peak, peaks = _number(row["peak_wind_gust"]), []
        if peak is not None:
            try:
                peaks.append((datetime.strptime(row["peak_wind_time"][:16].replace("T", " "), "%Y-%m-%d %H:%M"), peak))
            except (TypeError, ValueError):
                pass
        codes = "" if row["wxcodes"] in ("M", None) else row["wxcodes"]
        out.setdefault(row["station"], []).append({
            "time": at, "tmpf": _number(row["tmpf"]), "relh": _number(row["relh"]), "sknt": _number(row["sknt"]),
            "winds": winds, "peaks": peaks, "liquid": _number(row["p01i"]), "codes": codes})
    return {k: sorted(v, key=lambda r: r["time"]) for k, v in out.items()}


def fetch_reports(start: datetime, end: datetime, stations=tuple(STATIONS)) -> dict:
    query = [("station", s) for s in stations]
    query += [("data", d) for d in ("tmpf", "relh", "sknt", "gust", "peak_wind_gust", "peak_wind_time", "p01i", "wxcodes")]
    for number, t in ((1, start), (2, end)):
        query += [(f"{n}{number}", getattr(t, n)) for n in ("year", "month", "day", "hour", "minute")]
    query += [("tz", "Etc/UTC"), ("format", "onlycomma"), ("missing", "M"), ("trace", "T"), ("direct", "no"),
              ("report_type", 3), ("report_type", 4)]
    return read_reports(_get(f"{REPORTS}?{urlencode(query)}"))


def fetch_official(station: str, day: str) -> dict:
    """The National Weather Service's daily climate report: degrees Fahrenheit and inches."""
    rows = json.loads(_get(f"{OFFICIAL}?{urlencode({'station': 'K' + station, 'year': day[:4]})}"))["results"]
    row = next((r for r in rows if r.get("valid") == day), {})
    return {k: _number(row.get(k)) for k in ("high", "low", "precip", "snow")}


def _kinds(codes: str, celsius) -> set:
    found = set()
    for code in codes.split():
        if "FZRA" in code or "FZDZ" in code:
            found.add("freezing rain")
        elif "RA" in code or "DZ" in code:
            found.add("rain")
        if "PL" in code:
            found.add("sleet")
        if "SN" in code or "SG" in code:
            found.add("snow")
    # Nothing reported, or an unknown kind: go by the temperature.
    return found or {"snow" if celsius is not None and celsius <= 0 else "rain"}


def observed_day(reports: list, day: date, official: dict, zone=ZONE):
    """What an airport saw in a day, or None if too many hours are missing."""
    from synoptic_charts.daily import KINDS, feels_like, impacts

    def here(t):
        return t.replace(tzinfo=timezone.utc).astimezone(zone).replace(tzinfo=None)

    mine = [r for r in reports if here(r["time"]).date() == day]
    warm = [r for r in mine if r["tmpf"] is not None]
    if len({here(r["time"]).hour for r in warm}) < 20:
        return None
    # Precipitation counts up from one hourly report to the next, specials between them included.
    minute = Counter(r["time"].minute for r in reports).most_common(1)[0][0]
    hours = {}
    for r in reports:
        ends = r["time"].replace(minute=minute) + timedelta(hours=r["time"].minute > minute)
        if here(ends).date() == day:
            hours.setdefault(ends, []).append(r)
    amounts = dict.fromkeys(KINDS, 0.0)
    for group in hours.values():
        liquid = max((r["liquid"] or 0 for r in group), default=0) * INCH
        if liquid > 0:
            celsius = next(((r["tmpf"] - 32) / 1.8 for r in group if r["tmpf"] is not None), None)
            kinds = _kinds(" ".join(r["codes"] for r in group), celsius)
            for kind in kinds:
                amounts[kind] += liquid / len(kinds)
    measured, liquid = sum(amounts.values()), official.get("precip")
    if liquid is not None and measured > 0:
        amounts = {k: v * liquid * INCH / measured for k, v in amounts.items()}
    elif liquid:
        celsius = [(r["tmpf"] - 32) / 1.8 for r in warm]
        kinds = _kinds(" ".join(r["codes"] for r in mine), sum(celsius) / len(celsius))
        amounts = {k: liquid * INCH / len(kinds) * (k in kinds) for k in KINDS}
    gusts, dropped, thunder = [v for r in reports for t, v in r["winds"] if here(t).date() == day], [], any("TS" in r["codes"] for r in mine)
    for t, v in {p for r in reports for p in r["peaks"] if here(p[0]).date() == day}:
        around = [w for r in reports for at, w in r["winds"] if abs(at - t) <= timedelta(hours=1)]
        (dropped if not thunder and v > 2 * max(around, default=v) else gusts).append(v)
    felt = [float(feels_like((r["tmpf"] - 32) / 1.8, r["sknt"], r["relh"])) for r in warm
            if r["sknt"] is not None and r["relh"] is not None]
    if not gusts or not felt:
        return None
    high, low = max(r["tmpf"] for r in warm), min(r["tmpf"] for r in warm)
    # The same day seen only at the forecast's times, every 3 hours.
    looks = []
    for h in range(0, 48, 3):
        t = datetime(day.year, day.month, day.day) + timedelta(hours=h)
        if here(t - timedelta(minutes=1)).date() == day:
            near = min(warm, key=lambda r: abs(r["time"] - t))
            if abs(near["time"] - t) <= timedelta(minutes=40):
                looks.append(near["tmpf"])
    snowfall = official.get("snow")
    judged = dict(amounts) if snowfall is None else {**amounts, "snow": snowfall * INCH / 10}
    seen = {"high": high, "low": low, "gust": max(gusts), "amounts": amounts, "felt": [min(felt), max(felt)],
            "storm": thunder, "snowfall": snowfall, "official": official,
            "measured": measured, "dropped": dropped, "looks": [max(looks), min(looks)] if len(looks) == 8 else None}
    seen["icons"] = impacts(judged, seen["storm"], seen["gust"], *seen["felt"])
    return seen


# ---------------------------------------------------------------- what was forecast


def forecast_day(day) -> dict:
    """The same numbers from the app's own ``Day``."""
    from synoptic_charts.daily import impacts, STORM_CAPE

    m = day.moments
    storm = any(x.cape >= STORM_CAPE and x.precipitation >= 1 and x.kind == "rain" for x in m)
    felt = [min(x.feels for x in m), max(x.feels for x in m)]
    icons = impacts(day.amounts, storm, day.gust.gust, *felt)
    assert icons == day.icons[: len(icons)], "the day view judges days differently"
    return {"high": max(x.temperature for x in m) * 1.8 + 32, "low": min(x.temperature for x in m) * 1.8 + 32,
            "gust": day.gust.gust, "amounts": day.amounts, "felt": felt, "storm": storm, "icons": icons}


def run(share: int, shares: int, folder: str) -> None:
    from synoptic_charts.app import build
    from synoptic_charts.daily import group_days

    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    for name in DAYS[share::shares]:
        day = date.fromisoformat(name)
        reports = fetch_reports(datetime(day.year, day.month, day.day), datetime(day.year, day.month, day.day) + timedelta(hours=33))
        seen = {}
        for s in STATIONS:
            found = observed_day(reports.get(s, []), day, fetch_official(s, name))
            if found:
                seen[s] = found
        print(name, len(seen), "airports; peaks dropped:", {s: o["dropped"] for s, o in seen.items() if o["dropped"]}, flush=True)
        rows = []
        for ahead in AHEAD:
            cycle, began = datetime(day.year, day.month, day.day, 12) - timedelta(days=ahead), time.time()
            leads = [t for t in range(3, 121, 3) if (cycle + timedelta(hours=t, minutes=-1)).replace(
                tzinfo=timezone.utc).astimezone(ZONE).date() == day]
            with tempfile.TemporaryDirectory() as work:
                paths = []
                for lead in leads:
                    path = str(Path(work) / f"{lead}.npz")
                    for left in (2, 1, 0):
                        try:
                            build({"kind": "maps", "model": "GFS", "cycle": f"{cycle:%Y%m%d%H}", "lead": lead}, path, work)
                            break
                        except Exception as error:  # noqa: BLE001
                            print("  failed", cycle, lead, repr(error)[:200], flush=True)
                            if left:
                                time.sleep(20)
                    paths.append(path if Path(path).exists() else None)
                for s, found in seen.items():
                    group = group_days(paths, leads, cycle, *STATIONS[s], zone=ZONE)[day]
                    if group["day"]:
                        rows.append({"day": name, "ahead": ahead, "station": s, "forecast": forecast_day(group["day"]), "observed": found})
            print(f"  {ahead} days ahead: {len(leads)} times in {time.time() - began:.0f} s", flush=True)
        (out / f"{name}.json").write_text(json.dumps(rows))


# ---------------------------------------------------------------- scores

FLAGS = {
    "ice": "Freezing rain or sleet", "storm": "Thunderstorms", "snow": "Snow, 1 in or more", "wind": "Gusts of 40 kt",
    "gale": "Gusts of 50 kt", "downpour": "Heavy rain, 1 in", "cold": "Dangerous cold", "hot": "Dangerous heat", "wet": "Any rain or snow, 0.04 in",
}


def flags(one: dict) -> set:
    """Everything that applies to a day, not only what the icon shows."""
    worst = one["icons"][: one["icons"].index("")]
    out = set(worst)
    if one["gust"] >= 50:
        out.add("gale")
    if out & {"ice", "snow", "downpour"} or {"snow", "rain"} & set(one["icons"]) or sum(one["amounts"].values()) >= 1:
        out.add("wet")
    return out


def total(one: dict) -> float:
    """Liquid in inches."""
    return sum(one["amounts"].values()) / INCH


def tally(rows: list) -> dict:
    """For each kind of day: airport-days said, happened and both, and the number of dates each covers."""
    out = {}
    for flag in FLAGS:
        said = [r for r in rows if flag in flags(r["forecast"])]
        happened = [r for r in rows if flag in flags(r["observed"])]
        out[flag] = {"said": len(said), "happened": len(happened), "both": sum(flag in flags(r["observed"]) for r in said),
                     "said dates": len({r["day"] for r in said}), "dates": len({r["day"] for r in happened})}
    return out


def errors(rows: list) -> dict:
    """Forecast minus observed: high and low in degrees Fahrenheit, gusts in kt, liquid and snow in inches."""
    def pair(r, name):
        f, o = r["forecast"], r["observed"]
        official = o["official"]
        if name in ("high", "low"):
            return f[name], official[name] if official.get(name) is not None else o[name]
        if name == "gust":
            return (f["gust"], o["gust"]) if max(f["gust"], o["gust"]) >= 25 else None
        if name == "liquid":
            seen = official["precip"] if official.get("precip") is not None else total(o)
            return (total(f), seen) if max(total(f), seen) >= 0.1 else None
        snow = f["amounts"]["snow"] / INCH * 10
        return None if o["snowfall"] is None or max(snow, o["snowfall"]) < 1 else (snow, o["snowfall"])

    out = {}
    for name in ("high", "low", "gust", "liquid", "snowfall"):
        pairs = np.array([p for p in (pair(r, name) for r in rows) if p], dtype=float).reshape(-1, 2)
        d = pairs[:, 0] - pairs[:, 1]
        out[name] = {"n": len(d)} if not len(d) else {
            "n": len(d), "typical": float(np.abs(d).mean()), "bias": float(d.mean()), "seen": float(pairs[:, 1].mean()),
            "range": [float(v) for v in np.percentile(d, [10, 90])]}
    return out


def score(folder: str) -> dict:
    data = [r for p in sorted(Path(folder).rglob("????-??-??.json")) for r in json.loads(p.read_text())]
    first = {(r["day"], r["station"]): r["observed"] for r in data}.values()
    print("Check of the observations: own reading of the reports minus the official daily report")
    for name, own in (("high", lambda o: o["high"]), ("low", lambda o: o["low"]), ("precip", lambda o: o["measured"] / INCH)):
        d = np.array([own(o) - o["official"][name] for o in first if o["official"].get(name) is not None])
        if d.size:
            print(f"  {name}: n={d.size}, average {d.mean():+.2f}, typical {np.abs(d).mean():.2f}, largest {np.abs(d).max():.2f}")
    print("Seen only every 3 hours, as the forecast is, minus the official daily report")
    for i, name in enumerate(("high", "low")):
        d = np.array([o["looks"][i] - o["official"][name] for o in first if o["looks"] and o["official"].get(name) is not None])
        if d.size:
            print(f"  {name}: n={d.size}, average {d.mean():+.2f}")
    print("Peak gusts dropped as sensor errors:", [(day, s, o["dropped"]) for (day, s), o in {
        (r["day"], r["station"]): r["observed"] for r in data}.items() if o["dropped"]])
    result = {}
    for group, days in (("STORMS", set(STORMS)), ("ORDINARY", set(ORDINARY))):
        for ahead in AHEAD:
            rows = [r for r in data if r["day"] in days and r["ahead"] == ahead]
            if not rows:
                continue
            found = result[group, ahead] = {"flags": tally(rows), "errors": errors(rows)}
            print(f"\n{group}, {ahead} days ahead: {len(rows)} airport-days on {len({r['day'] for r in rows})} dates")
            for flag, t in found["flags"].items():
                if t["said"] or t["happened"]:
                    print(f"  {FLAGS[flag]:26s} said {t['said']:3d} ({t['said dates']:2d} dates), right {t['both']:3d};"
                          f" happened {t['happened']:3d} ({t['dates']:2d} dates), caught {t['both']:3d}")
            for name, e in found["errors"].items():
                if e["n"]:
                    print(f"  {name:9s} n={e['n']:3d} typical error {e['typical']:5.2f}, average {e['bias']:+5.2f},"
                          f" 10 to 90% {e['range'][0]:+.2f} to {e['range'][1]:+.2f}, observed {e['seen']:.2f}")
            icons = Counter((next(i for i in r["forecast"]["icons"] + ["dry"] if i), next(i for i in r["observed"]["icons"] + ["dry"] if i)) for r in rows)
            print("  icon, forecast > observed:", ", ".join(f"{a}>{b} {n}" for (a, b), n in icons.most_common()))
    print("\nEach airport, 1 day ahead: average error in high, low, gust")
    for s in STATIONS:
        e = errors([r for r in data if r["station"] == s and r["ahead"] == 1])
        print(f"  {s}", *(f"{e[k]['bias']:+.1f}" if e[k]["n"] else "-" for k in ("high", "low", "gust")))
    print("\nROWS day ahead station | forecast then observed: high low gust liquid snow ice felt-low felt-high storm icons")
    for r in data:
        o = r["observed"]
        def short(x, snow):
            a = x["amounts"]
            return (f"{x['high']:.0f} {x['low']:.0f} {x['gust']:.0f} {total(x):.2f} {snow} {(a['freezing rain'] + a['sleet']) / INCH:.2f}"
                    f" {x['felt'][0]:.0f} {x['felt'][1]:.0f} {int(x['storm'])} {'/'.join(x['icons'])}")
        print("ROW", r["day"], r["ahead"], r["station"], "|", short(r["forecast"], f"{r['forecast']['amounts']['snow'] / INCH * 10:.1f}"),
              "|", short(o, o["snowfall"]), "|", *(o["official"].get(k) for k in ("high", "low", "precip")))
    return result


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        sys.exit(__doc__)
