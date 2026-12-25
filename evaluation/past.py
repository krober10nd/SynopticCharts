"""Every day since March 2021 in the Northeast: what the GFS said, and what airports then saw.

    python evaluation/past.py observe 2021 results/      # airport reports, one year
    python evaluation/past.py forecast 0 12 results/     # forecasts, the first of 12 shares of the days
    python evaluation/past.py table results/ archive.npz # both together, in the small file the app reads
    python evaluation/past.py update added.npz           # the days since then, added to those already there

``days.py`` scores a few days, partly picked by hand. This takes them all, so that
false alarms and misses are both counted fairly and similar forecasts can be found.

Settled before any result was seen:

* Every day from START to END. START is six days after version 16 of the GFS began,
  so that every forecast here comes from the version still in use.
* The 12 UTC run 1, 2, 3 and 4 days before, at the airports of ``days.py``, read
  by the app's own ``daily.at_the_ground`` and judged by its own ``daily.impacts``.
* Observations are read by ``days.observed_day``, whose rules are already settled.

``update`` runs every Monday (``.github/workflows/record.yml``) and does the same for the days since END.
Only the record grows: how forecasts are matched is not refitted. It stops, adding nothing, if the
contents of the GFS files change, since that is how a new version would show.
"""

import json
import re
import sys
import time
import traceback
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import days  # noqa: E402
from days import OFFICIAL, STATIONS, ZONE, _get, _number, observed_day  # noqa: E402

START, END = date(2021, 3, 28), date(2026, 12, 22)
WAIT = 2  # days until the reports of a day are in
AGAIN = 7  # days at the end collected again, for reports that came later
SAME_VERSION = ()  # dates ("2027-01-31") on which the contents of the GFS files changed but the version did not
DAYS = [START + timedelta(days=k) for k in range((END - START).days + 1)]
AHEAD = [1, 2, 3, 4]
BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
NUMBERS = ["temperature", "feels", "wind", "gust", "jet", "cape", "precipitation"]

# ---------------------------------------------------------------- what was observed


def reports_of(station: str, year: int) -> list:
    """A year of one airport's reports, a few hours over."""
    every, days.STATIONS = days.STATIONS, {station: STATIONS[station]}
    try:
        return days.fetch_reports(datetime(year, 1, 1), datetime(year + 1, 1, 2)).get(station, [])
    finally:
        days.STATIONS = every


def judge(station: str, year: int, reports: list, wanted: list) -> list:
    """What one airport saw on each of the days wanted in a year."""
    times = [r["time"] for r in reports]
    found = json.loads(_get(f"{OFFICIAL}?station=K{station}&year={year}"))["results"]
    official = {r["valid"]: {k: _number(r.get(k)) for k in ("high", "low", "precip", "snow")} for r in found}
    rows = []
    for day in wanted:
        if day.year != year:
            continue
        begin = datetime(day.year, day.month, day.day)
        part = reports[bisect_left(times, begin) : bisect_left(times, begin + timedelta(hours=33))]
        seen = observed_day(part, day, official.get(day.isoformat(), {}))
        if seen:
            rows.append({"day": day.isoformat(), "station": station, **seen})
    print(year, station, len(reports), "reports,", len(rows), "days", flush=True)
    return rows


def observe(year: int, folder: str) -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for station in STATIONS:
        rows += judge(station, year, reports_of(station, year), DAYS)
        time.sleep(1)
    (out / f"observed-{year}.json").write_text(json.dumps(rows))


# ---------------------------------------------------------------- what was forecast

_session = None


def get(url: str, headers=None) -> bytes:
    """Fetch, keeping connections open. None if there is no such file."""
    global _session
    import requests

    if _session is None:
        _session = requests.Session()
        _session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=16))
    for wait in (1, 4, 15, 40, None):
        try:
            reply = _session.get(url, headers=headers, timeout=60)
            if reply.status_code in (403, 404):
                return None
            if reply.status_code in (200, 206):
                return reply.content
            problem = reply.status_code
        except requests.RequestException as error:
            problem = repr(error)[:100]
        if wait is None:
            raise OSError(f"{url}: {problem}")
        time.sleep(wait)


def spans(index: str, wanted: str, gap: int = 100_000) -> list:
    """Byte ranges of the records that match, neighbors joined."""
    lines = [line.split(":", 2) for line in index.splitlines() if line]
    out = []
    for n, (_, start, about) in enumerate(lines):
        if re.search(wanted, ":" + about):
            start, end = int(start), int(lines[n + 1][1]) - 1 if n + 1 < len(lines) else None
            if out and out[-1][1] is not None and start - out[-1][1] < gap:
                out[-1][1] = end
            else:
                out.append([start, end])
    return out


def wanted() -> str:
    from synoptic_charts.mixing import LEVELS

    levels = "|".join(map(str, LEVELS["GFS"]))
    return (rf":(?:(?:TMP|SPFH|UGRD|VGRD):(?:{levels}) mb|(?:PRES|GUST|CAPE):surface|(?:TMP|SPFH):2 m above ground"
            r"|(?:UGRD|VGRD):10 m above ground):\d+ (?:hour|day) fcst|:APCP:surface:0-")


def nearest(places) -> tuple:
    """Row and column of the quarter-degree grid point nearest each place."""
    return tuple(np.array([[round((90 - lat) * 4), round((lon % 360) * 4) % 1440] for lat, lon in places]).T)


def at_points(data: bytes, points: tuple) -> dict:
    """{(short name, level, steps): value at each grid point}."""
    import eccodes as ec

    from synoptic_charts.data.fields import split_messages

    out = {}
    for message in split_messages(data):
        handle = ec.codes_new_from_message(message)
        try:
            rows, columns = ec.codes_get(handle, "Nj"), ec.codes_get(handle, "Ni")
            first, step = ec.codes_get(handle, "latitudeOfFirstGridPointInDegrees", float), ec.codes_get(handle, "jDirectionIncrementInDegrees", float)
            assert first == 90 and rows * columns == 721 * 1440 and ec.codes_get(handle, "longitudeOfFirstGridPointInDegrees", float) == 0
            values = ec.codes_get_values(handle).reshape(rows, columns)
            begin, _, end = str(ec.codes_get(handle, "stepRange", str)).partition("-")
            assert step == 0.25
            out.setdefault((ec.codes_get(handle, "shortName", str), ec.codes_get(handle, "level"), int(begin), int(end or begin)), values[points])
        finally:
            ec.codes_release(handle)
    return out


def read_time(cycle: datetime, lead: int, search: str, points: tuple = None) -> dict:
    """The fields asked for at one time, at the airports unless points are given."""
    url = f"{BUCKET}/gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/gfs.t{cycle:%H}z.pgrb2.0p25.f{lead:03d}"
    index = get(url + ".idx")
    if index is None:
        return None
    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(lambda s: get(url, {"Range": f"bytes={s[0]}-{'' if s[1] is None else s[1]}"}), spans(index.decode(), search)))
    return at_points(b"".join(parts), nearest(STATIONS.values()) if points is None else points)


def ground(found: dict, lead: int, before) -> list:
    """What ``daily.at_the_ground`` makes of one time, for each point."""
    from synoptic_charts.daily import at_the_ground
    from synoptic_charts.mixing import KNOTS, LEVELS, make_columns, mix

    at = {(name, level): v for (name, level, begin, end), v in found.items() if begin == end}
    levels = LEVELS["GFS"]
    aloft = [np.stack([at[name, p] for p in levels])[:, None] for name in ("t", "q", "u", "v")]
    near = {k: at[name, level][None] for k, name, level in (
        ("pressure", "sp", 0), ("temperature", "2t", 2), ("q", "2sh", 2), ("u", "10u", 10), ("v", "10v", 10), ("gust", "gust", 0), ("cape", "cape", 0))}
    many = aloft[0].shape[-1]
    # Heights are worked out from pressure and temperature, so the ones given here are not used.
    c = make_columns([0.0], np.arange(many), levels, np.zeros_like(aloft[0]), *aloft, near)
    mixed = mix(c)
    out = []
    for n in range(many):
        column = {k: getattr(c, k)[:, 0, n] for k in ("height", "theta_v", "humidity", "u", "v")}
        rain = max(float(found["tp", 0, 0, lead][n] - before[n]), 0.0)
        out.append(at_the_ground("GFS", column, near["gust"][0, n], near["cape"][0, n], rain,
                                 float(mixed.wind[0, n]) * KNOTS, float(mixed.jet[0, n]) * KNOTS))
    return out


def one(task) -> list:
    """One day from one run: rows of [day, ahead, station, times]."""
    name, ahead = task
    day = date.fromisoformat(name)
    cycle = datetime(day.year, day.month, day.day, 12) - timedelta(days=ahead)
    leads = [t for t in range(3, 121, 3) if (cycle + timedelta(hours=t, minutes=-1)).replace(
        tzinfo=timezone.utc).astimezone(ZONE).date() == day]
    try:
        first = read_time(cycle, leads[0] - 3, ":APCP:surface:0-")
        if first is None:
            return [name, ahead, "missing", None]
        total, times = first["tp", 0, 0, leads[0] - 3], []
        for lead in leads:
            found = read_time(cycle, lead, wanted())
            if found is None:
                return [name, ahead, "missing", None]
            times.append(ground(found, lead, total))
            total = found["tp", 0, 0, lead]
    except Exception as error:  # noqa: BLE001
        traceback.print_exc()
        return [name, ahead, repr(error)[:200], None]
    return [name, ahead, "", {s: [{k: t[n][k] if k == "kind" else round(t[n][k], 2) for k in [*NUMBERS, "kind"]} for t in times]
                              for n, s in enumerate(STATIONS)}]


def forecast(share: int, shares: int, folder: str) -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(d.isoformat(), a) for d in DAYS[share::shares] for a in AHEAD]
    begun, rows = time.time(), []
    with ProcessPoolExecutor(5) as pool:
        for n, row in enumerate(pool.map(one, tasks), 1):
            rows.append(row)
            if row[2]:
                print("PROBLEM", *row[:3], flush=True)
            if n % 20 == 0:
                print(n, "of", len(tasks), f"{(time.time() - begun) / n:.1f} s each", flush=True)
    (out / f"forecast-{share:02d}.json").write_text(json.dumps(rows))
    print("DONE", len(rows), "with problems:", sum(bool(r[2]) for r in rows), f"{time.time() - begun:.0f} s")


# ---------------------------------------------------------------- the file the app reads

# Kept as whole steps of this size. Degrees Celsius, kt, mm and J/kg.
SAID = {"high": 0.1, "low": 0.1, "gust": 0.1, "jet": 0.1, "rain": 0.1, "snow": 0.1, "sleet": 0.05, "freezing rain": 0.05,
        "felt low": 0.1, "felt high": 0.1, "cape": 1, "wet cape": 1, "burst": 0.1}
SEEN = {"high": 0.1, "low": 0.1, "gust": 1, "rain": 0.1, "snow": 0.1, "sleet": 0.05, "freezing rain": 0.05,
        "felt low": 0.1, "felt high": 0.1, "thunder": 1, "snowfall": 2.54}  # snowfall in mm, reported to 0.1 in
KINDS = ("rain", "snow", "sleet", "freezing rain")


def summary(times: list) -> dict:
    """A forecast day in the numbers that days are matched on."""
    wet = [t for t in times if t["precipitation"] >= 1 and t["kind"] == "rain"]
    return {
        "high": max(t["temperature"] for t in times), "low": min(t["temperature"] for t in times),
        "gust": max(t["gust"] for t in times), "jet": max(t["jet"] for t in times),
        **{k: sum(t["precipitation"] for t in times if t["kind"] == k) for k in KINDS},
        "felt low": min(t["feels"] for t in times), "felt high": max(t["feels"] for t in times),
        "cape": max(t["cape"] for t in times), "wet cape": max((t["cape"] for t in wet), default=0),
        "burst": max(t["precipitation"] for t in times)}


def together(forecasts: list, observations: list, wanted: list) -> tuple:
    """Forecasts and observations of the days wanted, as (about, numbers in whole steps)."""
    names, first = list(STATIONS), wanted[0]
    said = {k: np.full((len(AHEAD), len(wanted), len(names)), np.nan) for k in SAID}
    seen = {k: np.full((len(wanted), len(names)), np.nan) for k in SEEN}
    problems, dropped = [], 0
    for name, ahead, problem, stations in forecasts:
        if problem:
            problems.append((name, ahead, problem))
            continue
        d, a = (date.fromisoformat(name) - first).days, AHEAD.index(ahead)
        for s, times in stations.items():
            for k, v in summary(times).items():
                said[k][a, d, names.index(s)] = v
    for r in observations:
        d, n, official = (date.fromisoformat(r["day"]) - first).days, names.index(r["station"]), r["official"]
        dropped += bool(r["dropped"])
        row = {k: (official[k] if official.get(k) is not None else r[k]) - 32 for k in ("high", "low")}
        row = {k: v / 1.8 for k, v in row.items()}
        row.update(r["amounts"], gust=r["gust"], thunder=r["storm"])
        row["felt low"], row["felt high"] = r["felt"]
        row["snowfall"] = np.nan if r["snowfall"] is None else r["snowfall"] * days.INCH
        for k, v in row.items():
            seen[k][d, n] = v
    print("Forecasts missing:", len(problems), problems[:20])
    print("Airport-days with forecasts, by days ahead:", np.isfinite(said["gust"]).sum(axis=(1, 2)).tolist(),
          "with observations:", int(np.isfinite(seen["gust"]).sum()), "of", seen["gust"].size, "; days with a peak gust dropped:", dropped)
    about = {"model": "GFS", "version": 16, "first": first.isoformat(), "hour": 12, "ahead": AHEAD, "zone": str(ZONE),
             "stations": {s: list(at) for s, at in STATIONS.items()},
             "steps": {**{f"said/{k}": v for k, v in SAID.items()}, **{f"seen/{k}": v for k, v in SEEN.items()}}}
    whole = {}
    for group, arrays in (("said", said), ("seen", seen)):
        for k, v in arrays.items():
            w = np.rint(v / about["steps"][f"{group}/{k}"])
            whole[f"{group}/{k}"] = np.where(np.isfinite(w), np.clip(w, -32000, 32000), -32768).astype("<i2")
    return about, whole


def write(about: dict, whole: dict, output: str) -> None:
    with open(output, "wb") as file:
        np.savez_compressed(file, about=json.dumps(about), **whole)
    print("Wrote", Path(output).stat().st_size, "bytes")


def table(folder: str, output: str) -> None:
    def rows(pattern):
        return [r for path in sorted(Path(folder).rglob(pattern)) for r in json.loads(path.read_text())]

    write(*together(rows("forecast-*.json"), rows("observed-*.json"), DAYS), output)


# ---------------------------------------------------------------- the days since


def contents(day: date) -> set:
    """Which fields and levels a 24-hour forecast file from the 12 UTC run holds."""
    index = get(f"{BUCKET}/gfs.{day:%Y%m%d}/12/atmos/gfs.t12z.pgrb2.0p25.f024.idx")
    if index is None:
        raise RuntimeError(f"There is no GFS run of {day} 12 UTC to compare with")
    return {tuple(line.split(":")[3:5]) for line in index.decode().splitlines() if line}


def same_contents(runs: list) -> None:
    """Stop where the GFS files changed, which a new version of the model would do."""
    before = contents(runs[0])
    for run in runs[1:]:
        now = contents(run)
        if now != before and run.isoformat() not in SAME_VERSION:
            raise SystemExit(f"The GFS files changed on {run}: {len(now - before)} fields are new and {len(before - now)} are gone.\n"
                             "If this is a new version of the model, the record has to start again from it: forecasts of two versions\n"
                             "must not be mixed. If the version is the same, add the date to SAME_VERSION in evaluation/past.py.")
        before = now


def collect(wanted: list) -> tuple:
    """Forecasts and observations of some days in a row, or an error if too much is missing to keep."""
    same_contents([wanted[0] - timedelta(days=2) + timedelta(days=k) for k in range(len(wanted) + 1)])
    with ProcessPoolExecutor(5) as pool:
        forecasts = list(pool.map(one, [(d.isoformat(), a) for d in wanted for a in AHEAD]))
    failed = [r[:3] for r in forecasts if r[2]]
    if any(r[2] != "missing" for r in failed) or 2 * len(failed) > len(forecasts):
        raise SystemExit(f"Too many forecasts could not be read, so nothing was added: {failed[:10]}")
    begin = datetime(wanted[0].year, wanted[0].month, wanted[0].day)
    reports = days.fetch_reports(begin, begin + timedelta(days=len(wanted) - 1, hours=33))
    seen = [r for s in STATIONS for year in sorted({d.year for d in wanted}) for r in judge(s, year, reports.get(s, []), wanted)]
    for d in wanted:
        count = sum(r["day"] == d.isoformat() for r in seen)
        if 2 * count < len(STATIONS):
            raise SystemExit(f"Only {count} airports have a full day of reports on {d}, so nothing was added.")
    import nearby

    return nearby.add(*together(forecasts, seen, wanted), nearby.lately(wanted))


def update(path: str, today: date = None) -> int:
    """Add the days since the record ends, and say how many there were.

    The last week is collected again, because some reports come late.
    """
    from synoptic_charts import past

    shipped = past.Archive().last
    old = past.read(path) if Path(path).exists() else None
    if old and set(old[1]) != set(past.read(past.FILE)[1]):
        old = None  # from before the archive held more; all of it is collected again
    ends = max(shipped, past.Archive(added=path).last) if old else shipped
    until = (today or datetime.now(timezone.utc).date()) - timedelta(days=WAIT)
    if until <= ends:
        print("Nothing to add: the record already ends on", ends)
        return 0
    keep = max(shipped, ends - timedelta(days=AGAIN))
    new = collect([keep + timedelta(days=k + 1) for k in range((until - keep).days)])
    if old:
        count = (keep - date.fromisoformat(old[0]["first"])).days + 1
        if count > 0:
            new = past.join((old[0], {k: v[:, :count] if k.startswith("said/") else v[:count] for k, v in old[1].items()}), new)
    write(*new, path)
    print("The record went from", ends, "to", past.Archive(added=path).last)  # reading it back checks that it fits
    return (until - ends).days


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "observe":
        observe(int(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) == 5 and sys.argv[1] == "forecast":
        forecast(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) == 4 and sys.argv[1] == "table":
        table(*sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "update":
        update(sys.argv[2])
    else:
        sys.exit(__doc__)
