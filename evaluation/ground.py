"""Which radar echoes reach the ground, and as what: the Radar view's answers against airport reports.

    python evaluation/ground.py run 0 16 results/     # part 0 of 16
    python evaluation/ground.py score results/

The latest results are in evaluation/scores/ground.txt.

How it was done, settled before any result was seen except where noted:

* Echoes: the two sets of 96 dates of ``radar.py``, 10 minutes before the hour, when most airports report. Every airport in
  the lower 48 whose weather sensor was working and that had a mean echo of 10 dBZ or more within about 5 km. Landed means it reported
  precipitation of any kind. What the app uses was chosen and fitted on the first set; the scores come from the second.
* Onsets: every second day from mid-November to March since 2021, at hours that move through the day. Precipitation that began at an
  airport within 6 hours, where the model had -8 to 16 C at 2 m. The chance of ice is for those the model would begin as rain in air
  above freezing. It was chosen and fitted on dates before July 2024; the scores come from later ones.
* Airport readings are those out by the time of the forecast. The airport being judged is left out, so its neighbors speak for it, as
  they would for any place without one.
* Each call to land or not, at even odds, is also judged leniently: right if any airport within 40 km agrees within an hour.
  This was added after the first run, and changes nothing the app uses.
* Resampling is by date, since airports on one date are not independent.
* Airports rarely report sleet unless an observer adds it, and miss some drizzle.
"""

import csv
import io
import json
import sys
import tempfile
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from radar import FIT, TEST  # noqa: E402

REPORTS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
STATIONS = "https://mesonet.agron.iastate.edu/geojson/network/AZOS.geojson"
# Every second day of the cold half of the year, at hours that move through the day.
WINTER = [d + timedelta(hours=(3 * n) % 24) for n, d in enumerate(
    datetime(y, 11, 16) + timedelta(days=k) for y in range(2021, 2027) for k in range(0, 136, 2)) if d < datetime(2026, 12, 22)]
LEADS = [0, 1, 2, 3, 6]  # hours
NEAR_KM = 40.0  # for the lenient score
RAIN, SNOW, SLEET, FREEZING, OTHER, INOPERATIVE = 1, 2, 4, 8, 16, 32


def _get(url, data=None):
    for wait in (15, 40, 90, 180, 300, None):
        try:
            with urlopen(Request(url, data=data, headers={"User-Agent": "SynopticCharts"}), timeout=120) as reply:
                return reply.read().decode("utf-8", "replace")
        except OSError as error:
            if wait is None:
                raise
            print("Trying again:", error, flush=True)
            time.sleep(wait)


def stations():
    out = {}
    for f in json.loads(_get(STATIONS))["features"]:
        lon, lat = f["geometry"]["coordinates"][:2]
        if f["properties"].get("country") == "US" and 24.5 < lat < 49.5 and -125 < lon < -66.5:
            out[f["properties"]["sid"]] = lat, lon, float(f["properties"].get("elevation") or 0)
    return out


def code_bits(codes, metar):
    bits = INOPERATIVE if "PWINO" in metar or "AO2" not in metar else 0
    for code in codes.split():
        if code.startswith("VC"):
            continue
        if "FZRA" in code or "FZDZ" in code:
            bits |= FREEZING
        elif "RA" in code or "DZ" in code:
            bits |= RAIN
        if "PL" in code or "GS" in code:
            bits |= SLEET
        if "SN" in code or "SG" in code:
            bits |= SNOW
        if "UP" in code or "GR" in code:
            bits |= OTHER
    return bits


def number(v):
    if v == "T":
        return 0.001
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def reports(names, start, end):
    """By station: (minutes from start, T and Td in C, inches in the hour, bits)."""
    out, names = {}, sorted(names)
    for k in range(0, len(names), 550):
        query = [("station", s) for s in names[k : k + 550]] + [("data", d) for d in ("tmpf", "dwpf", "p01i", "wxcodes", "metar")]
        for n, t in ((1, start), (2, end)):
            query += [(f"{a}{n}", getattr(t, a)) for a in ("year", "month", "day", "hour", "minute")]
        query += [("tz", "Etc/UTC"), ("format", "onlycomma"), ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", 3), ("report_type", 4)]
        text = _get(f"{REPORTS}?{urlencode(query)}")
        for row in csv.DictReader(line for line in io.StringIO(text) if not line.startswith("#")):
            at = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M")
            codes = "" if row["wxcodes"] in ("M", None) else row["wxcodes"]
            out.setdefault(row["station"], []).append(((at - start).total_seconds() / 60, (number(row["tmpf"]) - 32) / 1.8, (number(row["dwpf"]) - 32) / 1.8,
                                                       number(row["p01i"]), code_bits(codes, row["metar"] or "")))
        time.sleep(4)
    return {k: np.array(sorted(v)) for k, v in out.items()}


def neighbors_say(seen, names, start, when, below, ids):
    """How much warmer than the model the airports around each of these have the air and its wet bulb, C, (airport, 2), as of a time."""
    from synoptic_charts.data import airports

    rows = [(*names[k], start + timedelta(minutes=float(m)), t, d) for k, r in seen.items() for m, t, d in r[:, :3] if np.isfinite(t + d)]
    readings = airports.make_readings(rows, when)
    off, good = airports.errors(readings, *below.at_airports(readings))
    lat, lon = (np.array([names[k][n] for k in ids]) for n in (0, 1))
    return airports.spread(readings.lat[good], readings.lon[good], off[good], lat, lon, but_itself=True)


def under_echoes(t0, names, config):
    """One date: for each airport with an echo, what the app has to go by and says, and what was reported."""
    from synoptic_charts import radar as R
    from synoptic_charts.below import COOLED, kinds, shifted
    from synoptic_charts.data import mrms

    t0 = t0 - timedelta(minutes=10)
    wanted = [t0 + timedelta(minutes=10 * k) for k in range(-6, 1)]
    listed = mrms.available(wanted[0] - mrms.APART, t0 + mrms.APART)
    picked = [mrms.nearest(listed, t) for t in wanted]
    low = mrms.nearest(mrms.available(t0 - mrms.APART, t0 + mrms.APART, mrms.LOWEST), t0)
    if any(p is None for p in [*picked, low]):
        return []
    images, times, lowest = [mrms.fetch(p[1]) for p in picked], [p[0] for p in picked], mrms.fetch(low[1])
    around = R.fetch_surroundings(times[0], t0 + timedelta(hours=12), config, now=t0)
    below = R.fetch_below(times[0], t0)
    scene = R.work_out(images, times, around, R.fetch_hrrr(times[-1], 12), below, [None] * 6 + [lowest])
    start = t0 - timedelta(minutes=70)
    seen = reports(names, start, t0 + timedelta(hours=6, minutes=20))
    everyone = seen
    seen = {k: r for k, r in seen.items() if not (r[:, 4].astype(int) & INOPERATIVE).any()}
    ids = sorted(seen)
    neighbors = neighbors_say(everyone, names, start, t0, below, ids)
    i, j = (np.array([int(np.argmin(abs(axis - names[k][n]))) for k in ids]) for n, axis in enumerate((R.CHANCE_LAT, R.CHANCE_LON)))
    out = []
    # Reports as (minutes, whether anything fell) by airport, and the airports within 40 km of each.
    fell = {k: np.column_stack([r[:, 0] - 70, (r[:, 4].astype(int) & 31) > 0]) for k, r in seen.items()}
    lat, lon = (np.array([names[k][n] for k in ids]) for n in (0, 1))
    close = {k: [ids[q] for q in np.flatnonzero(R._distance_km(y, x, lat, lon) <= NEAR_KM)] for k, y, x in zip(ids, lat, lon)}
    for h in LEADS:
        n = scene.minutes.index(60 * h) + 1 if h else 0
        column, echo, margin, fading = R.under(scene, n, R.fading_down(images[-1], lowest), below)
        said = scene.ground.lands[len(scene.images) - 1 + n]
        here = _pick(column, i, j)
        kind = kinds(shifted(here, *neighbors.T), COOLED)
        for k, a, b, what in zip(ids, i, j, kind):
            r = seen[k]
            off = np.abs(r[:, 0] - 70 - 60 * h - 3)
            if off.min() <= 9 and np.isfinite(margin[a, b]) and echo[a, b] >= 10:
                out.append([h, *(None if v != v else round(float(v), 1) for v in (echo[a, b], margin[a, b], fading[a, b])),
                            int(said[a, b]), int(what), int(r[off.argmin(), 4]) & 31, *nearby([fell[q] for q in close[k]], 60 * h)])
    return out


def _pick(column, i, j):
    from synoptic_charts.below import FIELDS, Column

    return Column(*(getattr(column, f)[..., i, j] for f in FIELDS))


def nearby(reports, minute):
    """Whether any of these airports had precipitation within an hour of a time, and whether any had none."""
    wet = np.concatenate([r[abs(r[:, 0] - minute) <= 60, 1] for r in reports])
    return [int((wet > 0).any()), int((wet == 0).any())]


def onsets(t0, names):
    """One winter date: precipitation that began within 6 hours, what the app would have said of ice, and what came."""
    from synoptic_charts import radar as R
    from synoptic_charts.below import COOLED, chance_of_ice, humidity_of, ice_signs, kinds, shifted, wet_bulb
    from synoptic_charts.mixing import saturation_vapor_pressure

    start = t0 - timedelta(minutes=75)
    seen, below = reports(names, start, t0 + timedelta(hours=10)), R.fetch_below(t0, t0)
    cases = []
    for k, r in seen.items():
        bits, t = r[:, 4].astype(int), r[:, 0] - 75
        first = np.flatnonzero(bits & 31)
        if (bits & INOPERATIVE).any() or not first.size or not 0 < t[first[0]] <= 360:
            continue
        n = first[0]
        after = (t >= t[n]) & (t <= t[n] + 185)
        came = int(np.bitwise_or.reduce(bits[after])) & 15
        if not (t[:n] >= t[n] - 80).any() or not came:
            continue
        # What the airport itself had just before, and its temperature 1, 2 and 3 hours later if it was still falling.
        own, later = [None, None], []
        before = [m for m in range(n) if np.isfinite(r[m, 1:3]).all() and t[n] - t[m] <= 80]
        if before:
            air, dew = r[before[-1], 1:3]
            own = [round(air, 1), round(float(wet_bulb(air + 273.15, humidity_of(saturation_vapor_pressure(dew + 273.15), 990.0), 990.0)) - 273.15, 1)]
        for h in (1, 2, 3):
            m = [q for q in np.flatnonzero(after) if abs(t[q] - t[n] - 60 * h) <= 20 and bits[q] & 31 and np.isfinite(r[q, 1])]
            later.append(round(float(r[m[0], 1]), 1) if m else None)
        cases.append((k, float(t[n]), came, int(bits[n]) & 15, own, later))
    if not cases:
        return []
    neighbors = neighbors_say(seen, names, start, t0, below, [c[0] for c in cases])
    out = []
    for (k, minute, came, first, own, later), off in zip(cases, neighbors):
        lat, lon = names[k][:2]
        i, j = (np.array([int(np.argmin(abs(axis - v)))]) for axis, v in ((R.CHANCE_LAT, lat), (R.CHANCE_LON, lon)))
        c, off = _pick(below.at(t0 + timedelta(minutes=minute)), i, j), off[:, None]
        if not np.isfinite(c.now).all() or not -8 <= c.now[3, 0] <= 16:
            continue
        chances = [None if np.isnan(p[0]) else round(float(p[0]), 3) for p in (chance_of_ice(c), chance_of_ice(c, off))]
        could = bool(kinds(c, 0)[0] == 0 and c.now[3, 0] > 0 >= c.cooled[3, 0] and kinds(c)[0] != 0)
        out.append([round(minute), came, first, *chances, int(could), int(kinds(c, COOLED)[0]), int(kinds(shifted(c, *off), COOLED)[0]),
                    *(round(float(v), 3) for v in (*ice_signs(c)[:, 0], *off[:, 0])), round(lat, 3), round(lon, 3), *own, *later])
    return out


def run(part, parts, folder):
    from synoptic_charts import Config

    Path(folder).mkdir(parents=True, exist_ok=True)
    names = stations()
    for name, dates in (("echoes", FIT + TEST), ("onsets", WINTER)):
        for t0 in dates[part::parts]:
            begun = time.time()
            with tempfile.TemporaryDirectory() as cache:
                try:
                    found = under_echoes(t0, names, Config(cache_dir=Path(cache), output_dir=Path(cache))) if name == "echoes" else onsets(t0, names)
                except Exception:
                    traceback.print_exc()
                    continue
            (Path(folder) / f"{name}-{t0:%Y%m%d%H}.json").write_text(json.dumps(found))
            print(name, t0, len(found), "airports", round(time.time() - begun), "s", flush=True)


# ---------------------------------------------------------------- scores


def fit(x, y):
    """Logistic regression by Newton's method; the constant comes first."""
    x = np.column_stack([np.ones(len(y)), x])
    w = np.zeros(x.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-x @ w))
        w = w + np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-6 * np.eye(len(w)), x.T @ (y - p))
    return w


def score(folder):
    sets = {"fit": FIT, "test": TEST}
    data = {}
    for name, dates in sets.items():
        rows = [[n, *r] for n, t in enumerate(dates) for r in _read(folder, "echoes", t)]
        data[name] = np.array(rows, dtype=float)
        print("ROW dates", name, len({r[0] for r in rows}), "cases", len(rows))
    random = np.random.default_rng(0)
    for h in LEADS:
        a, b = (d[d[:, 1] == h] for d in (data["fit"], data["test"]))
        landed = lambda d: (d[:, 7] > 0).astype(float)  # noqa: E731
        parts = lambda d: {"echo": d[:, [2]], "echo and air": np.column_stack([d[:, 2], np.clip(d[:, 3], -30, 30)]),  # noqa: E731
                           "with lowest beam": np.column_stack([d[:, 2], np.clip(d[:, 3], -30, 30), np.nan_to_num(np.clip(d[:, 4], -30, 0))])}
        y, usual = landed(b), landed(a).mean()
        said = {}
        for name, x in parts(a).items():
            keep = np.isfinite(a[:, 4]) if name == "with lowest beam" else np.ones(len(a), bool)
            w = fit(x[keep], landed(a)[keep])
            said[name] = 1 / (1 + np.exp(-(w[0] + parts(b)[name] @ w[1:])))
            print(f"ROW {h} h {name} fitted:", w.round(3).tolist())
        said["the app"] = b[:, 5] / 100
        miss = {k: (p - y) ** 2 for k, p in said.items()}
        none = (usual - y) ** 2
        print(f"ROW {h} h, {len(y)} cases, {y.mean():.0%} landed; skill:", ", ".join(f"{k} {1 - m.sum() / none.sum():.3f}" for k, m in miss.items()))
        by = np.array([[none[b[:, 0] == n].sum(), *(m[b[:, 0] == n].sum() for m in miss.values())] for n in range(len(TEST))])
        again = by[random.integers(0, len(by), (2000, len(by)))].sum(1)
        skill = 1 - again[:, 1:] / again[:, :1]
        for one, other in (("echo and air", "echo"), ("with lowest beam", "echo and air"), ("the app", "echo")):
            gap = skill[:, list(miss).index(one)] - skill[:, list(miss).index(other)]
            print(f"ROW {h} h {one} less {other}: {np.quantile(gap, 0.05):+.3f} to {np.quantile(gap, 0.95):+.3f}")
        k = np.minimum((said["the app"] * 10).astype(int), 9)
        print(f"ROW {h} h percent said/landed:", " ".join(f"{100 * said['the app'][k == n].mean():.0f}/{100 * y[k == n].mean():.0f}" for n in range(10) if (k == n).sum() >= 50))
        for low, high in ((10, 20), (20, 30), (30, 80)):
            mine = (b[:, 2] >= low) & (b[:, 2] < high)
            for words, m in (("hatched", mine & (b[:, 5] < 50)), ("not hatched", mine & (b[:, 5] >= 50))):
                if m.sum():
                    print(f"ROW {h} h, {low} to {high} dBZ, {words}: {m.sum()} cases on {len(set(b[m, 0]))} dates, {y[m].mean():.0%} landed")
        for words, call in (("echo alone", said["echo"] >= 0.5), ("the app", said["the app"] >= 0.5)):
            exact, lenient = np.where(call, y > 0, y == 0), np.where(call, b[:, 8] > 0, b[:, 9] > 0)
            print(f"ROW {h} h, calls by {words}: right at the airport {exact.mean():.0%}, within 40 km and an hour {lenient.mean():.0%}; "
                  f"of {call.sum()} to land {exact[call].mean():.0%} and {lenient[call].mean():.0%}, of {(~call).sum()} to evaporate {exact[~call].mean():.0%} and {lenient[~call].mean():.0%}")
        typed = b[(b[:, 7].astype(int) & 15) > 0]
        bits = typed[:, 7].astype(int)
        seen = np.where(bits & FREEZING, 1, np.where(bits & SLEET, 2, np.where(bits & SNOW, 3, 0)))
        cold = (typed[:, 6] > 0) | (seen > 0)
        print(f"ROW {h} h type: {len(typed)} cases, {(typed[:, 6] == seen).mean():.0%} right; anything but rain: hits over hits, misses and false alarms "
              f"{((typed[:, 6] > 0) & (seen > 0)).sum() / cold.sum():.2f}; table", [[int(((seen == i) & (typed[:, 6] == j)).sum()) for j in range(4)] for i in range(4)])

    score_ice(folder, random)


SINCE = datetime(2024, 7, 1)  # winter dates from here on are for testing


def score_ice(folder, random):
    rows = np.array([[n, *r] for n, t in enumerate(WINTER) for r in _read(folder, "onsets", t)], dtype=float)
    date, came, first = rows[:, 0].astype(int), rows[:, 2].astype(int), rows[:, 3].astype(int)
    plain, said, could, signs, off = rows[:, 4], rows[:, 5], rows[:, 6] > 0, rows[:, 9:12], rows[:, 12:14]
    late, rain = np.array([t >= SINCE for t in WINTER])[date], np.isfinite(said)
    y = ((came & 14) > 0).astype(float)
    a, b = rain & ~late, rain & late
    print(f"ROW ice, onsets the model would begin as rain: fitted on {a.sum()} on {len(set(date[a]))} dates, tested on {b.sum()} on {len(set(date[b]))}; "
          f"{y[b].mean():.1%} of these had snow, sleet or freezing rain within 3 hours")
    for words, x in (("without airports", signs), ("with airports", np.column_stack([signs, off]))):
        print(f"ROW ice, {words}, fitted:", fit(x[a], y[a]).round(3).tolist())
    rule = np.where(could, y[a & could].mean(), y[a & ~could].mean())
    chances = {"the rule it replaces": rule, "without airports": plain, "with airports": said}
    dates = np.unique(date[b])
    none = np.array([((y[a].mean() - y[b & (date == d)]) ** 2).sum() for d in dates])
    miss = {k: np.array([((p - y)[b & (date == d)] ** 2).sum() for d in dates]) for k, p in chances.items()}
    again = random.integers(0, len(dates), (2000, len(dates)))
    skill = {k: 1 - m[again].sum(1) / none[again].sum(1) for k, m in miss.items()}
    print("ROW ice skill:", ", ".join(f"{k} {1 - m.sum() / none.sum():.3f}" for k, m in miss.items()))
    for one, other in (("without airports", "the rule it replaces"), ("with airports", "without airports")):
        low, high = np.quantile(skill[one] - skill[other], [0.05, 0.95])
        print(f"ROW ice skill, {one} less {other}: {low:+.3f} to {high:+.3f}")
    place = np.radians(rows[:, 14:16])
    where = 6371 * np.stack([np.cos(place[:, 0]) * np.cos(place[:, 1]), np.cos(place[:, 0]) * np.sin(place[:, 1]), np.sin(place[:, 0])], axis=1)

    def around(what, calls):
        """For each onset of the test, whether anything like this was within 40 km on that date."""
        out = np.zeros(len(rows), bool)
        for d in dates:
            m, c = np.flatnonzero(b & (date == d)), np.flatnonzero(late & (date == d) & what)
            out[m] = (np.linalg.norm(where[m][:, None] - where[c][None], axis=2) <= NEAR_KM).any(axis=1) if c.size else False
        return out[calls]

    for words, call in (("the rule it replaces", could), ("without airports, 30% or more", plain >= 0.3), ("with airports, 30% or more", said >= 0.3), ("with airports, 50% or more", said >= 0.5)):
        yes, turned = b & call, b & (y > 0)
        print(f"ROW ice calls, {words}: {yes.sum()} on {len(set(date[yes]))} dates; right {y[yes].mean():.0%}, within 40 km {around(y > 0, yes).mean():.0%}; "
              f"found {call[turned].mean():.0%} of {turned.sum()} that turned, within 40 km {around(b & call, turned).mean():.0%}")
    for low, high in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 100)):
        m = b & (said >= low / 100) & (said < high / 100 + (high == 100))
        print(f"ROW ice record ({low}, {high}, {m.sum()}, {len(set(date[m]))}, {100 * y[m].mean():.0f}); said {100 * said[m].mean():.0f}")
    freezing = (came & FREEZING) > 0
    for words, k in (("by the model's air", rows[:, 7]), ("with airports", rows[:, 8])):
        for name, m in (("before July 2024", ~late), ("since", late)):
            print(f"ROW freezing rain within 3 hours of an onset, type {words}, {name}: {((k == 1) & freezing & m).sum()} found, {((k != 1) & freezing & m).sum()} missed, "
                  f"{((k == 1) & ~freezing & m).sum()} false alarms")
    air, wet = rows[:, 16], rows[:, 17]
    with np.errstate(invalid="ignore"):
        wide = (air - wet >= 2) & (air >= -1) & (air <= 12) & (wet <= 2.5)
        for n, h in enumerate((1, 2, 3)):
            part = ((air - rows[:, 18 + n]) / (air - wet))[wide & np.isfinite(rows[:, 18 + n])]
            print(f"ROW cooling toward the wet bulb after {h} h, where 2 C or more apart: {len(part)} cases, median {np.median(part):.2f}, middle half {np.quantile(part, 0.25):.2f} to {np.quantile(part, 0.75):.2f}")


def _read(folder, name, t):
    path = next(iter(Path(folder).rglob(f"{name}-{t:%Y%m%d%H}.json")), None)
    return json.loads(path.read_text()) if path else []


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        score(sys.argv[2])
