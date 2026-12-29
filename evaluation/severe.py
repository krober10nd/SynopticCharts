"""How well do instability and shear foretell severe thunderstorms? Not run yet: the app gives no chance until it is.

    python evaluation/severe.py reports results/        # storm reports, every year
    python evaluation/severe.py forecast 0 12 results/  # forecasts, the first of 12 shares of the days
    python evaluation/severe.py score results/          # fit on the earlier years, score the later ones once

Settled before any result was seen:

* Every third day from 1 March to 30 November, 2021 to 2026, all from version 16 of the GFS.
* The 00 UTC run, for 18, 21, 00 and 03 UTC of the first and the third day.
* Places: every full degree over land from 25 to 49N and 105 to 67W. West of that few storms are reported.
* A place had severe weather if a tornado, hail of 1 in or more, or a thunderstorm gust of 50 kt or wind
  damage was reported within 40 km, from 90 minutes before to 90 minutes after. For the day, within
  40 km between 16:30 and 04:30 UTC. That is the distance the Storm Prediction Center uses.
* Ingredients are the app's own (``synoptic_charts.severe``), and rain is the model's over the last 3 hours.
* The chance is a logistic fit to FEATURES on 2021 to 2024, and is scored on 2025 and 2026, once.
* It has to beat the usual rate for the place and month, instability alone, and the present icon's rule.
* Days are drawn again in blocks of a week for the uncertainty, since one storm fills many places.

Reports depend on people being there to make them, so chances will be too low where few people live.
"""

import csv
import io
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from past import get, nearest, read_time  # noqa: E402

YEARS, FITTED = range(2021, 2027), range(2021, 2025)
DAYS = [d for y in YEARS for d in (date(y, 3, 1) + timedelta(days=k) for k in range(0, 275, 3)) if date(2021, 3, 28) <= d <= date(2026, 11, 30)]
AHEAD = {1: (18, 21, 24, 27), 3: (66, 69, 72, 75)}
PLACES = [(float(lat), float(lon)) for lat in range(25, 50) for lon in range(-105, -66)]
KM, HALF_WINDOW = 40.0, timedelta(minutes=90)
REPORTS = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/lsr.py"
NUMBERS = ("potential", "cape", "shear", "helicity", "inhibition", "rain", "surface cape")
FEATURES = ("log potential", "helicity", "inhibition", "log rain")


# ---------------------------------------------------------------- what was reported


def severe_report(kind: str, size) -> bool:
    """Whether a local storm report counts, from its type code and magnitude (inches or mph)."""
    if kind in ("T", "D"):  # tornado, thunderstorm wind damage
        return True
    if size is None:
        return False
    return size >= 1.0 if kind == "H" else size >= 57.5 if kind == "G" else False


def read_reports(text: str) -> list:
    """[time, lat, lon] of each report that counts. A report sent twice is kept once."""
    out = set()
    for row in csv.DictReader(io.StringIO(text)):
        try:
            size = float(row["MAG"]) if row["MAG"] not in ("", "None", None) else None
            if severe_report(row["TYPECODE"], size):
                out.add((datetime.strptime(row["VALID"], "%Y%m%d%H%M").isoformat(), round(float(row["LAT"]), 2), round(float(row["LON"]), 2)))
        except (KeyError, ValueError, TypeError):
            continue
    return sorted(out)


def reports(folder: str) -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    found = []
    for year in YEARS:
        for month in range(3, 13):
            begin, end = date(year, month, 1), date(year + month // 12, month % 12 + 1, 1)
            data = get(f"{REPORTS}?wfo=ALL&sts={begin}T00:00Z&ets={end}T00:00Z&fmt=csv")
            some = read_reports(data.decode("utf-8", "replace")) if data else []
            print(year, month, len(some), "reports", flush=True)
            found += some
            time.sleep(1)
    (out / "reports.json").write_text(json.dumps(found))


def distance_km(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    h = np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def happened(found: list, begin: datetime, end: datetime) -> np.ndarray:
    """For each place, whether anything was reported near it in that time."""
    out = np.zeros(len(PLACES), dtype=bool)
    lat, lon = np.array(PLACES).T
    for when, a, b in found:
        if begin <= when <= end:
            out |= distance_km(lat, lon, a, b) <= KM
    return out


# ---------------------------------------------------------------- what was forecast


def wanted() -> str:
    from synoptic_charts.data.fields import only_wind
    from synoptic_charts.mixing import LEVELS

    low, high = "|".join(map(str, LEVELS["GFS"])), "|".join(map(str, only_wind("GFS")))
    return (rf":(?:(?:HGT|TMP|SPFH|UGRD|VGRD):(?:{low}) mb|(?:HGT|UGRD|VGRD):(?:{high}) mb|(?:PRES|CAPE|LAND):surface"
            r"|(?:CAPE|CIN):180-0 mb above ground|(?:TMP|SPFH):2 m above ground|(?:UGRD|VGRD):10 m above ground):(?:anl|\d+ (?:hour|day) fcst)"
            r"|:APCP:surface:0-")


def ingredients(found: dict, rain: np.ndarray) -> np.ndarray:
    """(place, number) for one time, by the app's own functions."""
    from synoptic_charts.data.fields import TimeFields, only_wind
    from synoptic_charts.mixing import KNOTS, LEVELS, make_columns
    from synoptic_charts.severe import storms_from

    at = {(name, level): v for (name, level, begin, end), v in found.items() if begin == end}
    many = rain.size
    t = TimeFields(np.array([40.0]), np.arange(many, dtype=float))
    for name, short in (("height", "gh"), ("temperature", "t"), ("q", "q"), ("u", "u"), ("v", "v")):
        for p in sorted({*LEVELS["GFS"], *only_wind("GFS")}):
            if (short, p) in at:
                t.aloft[name, p] = at[short, p][None]
    t.near = {k: at[key][None] for k, key in (("pressure", ("sp", 0)), ("temperature", ("2t", 2)), ("q", ("2sh", 2)), ("u", ("10u", 10)),
                                              ("v", ("10v", 10)), ("unstable cape", ("cape", 18000)), ("inhibition", ("cin", 18000)))}
    profile = (np.stack([t.aloft[n, p] for p in LEVELS["GFS"]]) for n in ("height", "temperature", "q", "u", "v"))
    s = storms_from(t, make_columns(t.lat, t.lon, LEVELS["GFS"], *profile, t.near), "GFS")
    return np.stack([s.potential[0], s.cape[0], s.shear[0] * KNOTS, s.helicity[0], s.inhibition[0], rain, at["cape", 0]], axis=1)


def one(task) -> tuple:
    day, ahead = date.fromisoformat(task[0]), task[1]
    cycle = datetime(day.year, day.month, day.day) - timedelta(days=ahead - 1)
    points, out, land = nearest(PLACES), [], None
    try:
        before = read_time(cycle, AHEAD[ahead][0] - 3, ":APCP:surface:0-", points)
        if before is None:
            return (*task, "missing", None)
        total = before["tp", 0, 0, AHEAD[ahead][0] - 3]
        for lead in AHEAD[ahead]:
            found = read_time(cycle, lead, wanted(), points)
            if found is None:
                return (*task, "missing", None)
            now = found["tp", 0, 0, lead]
            out.append(ingredients(found, np.maximum(now - total, 0)))
            total, land = now, found["lsm", 0, lead, lead]
    except Exception as error:  # noqa: BLE001
        traceback.print_exc()
        return (*task, repr(error)[:200], None)
    values = np.where(land[None, :, None] > 0.5, np.stack(out), np.nan)
    return (*task, "", np.round(values, 1).tolist())


def forecast(share: int, shares: int, folder: str) -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    rows, begun = [], time.time()
    with ProcessPoolExecutor(4) as pool:
        for n, row in enumerate(pool.map(one, [(d.isoformat(), a) for d in DAYS[share::shares] for a in AHEAD]), 1):
            rows.append(row)
            if row[2]:
                print("PROBLEM", *row[:3], flush=True)
            if n % 20 == 0:
                print(n, f"{(time.time() - begun) / n:.1f} s each", flush=True)
    (out / f"severe-{share:02d}.json").write_text(json.dumps(rows))


# ---------------------------------------------------------------- the score


def features(x: np.ndarray) -> np.ndarray:
    """(…, number) to (…, feature), each of order one."""
    get_ = lambda k: x[..., NUMBERS.index(k)]  # noqa: E731
    return np.stack([np.log1p(get_("potential") / 100), np.clip(get_("helicity"), -200, 600) / 200,
                     np.minimum(get_("inhibition"), 300) / 100, np.log1p(get_("rain"))], axis=-1)


def fit(x: np.ndarray, y: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """Logistic regression by Newton's method; the intercept comes first."""
    a = np.column_stack([np.ones(len(x)), x])
    b = np.zeros(a.shape[1])
    b[0] = np.log((y.mean() + 1e-9) / (1 - y.mean() + 1e-9))
    hold = ridge * np.eye(b.size)
    hold[0, 0] = 0

    def cost(b):
        z = a @ b
        return np.logaddexp(0, z).sum() - y @ z + 0.5 * b @ hold @ b

    now = cost(b)
    for _ in range(100):
        p = chance(b, x)
        step = np.linalg.solve((a.T * (p * (1 - p))) @ a + hold + 1e-9 * np.eye(b.size), a.T @ (y - p) - hold @ b)
        # A full step can overshoot where the two groups are nearly apart, so it is halved until it helps.
        while (then := cost(b + step)) > now and np.abs(step).max() > 1e-10:
            step = step / 2
        b, now = b + step, min(then, now)
        if np.abs(step).max() < 1e-8:
            break
    return b


def chance(b: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(b[0] + x @ b[1:], -30, 30)))


def day_chance(b: np.ndarray, each: np.ndarray) -> np.ndarray:
    """From the largest chance of the day's times to the chance for the day. ``b`` is fitted with ``fit``."""
    p = np.clip(each.max(axis=0), 1e-6, 1 - 1e-6)
    return chance(b, np.log(p / (1 - p))[..., None])


def usual(y: np.ndarray, months: np.ndarray, places: np.ndarray) -> dict:
    """Rate by month and 5-degree box, drawn toward the month's rate where cases are few."""
    out = {}
    box = [(int(lat // 5), int(lon // 5)) for lat, lon in PLACES]
    for m in np.unique(months):
        month = y[months == m].mean()
        for b in set(box):
            here = (months == m) & np.array([box[p] == b for p in range(len(box))])[places]
            out[int(m), b] = (y[here].sum() + 200 * month) / (here.sum() + 200)
    return out


def score(folder: str) -> None:
    found = [(datetime.fromisoformat(t), a, b) for t, a, b in json.loads(next(Path(folder).rglob("reports.json")).read_text())]
    by_day: dict = {}
    for r in found:
        by_day.setdefault(r[0].date(), []).append(r)
    rows = [r for p in sorted(Path(folder).rglob("severe-*.json")) for r in json.loads(p.read_text()) if not r[2]]
    for ahead in AHEAD:
        x, y, day_of, place_of, whole = [], [], [], [], []
        for name, a, _, values in rows:
            if a != ahead:
                continue
            day = date.fromisoformat(name)
            near = by_day.get(day, []) + by_day.get(day + timedelta(days=1), [])
            values = np.array([[[np.nan if v is None else v for v in p] for p in t] for t in values], dtype=float)
            ok = np.isfinite(values).all(axis=(0, 2))
            times = [datetime(day.year, day.month, day.day, 18) + timedelta(hours=3 * k) for k in range(4)]
            x.append(features(values[:, ok]))
            y.append(np.stack([happened(near, t - HALF_WINDOW, t + HALF_WINDOW)[ok] for t in times]))
            whole.append(np.stack([values[:, ok, NUMBERS.index("cape")].max(axis=0),
                                   ((values[:, ok, NUMBERS.index("surface cape")] >= 500) & (values[:, ok, NUMBERS.index("rain")] >= 1)).any(axis=0)], axis=1))
            day_of += [day] * int(ok.sum())
            place_of.append(np.flatnonzero(ok))
        x, y, whole, place_of = np.concatenate(x, axis=1), np.concatenate(y, axis=1), np.concatenate(whole), np.concatenate(place_of)
        early = np.array([d.year in FITTED for d in day_of])
        months, weeks = np.array([d.month for d in day_of]), np.array([d.toordinal() // 7 for d in day_of])
        seen = y.any(axis=0)
        b = fit(x[:, early].reshape(-1, x.shape[-1]), y[:, early].ravel().astype(float))
        each = chance(b, x)
        logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
        c = fit(logit(each.max(axis=0))[early, None], seen[early].astype(float))
        rate = usual(seen[early], months[early], place_of[early])
        box = [(int(lat // 5), int(lon // 5)) for lat, lon in PLACES]
        said = {"app": day_chance(c, each), "usual rate": np.array([rate.get((int(m), box[p]), seen[early].mean()) for m, p in zip(months, place_of)])}
        for name, v in (("instability alone", np.log1p(whole[:, 0] / 100)), ("present icon", whole[:, 1])):
            k = fit(v[early, None], seen[early].astype(float))
            said[name] = chance(k, v[:, None])
        late, rng = ~early, np.random.default_rng(1)
        print(f"\n{ahead} day(s) ahead: {len(set(np.array(day_of)[late]))} days, {late.sum()} places, {seen[late].mean():.2%} had severe weather")
        print("  coefficients, each time:", dict(zip(("start", *FEATURES), b.round(3).tolist())), " day:", c.round(3).tolist())
        error = {k: (p - seen) ** 2 for k, p in said.items()}
        kinds = np.unique(weeks[late])
        members = {w: np.flatnonzero(late & (weeks == w)) for w in kinds}
        for other in ("usual rate", "instability alone", "present icon"):
            skill = lambda at: 1 - error["app"][at].sum() / error[other][at].sum()  # noqa: E731
            again = [skill(np.concatenate([members[w] for w in rng.choice(kinds, kinds.size)])) for _ in range(500)]
            print(f"  Brier skill over {other}: {skill(np.flatnonzero(late)):+.3f} ({np.percentile(again, 5):+.3f} to {np.percentile(again, 95):+.3f})")
        for low, high in ((0, .02), (.02, .05), (.05, .1), (.1, .15), (.15, .3), (.3, .45), (.45, 1.01)):
            at = late & (said["app"] >= low) & (said["app"] < high)
            if at.sum():
                print(f"  said {said['app'][at].mean():5.1%}  happened {seen[at].mean():5.1%}  in {at.sum()} places on {len(set(np.array(day_of)[at]))} days")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    {"reports": reports, "score": score, "forecast": lambda a, b, folder: forecast(int(a), int(b), folder)}[what](*rest)
