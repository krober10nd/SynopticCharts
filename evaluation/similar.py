"""Do similar past forecasts say how often a new one will come true?

    python evaluation/similar.py choose    # on the years before 2025
    python evaluation/similar.py test      # on 2025 and 2026, matched only to the years before
    python evaluation/similar.py rates     # plain hit rates over every day
    python evaluation/similar.py swings    # how much rates stray from year to year

Add the name of a file of later days (``past.py update``) to take those in too. ``docs/make_charts.py``
draws ``rates`` and ``test`` for the README every week.

Settled before any result was seen:

* CHOICES in ``synoptic_charts/past.py`` come from ``choose``, by the Brier score, each
  forecast matched to the other years with 7 days left out on either side of it.
* ``test`` is run once the choices are fixed. If they change because of it, say so.
* Only forecasts where the hazard was IN PLAY count; calling a calm day calm is easy.
* Two rivals: how often the hazard happens at that time of year, and the plain hit
  rate ("when the GFS says 40 kt, it happens this often"), which ignores by how much.
* A hazard counts if it happened within 40 km and 6 hours (``past.WITHIN``). The first test, in December 2026,
  asked for an exact match; the matching was not chosen again when that changed.
* Ranges here come from resampling storms, since airports and days in one are not independent.
"""

import sys
from datetime import date
from itertools import product

import numpy as np

from synoptic_charts import past
from synoptic_charts.past import CHOICES, HAZARDS, Choice

SPLIT = date(2025, 1, 1)
IN_PLAY = {
    "ice": lambda s: s["ice"] > 0, "storm": lambda s: s["wet cape"] >= 50, "snow": lambda s: s["snow"] >= 0.5,
    "wind": lambda s: s["gust"] >= 28, "gale": lambda s: s["gust"] >= 38, "downpour": lambda s: s["rain"] >= 8,
    "cold": lambda s: s["felt low"] <= -18, "hot": lambda s: s["felt high"] >= 33,
}
TRIED = {
    "ice": [("ice",), ("ice", "low"), ("ice", "wet"), ("ice", "snow"), ("ice", "season")],
    "storm": [("wet cape",), ("wet cape", "rain"), ("cape", "rain"), ("wet cape", "season"), ("cape", "burst"), ("cape", "rain", "season")],
    "snow": [("snow",), ("snow", "wet"), ("snow", "high"), ("snow", "low"), ("snow", "ice")],
    "wind": [("gust",), ("gust", "jet"), ("gust", "season"), ("gust", "wet cape"), ("gust", "jet", "season")],
    "gale": [("gust",), ("gust", "jet"), ("gust", "season"), ("gust", "wet cape")],
    "downpour": [("rain",), ("rain", "burst"), ("rain", "cape"), ("rain", "season"), ("rain", "burst", "season")],
    "cold": [("felt low",), ("felt low", "season"), ("felt low", "low")],
    "hot": [("felt high",), ("felt high", "season"), ("felt high", "high")],
}
STORMS = [15, 30, 60, 120]
WIDER = [(0, 0), (40, 6), (80, 12)]  # km and hours


def cases(a, hazard: str, begin: int, end: int, most: int, seed=0) -> np.ndarray:
    """(days ahead, day, airport) of forecasts where the hazard was in play."""
    rows = np.argwhere(IN_PLAY[hazard](a.said) & np.isfinite(a.happened[hazard])[None])
    rows = rows[(rows[:, 1] >= begin) & (rows[:, 1] < end)]
    if len(rows) > most:
        rows = rows[np.sort(np.random.default_rng(seed).choice(len(rows), most, replace=False))]
    return rows


def predict(a, hazard, rows, choice, without) -> list:
    return [past.find(a, hazard, a.ahead[k], {n: float(v[k, d, s]) for n, v in a.said.items()}, float(a.season[d]), choice, without(d))
            for k, d, s in rows]


def interval(values: np.ndarray, days: np.ndarray, draws=2000):
    """90% range of a mean, resampling whole storms."""
    number = past.separate(days)
    total, count = np.bincount(number, values), np.bincount(number)
    pick = np.random.default_rng(0).integers(len(count), size=(draws, len(count)))
    return np.percentile(total[pick].sum(1) / count[pick].sum(1), [5, 95])


def choose(a, most=1500) -> None:
    split = (SPLIT - a.first).days
    later = np.arange(a.days) >= split

    def without(d):
        return later | (np.abs(np.arange(a.days) - d) <= 7)

    for hazard in HAZARDS:
        rows = cases(a, hazard, 0, split, most)
        truth = a.happened[hazard][rows[:, 1], rows[:, 2]]
        print(f"\n{hazard}: {len(rows)} forecasts on {len(set(rows[:, 1]))} days, {truth.mean():.0%} came true", flush=True)
        found = []
        for on, storms in product(TRIED[hazard], STORMS):
            m = predict(a, hazard, rows, Choice(on, storms), without)
            enough = np.array([x.enough for x in m])
            # Without enough storms no rate is given; score those by the hit rate of all, so that refusing earns nothing.
            p = np.where(enough, [x.rate if x.reports else 0 for x in m], truth.mean())
            found.append((float(((p - truth) ** 2).mean()), on, storms, enough.mean(), np.median([x.storms for x in m])))
        for brier, on, storms, enough, median in sorted(found)[:6]:
            print(f"  {brier:.4f}  {' + '.join(on):28s} up to {storms:3d} storms; enough for {enough:.0%}, usually {median:.0f}")
        for on in TRIED[hazard]:
            print("    ", " + ".join(on), *(f"{f[0]:.4f}" for f in found if f[1] == on), flush=True)


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def by_luck(happens: np.ndarray, a) -> np.ndarray:
    """(day, airport): how often something happens there within 30 days of that time of year."""
    apart = np.abs(np.arange(1, 367)[:, None] - a.season[None])
    near = np.minimum(apart, 365.25 - apart) <= 30
    known = np.isfinite(happens)
    often = (near @ np.nan_to_num(happens)) / np.maximum(near @ known.astype(float), 1)
    return often[a.season.astype(int) - 1]


def rates(a) -> dict:
    """How often it happened when said, and was said when it happened, over every day.

    A forecast at an airport is right if it happened within the distance and time. What happened at an
    airport is caught if it was said within them. The wider they are, the more is right by luck, so
    that is given too: what the same count gives for any day at that time of year.

    Returns {(km, hours): {hazard: {days ahead: {"right" or "caught": (share, low, high, storms, by luck)}}}}.
    """
    found = {}
    said, count = past.said_so(a.said), lambda x: int(past.separate(np.argwhere(x)[:, 0]).max()) + 1 if x.any() else 0
    print("right = happened when said; caught = said when it happened; then airport-days and storms behind each, and by luck")
    for km, hours in WIDER if a.near else WIDER[:1]:
        print(f"\nWithin {km} km and {hours} hours" if km else "\nExactly there and that day")
        here = found[km, hours] = {}
        for hazard, name in HAZARDS.items():
            out, here[hazard] = [], {}
            seen = a.nearby("seen", hazard, km, hours) if km else a.exactly[hazard]
            for k, ahead in enumerate(a.ahead):
                told = a.nearby("said", hazard, km, hours)[k] if km else said[hazard][k].astype(float)
                s = said[hazard][k] & np.isfinite(seen) & np.isfinite(a.said["gust"][k])
                h = (a.exactly[hazard] == 1) & np.isfinite(told)
                line = here[hazard][ahead] = {}
                for what, value, cases in (("right", seen, s), ("caught", told, h)):
                    low, high = interval(value[cases].astype(float), np.argwhere(cases)[:, 0])
                    line[what] = (float(value[cases].mean()), low, high, count(cases), float(by_luck(value, a)[cases].mean()))
                    out.append(f"{ahead if what == 'right' else ''}{': ' if what == 'right' else ''}{what} {line[what][0]:.0%} ({low:.0%}-{high:.0%}; {cases.sum()}/{count(cases)}; luck {line[what][4]:.0%})")
            print(f"{name:24s}", " | ".join(" ".join(out[n : n + 2]) for n in range(0, len(out), 2)))
    return found


def swings(a, years, show=True, most=900) -> dict:
    """Each year's rate against what the other years say, less what chance alone would give."""
    year, out = np.array([a.date(d).year for d in range(a.days)]), {}
    others = ~np.isin(year, years)
    for hazard in HAZARDS:
        apart, chance, said = [], [], []
        for y in years:
            at = np.flatnonzero(year == y)
            rows = cases(a, hazard, at[0], at[-1] + 1, most)
            m = predict(a, hazard, rows, CHOICES[hazard], lambda d: others | (year == y))  # noqa: B023
            use = np.array([x.enough and 0.1 <= x.rate <= 0.9 for x in m])
            if not use.any() or past.separate(rows[use, 1]).max() < 4:
                continue
            t, q = a.happened[hazard][rows[use, 1], rows[use, 2]], np.array([x.rate for x in m])[use].mean()
            number = past.separate(rows[use, 1])
            total, count = np.bincount(number, t), np.bincount(number)
            pick = np.random.default_rng(0).integers(len(count), size=(1000, len(count)))
            apart.append(logit(t.mean()) - logit(q))
            chance.append(logit(total[pick].sum(1) / count[pick].sum(1)).var())
            said.append(f"{y} {q:.0%} > {t.mean():.0%}")
        out[hazard] = float(np.sqrt(max(0.0, np.mean(np.square(apart)) - np.mean(chance)))) if apart else 0.0
        if show:
            print(f"{hazard:9s} {out[hazard]:.2f}   ", ", ".join(said), flush=True)
    return out


def test(a, most=4000) -> dict:
    """Returns for each hazard its storms and, for each band of rates, (said, happened, low, high, storms)."""
    found = {}
    split = (SPLIT - a.first).days
    past.SWINGS.update(swings(a, [2021, 2022, 2023, 2024], show=False))
    print("Swings before 2025:", {k: round(v, 2) for k, v in past.SWINGS.items()})
    later = np.arange(a.days) >= split
    said = past.said_so(a.said)
    for hazard, name in HAZARDS.items():
        rows = cases(a, hazard, split, a.days, most)
        truth = a.happened[hazard][rows[:, 1], rows[:, 2]]
        if not len(rows):
            print(f"\n{name}: never in play")
            continue
        m = predict(a, hazard, rows, CHOICES[hazard], lambda d: later)
        enough = np.array([x.enough for x in m])
        print(f"\n{name}: {len(rows)} forecasts on {len(set(rows[:, 1]))} days in {past.separate(rows[:, 1]).max() + 1} storms;"
              f" enough similar ones for {enough.mean():.0%}, usually {np.median([x.storms for x in m]):.0f} storms, {np.median([x.reports for x in m]):.0f} reports")
        early = cases(a, hazard, 0, split, 10**9)
        plain, usual = np.zeros(len(rows)), np.zeros(len(rows))
        for n, (k, d, s) in enumerate(rows):
            near = np.abs((a.season - a.season[d] + 182.6) % 365.25 - 182.6) <= 30
            usual[n] = np.nanmean(a.happened[hazard][near & ~later])
        for k in range(len(a.ahead)):
            for call in (False, True):
                same = [r for r in early if r[0] == k and said[hazard][k, r[1], r[2]] == call]
                rate = np.mean([a.happened[hazard][r[1], r[2]] for r in same]) if same else truth.mean()
                plain[(rows[:, 0] == k) & (said[hazard][k, rows[:, 1], rows[:, 2]] == call)] = rate
        p = np.array([x.rate if x.reports else np.nan for x in m])
        if not enough.any():
            continue
        t, q, days = truth[enough], p[enough], rows[enough, 1]
        miss = {"similar": (q - t) ** 2, "hit rate": (plain[enough] - t) ** 2, "season": (usual[enough] - t) ** 2}
        print("  Brier:", ", ".join(f"{k} {v.mean():.4f}" for k, v in miss.items()))
        for k in ("hit rate", "season"):
            low, high = interval(miss[k] - miss["similar"], days)
            print(f"    better than {k} by {(miss[k] - miss['similar']).mean():+.4f} ({low:+.4f} to {high:+.4f})")
        found[hazard] = {"storms": int(past.separate(rows[:, 1]).max()) + 1, "bands": []}
        print("  said > happened:")
        for low, high in ((0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
            i = (q >= low) & (q < high)
            if i.any():
                r = interval(t[i], days[i])
                band = np.mean([[x.low, x.high] for x, e in zip(m, enough) if e and low <= x.rate < high], axis=0)
                print(f"    {q[i].mean():4.0%} (range given {band[0]:.0%} to {band[1]:.0%}) > {t[i].mean():4.0%} ({r[0]:.0%} to {r[1]:.0%})"
                      f"  n={i.sum()}, {past.separate(days[i]).max() + 1} storms")
                found[hazard]["bands"].append((q[i].mean(), t[i].mean(), *r, int(past.separate(days[i]).max()) + 1))
        if hazard in ("wind", "snow", "downpour"):
            quantity = {"wind": "gust", "snow": "snowfall", "downpour": "rain"}[hazard]
            inside = [(lambda s: s[0] <= a.seen[quantity][d, n] <= s[1])(x.spread(a, quantity)) for x, e, (_, d, n) in zip(m, enough, rows)
                      if e and np.isfinite(a.seen[quantity][d, n])]
            print(f"  observed {quantity} inside the 8 in 10 range: {np.mean(inside):.0%} of {len(inside)}")
    return found


if __name__ == "__main__":
    acts = {"choose": choose, "rates": rates, "test": test, "swings": lambda a: swings(a, range(2021, a.last.year + 1))}
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in acts:
        sys.exit(__doc__)
    acts[sys.argv[1]](past.Archive(added=sys.argv[2] if len(sys.argv) == 3 else None))
