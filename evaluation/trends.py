"""Does a trend from run to run say anything about what happens, or about the error?

    python evaluation/trends.py run ECMWF 0 8 results/     # part 0 of 8
    python evaluation/trends.py score results/

The American (GFS) and European (ECMWF) global models are scored on the same
dates, fixed in advance: every 7.5 days from February 2024, when the European
archive took its present grid, so valid times alternate between 00 and 12 UTC.
Each forecast is checked against its own model's analysis at the valid time, over
North America. Resampling is by date, since points and lead times on one date are
not independent.

The European runs at 06 and 18 UTC reach only 90 hours. So changes between runs 6
hours apart are scored to 72 hours for that model, and changes between runs 12
hours apart to 120 hours for both.

Results, 136 dates that both models have:

- Extending the last change raised the error for both models, every field and every
  lead. Between runs 6 hours apart, by 10 to 29% for the American model and 19 to
  34% for the European; between runs 12 hours apart, by 22 to 41% and 24 to 43%.
- At 24 h, the American model's last 6-hour change in height and pressure partly
  carried on (+0.18, +0.19). The European model's was partly undone (-0.09, -0.12).
- From 72 h, both models' changes were partly undone, by 0.06 to 0.30 of their size,
  and at least as much where the runs had moved steadily. With runs 12 hours apart
  the two models could not be told apart from 48 h on.
- Jumpier forecasts had larger errors with the season removed: correlation 0.30 to
  0.48 (American) and 0.16 to 0.48 (European), runs 6 hours apart.

Two earlier samples scored the American model alone: 142 dates at 12 UTC and 141
moving through all four valid hours, from January 2023. They agree, except that the
changes at 96 h were undone more (0.24 to 0.37, against 0.11 to 0.23 here).
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

DATES = [datetime(2024, 2, 10) + timedelta(hours=180 * k) for k in range(139)]  # to 11 Dec 2026
LEADS = [24, 48, 72, 96, 120]  # of the newest run
# Hours between runs, and the lead times that the model's runs allow.
SCHEMES = {"GFS": {6: LEADS, 12: LEADS}, "ECMWF": {6: [24, 48, 72], 12: LEADS}}
BACK = 5  # runs used: the newest and the four before it
FIELDS = {"z500": 1.0, "mslp": 1.0, "t850": 0.7}  # smallest change worth calling one
SEARCH = {
    "GFS": r":(?:HGT:500 mb|PRMSL:mean sea level|TMP:850 mb):(?:anl|\d+ (?:hour|day) fcst)",
    "ECMWF": r":(?:gh:500|t:850):pl:|:msl:sfc:",
}


def statistics(runs: np.ndarray, truth: np.ndarray, weight: np.ndarray, small: float) -> dict:
    """Sums for one date, lead and field, from which every score follows.

    Args:
        runs: (run, lat, lon), oldest first.
        truth: Verifying analysis.
    """
    steps = np.diff(runs, axis=0)
    last, error = steps[-1], truth - runs[-1]
    path = np.abs(steps).sum(axis=0)
    steady = np.divide(runs[-1] - runs[0], path, out=np.zeros_like(path), where=path > 0)

    def sums(mask, change):
        w = weight * mask
        return [float((w * a).sum()) for a in (mask, change * error, change**2, error**2)]

    every = np.ones(last.shape)
    trend = (np.abs(steady) >= 0.7) & (np.abs(runs[-1] - runs[0]) >= small)
    swing = (np.abs(steady) <= 0.35) & (path >= 2 * small)
    return {
        "last": sums(every, last), "steady": sums(trend, last), "swinging": sums(swing, last),
        # The mean of the last two, three and five runs as rival forecasts.
        **{f"mean{n}": float((weight * (truth - runs[-n:].mean(axis=0)) ** 2).sum()) for n in (2, 3, 5)},
        "extrapolated": float((weight * (error - last) ** 2).sum()),
        # Area averages, to ask whether jumpy forecasts are worse ones.
        "jump": float(np.sqrt((weight * steps**2).sum() / weight.sum() / len(steps))),
        "rmse": float(np.sqrt((weight * error**2).sum() / weight.sum())),
    }


def lows(grid, runs: dict, truth: dict) -> list:
    """For each low followed through the runs and found in the analysis: last shift, and the shift still to come."""
    from synoptic_charts.trend import displacement_km, find_systems, follow, _pair

    found = [[f for f in find_systems(grid, z, p) if f.kind == "low"] for z, p in zip(runs["z500"], runs["mslp"])]
    actual = [f for f in find_systems(grid, truth["z500"], truth["mslp"]) if f.kind == "low"]
    chains = [c for c in follow(found) if c.places[-2] is not None]
    out = []
    for k, i in _pair(actual, [c.places[-1] for c in chains], 600).items():
        old, new, real = *chains[k].places[-2:], actual[i]
        out.append([*displacement_km(old, new), *displacement_km(new, real),
                    new.strength - old.strength, real.strength - new.strength])
    return out


def run(system: str, part: int, parts: int, folder: str) -> None:
    from synoptic_charts.dynamics import SphereGrid
    from synoptic_charts.trend import Files, common_grid

    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    grid = SphereGrid(*common_grid())
    weight = np.broadcast_to(grid.cos, (grid.lat.size, grid.lon.size))
    search, schemes = SEARCH[system], SCHEMES[system]
    ages = sorted({lead + step * k for step, leads in schemes.items() for lead in leads for k in range(BACK)} | {0})
    for date in DATES[part::parts]:
        files = Files(out / "cache")
        for age in ages:
            files.ask(system, date - timedelta(hours=age), age, search)
        try:
            maps = {}
            for age in ages:
                raw = files.read(system, date - timedelta(hours=age), age, search)
                maps[age] = {"z500": raw["z"] / 10, "mslp": raw["mslp"] / 100, "t850": raw["t"] - 273.15}
        except Exception as error:
            print(f"{system} {date:%Y-%m-%d-%H} left out at {age} h: {type(error).__name__} {error}", flush=True)
            continue
        finally:
            files.close()
        result = {"system": system, "date": f"{date:%Y-%m-%d-%H}", "day": date.timetuple().tm_yday}
        for step, leads in schemes.items():
            for lead in leads:
                order = [lead + step * k for k in range(BACK)][::-1]
                stack = {f: np.stack([maps[a][f] for a in order]) for f in FIELDS}
                case = {f: statistics(stack[f], maps[0][f], weight, small) for f, small in FIELDS.items()}
                if step == 6:  # lows are followed between runs 6 hours apart
                    case["lows"] = lows(grid, stack, maps[0])
                result[f"{step}/{lead}"] = case
        (out / f"{system}-{date:%Y-%m-%d-%H}.json").write_text(json.dumps(result))
        print(system, result["date"], "z500 error", {h: round(result[f"12/{h}"]["z500"]["rmse"], 2) for h in LEADS}, flush=True)
        for old in (out / "cache").rglob("*.*"):  # runners have little disk
            if old.is_file():
                old.unlink()


def interval(cases: list, value, draws: int = 2000) -> str:
    """Estimate with a 90% interval from resampling dates."""
    rng, n = np.random.default_rng(0), len(cases)
    spread = [value([cases[i] for i in rng.integers(n, size=n)]) for _ in range(draws)]
    return f"{value(cases):+.2f} ({np.nanpercentile(spread, 5):+.2f} to {np.nanpercentile(spread, 95):+.2f})"


def slope(name):
    """Share of the last change that carries on into the verifying analysis. Negative: it is partly undone."""
    def value(cases):
        total = np.sum([c[name] for c in cases], axis=0)
        return total[1] / total[2] if total[2] else np.nan
    return value


def gain(name):
    """Percent by which a rival's error is smaller than the newest run's."""
    def value(cases):
        return 100 * (1 - np.sqrt(sum(c[name] for c in cases) / sum(c["last"][3] for c in cases)))
    return value


def link(cases: list) -> float:
    """Correlation of jumpiness with error once the season is taken out of both.

    Winter forecasts are both jumpier and less accurate, which alone would
    make the two look related.
    """
    angle = 2 * np.pi * np.array([c["day"] for c in cases]) / 365.25
    season = np.stack([np.ones(len(cases)), *(f(k * angle) for k in (1, 2) for f in (np.cos, np.sin))], axis=1)
    left = []
    for name in ("jump", "rmse"):
        y = np.log([c[name] for c in cases])
        left.append(y - season @ np.linalg.lstsq(season, y, rcond=None)[0])
    return float(np.corrcoef(left)[0, 1])


def relative(name):
    """Typical error inside an area type, over the typical error everywhere."""
    def value(cases):
        a, b = (np.sum([c[k] for c in cases], axis=0) for k in (name, "last"))
        return np.sqrt(a[3] / a[0]) / np.sqrt(b[3] / b[0])
    return value


def score(folder: str) -> None:
    found = {system: {} for system in SCHEMES}
    for path in Path(folder).rglob("*-20*.json"):
        case = json.loads(path.read_text())
        found[case["system"]][case["date"]] = case
    dates = sorted(set.intersection(*(set(d) for d in found.values())))
    print("dates of", len(DATES), {k: len(v) for k, v in found.items()}, "and in both", len(dates))
    data = {system: [found[system][d] for d in dates] for system in SCHEMES}
    for step in (6, 12):
        for field in FIELDS:
            def cases(system, lead):
                return [{**d[f"{step}/{lead}"][field], "day": d["day"]} for d in data[system]]

            rows = [(system, lead) for system in SCHEMES for lead in SCHEMES[system][step]]
            print(f"\n#### {field}, runs {step} hours apart (90% intervals)")
            print("share of the last change that carries on")
            for system, lead in rows:
                c = cases(system, lead)
                area = {k: sum(x[k][0] for x in c) / sum(x["last"][0] for x in c) for k in ("steady", "swinging")}
                print(f"  {system:5s} {lead:3d} h  all {interval(c, slope('last'))}  steady {interval(c, slope('steady'))} "
                      f"[{area['steady']:.0%} of the area]  swinging {interval(c, slope('swinging'))} [{area['swinging']:.0%}]")
            print("  European minus American, same dates")
            for lead in SCHEMES["ECMWF"][step]:
                pairs = list(zip(cases("ECMWF", lead), cases("GFS", lead)))
                print(f"        {lead:3d} h  all {interval(pairs, lambda p: slope('last')([a for a, _ in p]) - slope('last')([b for _, b in p]))}")
            print("percent smaller error than the newest run")
            for system, lead in rows:
                c = cases(system, lead)
                print(f"  {system:5s} {lead:3d} h  extrapolated {interval(c, gain('extrapolated'))}  " + "  ".join(
                    f"mean of {n} {interval(c, gain(f'mean{n}'))}" for n in (2, 3, 5)))
            print("jumpiness against error with the season removed, and error in steady and swinging areas over error everywhere")
            for system, lead in rows:
                c = cases(system, lead)
                size = np.sqrt(sum(x["last"][3] for x in c) / sum(x["last"][0] for x in c))
                print(f"  {system:5s} {lead:3d} h  link {interval(c, link)}  steady {interval(c, relative('steady'))}"
                      f"  swinging {interval(c, relative('swinging'))}  typical error {size:.2f}")
    print("\n#### surface lows, runs 6 hours apart: share of the last shift and of the last deepening that carries on")

    def carried(*columns):
        def value(c):
            a = np.concatenate(c)
            return sum((a[:, i] * a[:, j]).sum() for i, j in columns) / sum((a[:, i] ** 2).sum() for i, _ in columns)
        return value

    for system in SCHEMES:
        for lead in SCHEMES[system][6]:
            c = [np.array(d[f"6/{lead}"]["lows"]).reshape(-1, 6) for d in data[system]]
            print(f"  {system:5s} {lead:3d} h  n={sum(len(x) for x in c)}  position {interval(c, carried((0, 2), (1, 3)))}"
                  f"  depth {interval(c, carried((4, 5)))}")


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "run" and sys.argv[2] in SCHEMES:
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        sys.exit(__doc__)
