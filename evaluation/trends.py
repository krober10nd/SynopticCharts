"""Does a trend from run to run say anything about what happens, or about the error?

    python evaluation/trends.py run 0 6 results/     # part 0 of 6
    python evaluation/trends.py score results/

Dates are fixed in advance, about every 10 days over nearly four years, so no
case was picked for its behavior. The first sample, every 10 days at 12 UTC only,
gave the same picture; this one moves through all four valid hours. Each forecast is checked against the GFS analysis at
the valid time, over North America. Resampling is by date, since points and lead
times on one date are not independent.

Result, 141 dates. Extending the last change raised the error by 10 to 28% at
every lead and for every field. The share of the last change that carried on in
500 mb height was +0.14 at 24 h, +0.02 at 48 h, -0.16 at 72 h and -0.31 at 120 h,
and from 48 h on no better where the runs
had moved steadily (+0.23 at 24 h). Jumpier forecasts were less
accurate even with the season removed (correlation 0.3 to 0.5). GFS only.
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

DATES = [datetime(2023, 1, 8) + timedelta(days=10 * k, hours=6 * k) for k in range(141)]  # to 13 Dec 2026
LEADS = [24, 48, 72, 96, 120]  # of the newest run
BACK = 5  # runs used: the newest and the four before it
FIELDS = {"z500": 1.0, "mslp": 1.0, "t850": 0.7}  # smallest change worth calling one
SEARCH = r":(?:HGT:500 mb|PRMSL:mean sea level|TMP:850 mb):(?:anl|\d+ (?:hour|day) fcst)"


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


def run(part: int, parts: int, folder: str) -> None:
    from synoptic_charts.dynamics import SphereGrid
    from synoptic_charts.trend import Files, common_grid

    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    grid = SphereGrid(*common_grid())
    weight = np.broadcast_to(grid.cos, (grid.lat.size, grid.lon.size))
    for date in DATES[part::parts]:
        files = Files(out / "cache")
        ages = sorted({lead + 6 * k for lead in LEADS for k in range(BACK)} | {0})
        for age in ages:
            files.ask("GFS", date - timedelta(hours=age), age, SEARCH)
        try:
            maps = {}
            for age in ages:
                raw = files.read("GFS", date - timedelta(hours=age), age, SEARCH)
                maps[age] = {"z500": raw["z"] / 10, "mslp": raw["mslp"] / 100, "t850": raw["t"] - 273.15}
        except Exception as error:
            print(f"{date:%Y-%m-%d-%H} left out: {error}")
            continue
        finally:
            files.close()
        result = {"day": date.timetuple().tm_yday, "hour": date.hour}
        for lead in LEADS:
            order = [lead + 6 * k for k in range(BACK)][::-1]
            stack = {f: np.stack([maps[a][f] for a in order]) for f in FIELDS}
            result[lead] = {f: statistics(stack[f], maps[0][f], weight, small) for f, small in FIELDS.items()}
            result[lead]["lows"] = lows(grid, stack, maps[0])
        (out / f"{date:%Y-%m-%d-%H}.json").write_text(json.dumps(result))
        print(f"{date:%Y-%m-%d-%H}", "z500 error", {k: round(v["z500"]["rmse"], 2) for k, v in result.items() if k in LEADS}, flush=True)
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
    data = [json.loads(p.read_text()) for p in sorted(Path(folder).rglob("20*.json"))]
    print(len(data), "dates of", len(DATES))
    for field in FIELDS:
        print(f"\n{field}: share of the last change that continues (90% interval)")
        for lead in LEADS:
            cases = [d[str(lead)][field] for d in data]
            area = {k: sum(c[k][0] for c in cases) / sum(c["last"][0] for c in cases) for k in ("steady", "swinging")}
            print(f"  {lead:3d} h  all {interval(cases, slope('last'))}  steady {interval(cases, slope('steady'))} "
                  f"[{area['steady']:.0%} of the area]  swinging {interval(cases, slope('swinging'))} [{area['swinging']:.0%}]")
        print(f"{field}: percent smaller error than the newest run")
        for lead in LEADS:
            cases = [d[str(lead)][field] for d in data]
            print(f"  {lead:3d} h  extrapolated {interval(cases, gain('extrapolated'))}  mean of 2 {interval(cases, gain('mean2'))}"
                  f"  of 3 {interval(cases, gain('mean3'))}  of 5 {interval(cases, gain('mean5'))}")
        print(f"{field}: correlation of run-to-run change with error, date by date")
        for lead in LEADS:
            cases = [{**d[str(lead)][field], "day": d["day"]} for d in data]
            raw = interval(cases, lambda c: np.corrcoef([x["jump"] for x in c], [x["rmse"] for x in c])[0, 1])
            print(f"  {lead:3d} h  {raw}  with the season removed {interval(cases, link)}")
        print(f"{field}: error where the runs were steady, or swinging, over the error everywhere")
        for lead in LEADS:
            cases = [d[str(lead)][field] for d in data]
            print(f"  {lead:3d} h  steady {interval(cases, relative('steady'))}  swinging {interval(cases, relative('swinging'))}")
        print(f"{field}: share that continues, by valid hour")
        for lead in LEADS:
            print(f"  {lead:3d} h ", "  ".join(f"{h:02d} UTC {slope('last')([d[str(lead)][field] for d in data if d['hour'] == h]):+.2f}" for h in (0, 6, 12, 18)))
    print("\nsurface lows: share of the last shift and of the last deepening that continues")
    for lead in LEADS:
        cases = [np.array(d[str(lead)]["lows"]).reshape(-1, 6) for d in data]

        def shift(c):
            a = np.concatenate(c)
            return (a[:, 0] * a[:, 2] + a[:, 1] * a[:, 3]).sum() / (a[:, 0] ** 2 + a[:, 1] ** 2).sum()

        def deepening(c):
            a = np.concatenate(c)
            return (a[:, 4] * a[:, 5]).sum() / (a[:, 4] ** 2).sum()

        print(f"  {lead:3d} h  n={sum(len(c) for c in cases)}  position {interval(cases, shift)}  depth {interval(cases, deepening)}")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        sys.exit(__doc__)
