"""Choose the intensity model's settings on some storms, and score it on others.

    python evaluation/intensity.py choose        # looks at storms of 2021 to 2023 only
    python evaluation/intensity.py score         # storms of 2024 to 2026, with the settings in the package

The table comes from ``cyclones.py``. These rules were written down before the table existed:

- A storm belongs to the year of its first forecast, and all of its forecasts go with it.
- Error is of the strongest wind, against the wind analyzed at the time, at 12 to 120 hours. Hours when the storm
  had become extratropical, or was over, do not count. Every lead time weighs the same.
- Settings are fitted to the mean absolute error, for growing sets of settings. Each set is judged on years that it
  was not fitted to, one of the three left out in turn. The smallest set within 1% of the best one is taken, fitted to all three.
- The later storms are scored once, with that choice.
- Models are compared on the same forecasts. Ranges come from drawing whole storms again (2000 times), since the
  forecasts for one storm are not separate cases.
- As a lenient measure, a forecast is also right if within 15 kt of the wind at some time within 12 hours.

Milton and Krathon had been looked at before these rules, and are among the later storms.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from synoptic_charts.mixing import KNOTS  # noqa: E402
from synoptic_charts.tropics import intensity as fast  # noqa: E402
from synoptic_charts.tropics import vortex  # noqa: E402

TABLE = Path(__file__).parent / "cyclones.json.gz"
LEADS = np.arange(12, 121, 12)
STEP_H = 0.5
GONE = ("EX",)  # no longer a tropical cyclone
SETS = [(), ("potential",), ("ventilation",), ("potential", "ventilation"), ("potential", "ventilation", "pace"),
        ("potential", "ventilation", "pace", "stirring"), ("potential", "ventilation", "pace", "stirring", "dryness")]
RANGE = {"potential": (0.8, 1.5), "ventilation": (0.1, 5.0), "pace": (0.3, 3.0), "stirring": (0.3, 5.0), "dryness": (0.0, 2.0)}


def load(path=TABLE):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def year_of(cases) -> np.ndarray:
    first = {}
    for c in cases:
        first[c["code"]] = min(first.get(c["code"], "9"), c["time"])
    return np.array([int(first[c["code"]][:4]) for c in cases])


class Batch:
    """All forecasts at once: what each meets at every half step, how it begins, and what then happened."""

    def __init__(self, cases):
        from synoptic_charts.tropics.environment import ocean_along
        from synoptic_charts.tropics.scene import FORGET_H

        self.cases, n = cases, len(cases)
        steps = int(120 / STEP_H)
        clock = np.arange(2 * steps + 1) * STEP_H / 2
        self.met = {k: np.empty((n, clock.size)) for k in fast.MET}
        self.wind, self.change, self.added = np.empty(n), np.full(n, np.nan), np.empty((n, LEADS.size))
        self.humidity, self.end = np.empty(n), np.empty(n)
        self.seen, self.span = np.full((n, LEADS.size), np.nan), np.full((n, LEADS.size, 2), np.nan)
        for i, c in enumerate(cases):
            six = 6.0 * np.arange(len(c["lat"]))
            at = np.array(c["at"], dtype=float)
            for name in ("potential", "shear", "deficit"):
                v = np.array(c[name], dtype=float)
                good = np.isfinite(v)
                self.met[name][i] = np.interp(clock, at[good], v[good]) if good.any() else 0.0
            self.met["land"][i] = np.interp(clock, 2.0 * np.arange(len(c["land"])), c["land"])
            self.met["motion"][i] = np.interp(clock, six, c["motion"])
            layer, cooling = ocean_along(np.array(c["lat"]), np.array(c["lon"]), int(c["time"][4:6]))
            self.met["layer"][i], self.met["cooling"][i] = np.interp(clock, six, layer), np.interp(clock, six, cooling)
            drift = vortex.MOTION_SHARE * np.array(c["motion"])
            strongest = c["wind"] / KNOTS
            self.wind[i] = max(strongest - drift[0], 0.5 * strongest)
            self.added[i] = np.interp(LEADS, six, drift) + (strongest - self.wind[i] - drift[0]) * np.exp(-LEADS / FORGET_H)
            before = [(abs(h - 12), h, w) for h, w in c["past"] if 9 <= h <= 15 and w]
            if before:
                _, h, w = min(before)
                self.change[i] = (c["wind"] - w) / KNOTS / h
            self.humidity[i] = c["humidity"][0] if c["humidity"][0] is not None else 0.6
            self.end[i] = six[-1]
            seen = {h: w for h, w, kind in c["seen"] if kind not in GONE}
            for k, h in enumerate(LEADS):
                if h in seen and h <= self.end[i]:
                    self.seen[i, k] = seen[h]
                    close = [w for t, w in seen.items() if abs(t - h) <= 12]
                    self.span[i, k] = min(close), max(close)
        self.storm = np.array([c["code"] for c in cases])
        self.year = year_of(cases)
        self.basin = np.array([c["code"][:2] for c in cases])

    def run(self, settings: fast.Settings) -> np.ndarray:
        """Strongest wind in kt at every lead time."""
        here = lambda k: {name: v[:, k] for name, v in self.met.items()}  # noqa: E731
        start = here(0)
        wet = np.where(np.isfinite(self.change), fast.moisture_from_change(self.wind, np.nan_to_num(self.change), start, settings), np.clip(1.2 * self.humidity, 0, 1))
        v, m, out, h = np.maximum(self.wind, fast.WEAKEST), wet, [], STEP_H * 3600
        slope = lambda v, m, k: fast.slopes(np.maximum(v, fast.WEAKEST), np.clip(m, 0, 1), here(k), settings)  # noqa: E731
        for k in range(int(120 / STEP_H)):
            k1 = slope(v, m, 2 * k)
            k2 = slope(v + h / 2 * k1[0], m + h / 2 * k1[1], 2 * k + 1)
            k3 = slope(v + h / 2 * k2[0], m + h / 2 * k2[1], 2 * k + 1)
            k4 = slope(v + h * k3[0], m + h * k3[1], 2 * k + 2)
            v = np.maximum(v + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), fast.WEAKEST)
            m = np.clip(m + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]), 0, 1)
            if (k + 1) * STEP_H % 12 == 0:
                out.append(v)
        return (np.stack(out, 1) + self.added) * KNOTS

    def of(self, source: str) -> np.ndarray:
        """Another model's forecasts; NaN where it has none."""
        if source == "persistence":
            return np.repeat(np.array([[c["wind"]] for c in self.cases], dtype=float), LEADS.size, 1)
        return np.array([c["forecasts"].get(source) or [None] * LEADS.size for c in self.cases], dtype=float)


def loss(forecast: np.ndarray, seen: np.ndarray, which: np.ndarray) -> float:
    """Mean absolute error, averaged within each lead time first."""
    return float(np.nanmean(np.nanmean(np.abs(forecast - seen)[which], axis=0)))


def fit(batch: Batch, names, which: np.ndarray) -> fast.Settings:
    from scipy.optimize import minimize

    if not names:
        return fast.PUBLISHED

    def settings(x):
        return fast.Settings(**{n: float(np.clip(v, *RANGE[n])) for n, v in zip(names, x)})

    begin = np.array([getattr(fast.PUBLISHED, n) for n in names])
    best = None
    for shift in (1.0, 0.6):  # two starts, since the error need not have a single low
        x0 = np.clip(begin * np.where(np.array(names) == "ventilation", shift, 1) + (np.array(names) == "dryness") * 0.5, [RANGE[n][0] for n in names], [RANGE[n][1] for n in names])
        simplex = np.vstack([x0, *(x0 + np.eye(len(names))[k] * max(0.25 * x0[k], 0.2) for k in range(len(names)))])
        found = minimize(lambda x: loss(batch.run(settings(x)), batch.seen, which), x0, method="Nelder-Mead",
                         options={"initial_simplex": simplex, "xatol": 0.01, "fatol": 0.01, "maxfev": 250})
        if best is None or found.fun < best.fun:
            best = found
    return settings(best.x)


def show(settings: fast.Settings) -> str:
    return " ".join(f"{n} {getattr(settings, n):.2f}" for n in RANGE)


def choose(cases):
    batch = Batch([c for c, y in zip(cases, year_of(cases)) if y <= 2023])
    print(f"{len(batch.cases)} forecasts of {len(set(batch.storm))} storms, 2021 to 2023")
    persistence = loss(batch.of("persistence"), batch.seen, batch.year > 0)
    print(f"persistence {persistence:.2f} kt")
    results = []
    for names in SETS:
        left_out = []
        total = np.full(batch.seen.shape, np.nan)
        for year in (2021, 2022, 2023):
            s = fit(batch, names, batch.year != year)
            total[batch.year == year] = batch.run(s)[batch.year == year]
            left_out.append(show(s) if names else "")
        error = loss(total, batch.seen, batch.year > 0)
        results.append((names, error))
        print(f"{', '.join(names) or 'as published':60} {error:.2f} kt on years left out", *(f"\n      {t}" for t in left_out if t), flush=True)
    least = min(e for _, e in results)
    names, _ = next(r for r in results if r[1] <= 1.01 * least)
    final = fit(batch, names, batch.year > 0)
    print("CHOSEN", names, show(final), f"{loss(batch.run(final), batch.seen, batch.year > 0):.2f} kt on the storms it was fitted to")
    return final


def table(batch: Batch, forecasts: dict, which: np.ndarray, rng, draws=2000) -> dict:
    """Scores on forecasts and times that all the given models have."""
    good = np.isfinite(batch.seen) & which[:, None]
    for f in forecasts.values():
        good = good & np.isfinite(f)
    names, index = np.unique(batch.storm, return_inverse=True)
    out = {"count": good.sum(0), "storms": np.array([len(set(batch.storm[g])) for g in good.T])}
    weight = np.stack([np.bincount(index[g], minlength=names.size) for g in good.T], 1).astype(float)
    picks = [np.bincount(rng.integers(0, names.size, names.size), minlength=names.size) for _ in range(draws)]
    drawn = {}
    for name, f in forecasts.items():
        error = np.where(good, f - batch.seen, 0)
        sums = np.stack([np.bincount(index, np.abs(error[:, k]), names.size) for k in range(LEADS.size)], 1)
        near = good & (f >= batch.span[..., 0] - 15) & (f <= batch.span[..., 1] + 15)
        with np.errstate(invalid="ignore", divide="ignore"):
            drawn[name] = np.array([(p @ sums) / (p @ weight) for p in picks])
            out[name] = {"error": sums.sum(0) / good.sum(0), "bias": error.sum(0) / good.sum(0), "near": near.sum(0) / good.sum(0),
                         "range": np.nanpercentile(drawn[name], [5, 95], axis=0)}
    out["drawn"] = drawn
    return out



NEAR = LEADS <= 72  # where most storms are still alive
OCEANS = {"Atlantic": ("AL",), "Eastern and central Pacific": ("EP", "CP"), "Western Pacific": ("WP",), "North Indian": ("IO",), "Southern Hemisphere": ("SH",)}


def lines(title, scores, names):
    print(f"\n{title}")
    print(f"{'hours':26}" + "".join(f"{h:7d}" for h in LEADS))
    print(f"{'forecasts':26}" + "".join(f"{n:7d}" for n in scores["count"]))
    print(f"{'storms':26}" + "".join(f"{n:7d}" for n in scores["storms"]))
    for what, digits in (("error", 1), ("bias", 1), ("near", 2)):
        print({"error": "mean error, kt", "bias": "mean of forecast less seen, kt", "near": "share within 15 kt, give or take 12 h"}[what])
        for name in names:
            print(f"  {name:24}" + "".join(f"{v:7.{digits}f}" for v in scores[name][what]))
    print("error, 5 to 95% range")
    for name in names:
        low, high = scores[name]["range"]
        print(f"  {name:24}" + "".join(f"{a:4.0f}-{b:<2.0f}" for a, b in zip(low, high)))


def compare(scores, one, other):
    """Difference in error over 12 to 72 hours, with its range."""
    gap = lambda a, b: np.nanmean((a - b)[..., NEAR], axis=-1)  # noqa: E731
    low, high = np.nanpercentile(gap(scores["drawn"][one], scores["drawn"][other]), [5, 95])
    print(f"  {one} less {other}, mean error at 12 to 72 h: {gap(scores[one]['error'], scores[other]['error']):+.1f} kt ({low:+.1f} to {high:+.1f})")


def score(cases, first=2024, last=2026):
    batch = Batch([c for c, y in zip(cases, year_of(cases)) if first <= y <= last])
    rng = np.random.default_rng(0)
    print(f"{len(batch.cases)} forecasts of {len(set(batch.storm))} storms, {first} to {last}. Settings: {show(fast.SETTINGS)}")
    every = {"this model": batch.run(fast.SETTINGS), "as published": batch.run(fast.PUBLISHED), "persistence": batch.of("persistence"), "CHIPS": batch.of("CHIPS")}
    all_ = np.ones(len(batch.cases), bool)
    world = table(batch, every, all_, rng)
    lines("ALL OCEANS", world, every)
    for other in ("as published", "persistence", "CHIPS"):
        compare(world, "this model", other)
    more = {**every, **{n: batch.of(n) for n in ("GFS", "climate and persistence", "SHIPS with land", "LGEM", "HAFS-A", "official")}}
    american = table(batch, more, np.isin(batch.basin, ("AL", "EP", "CP")), rng)
    lines("AMERICAN WATERS, where all of these exist", american, more)
    for other in ("CHIPS", "GFS", "SHIPS with land", "official"):
        compare(american, "this model", other)
    kept = {"all oceans": world, "American waters": american}
    print("\nBY OCEAN, mean error at 12 to 72 h, kt: this model, CHIPS, persistence; forecasts at 24 h, storms at 24 h")
    ocean = {}
    for name, codes in OCEANS.items():
        t = table(batch, every, np.isin(batch.basin, codes), rng, 500)
        ocean[name] = {k: float(np.nanmean(t[k]["error"][NEAR])) for k in every} | {"forecasts": int(t["count"][1]), "storms": int(t["storms"][1])}
        print(f"  {name:28}" + "".join(f"{ocean[name][k]:7.1f}" for k in ("this model", "CHIPS", "persistence")) + f"{ocean[name]['forecasts']:7d}{ocean[name]['storms']:5d}")
    print("\nBY STRENGTH AT THE START, at 24, 48 and 72 h: forecasts, storms; mean error, then mean of forecast less seen, of this model | as published | CHIPS")
    begin = np.array([c["wind"] for c in batch.cases])
    strength = {}
    for name, low, high in (("34 to 63 kt", 34, 64), ("64 to 95 kt", 64, 96), ("96 kt or more", 96, 999)):
        t = table(batch, every, (begin >= low) & (begin < high), rng, 100)
        strength[name] = {k: {w: t[k][w].tolist() for w in ("error", "bias")} for k in every} | {"storms": t["storms"].tolist(), "count": t["count"].tolist()}
        for k in (1, 3, 5):
            print(f"  {name:14}{LEADS[k]:4d}{t['count'][k]:5d}{t['storms'][k]:5d}  " + " | ".join(f"{t[n]['error'][k]:5.1f} {t[n]['bias'][k]:+6.1f}" for n in ("this model", "as published", "CHIPS")))
    out = {name: {"count": t["count"].tolist(), "storms": t["storms"].tolist(), **{k: {w: np.asarray(t[k][w]).round(3).tolist() for w in ("error", "bias", "near", "range")} for k in t if k not in ("count", "storms", "drawn")}}
           for name, t in kept.items()}
    return {**out, "oceans": ocean, "strength": strength, "forecasts": len(batch.cases), "total storms": len(set(batch.storm))}


if __name__ == "__main__":
    if sys.argv[1:] == ["choose"]:
        choose(load())
    elif sys.argv[1:] == ["score"]:
        result = score(load())
        (Path(__file__).parent / "scores" / "cyclones.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    else:
        sys.exit("choose or score")
