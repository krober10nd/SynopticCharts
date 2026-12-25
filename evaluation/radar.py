"""How far ahead can radar echoes be carried, and does letting the flow change help?

    python evaluation/radar.py run 0 16 results/     # part 0 of 16
    python evaluation/radar.py score results/

Two sets of 96 dates, April 2021 to December 2026, each about every 21 days and moving
through the hours of the day, over the whole lower 48. They were fixed in advance, so no
case was picked for its behavior. What the app uses was chosen on the first set; the
scores come from the second. Every method sees only what was out at the time.
Resampling is by date, since echoes on one date are not independent.

Result on the second set, as overlap (hits over hits, misses and false alarms) of 20 dBZ cell by cell:

    hours ahead                      1     2     3     4     6
    echoes left in place           0.34  0.23  0.18  0.14  0.10
    carried by the wind alone      0.38  0.26  0.20  0.16  0.11
    carried, motion fixed          0.45  0.32  0.25  0.20  0.14
    carried, flow changing (used)  0.45  0.33  0.25  0.21  0.15
    HRRR                           0.24  0.23  0.22  0.22  0.21

Letting the flow change is a small gain, but sure from the first hour on (90% range at 3 hours
+0.006 to +0.011). Chances of 20 dBZ came true as often as said, within 4 points; those of 35 dBZ
above one half were too high at 2 and 3 hours (59% said, 50% happened). Expected growth explained a quarter
of the variation in echo size 2 hours later, most of it from the last half hour's trend; the
correlation was 0.25 for the model's ascent, 0.13 for Q-vector forcing and 0.06 for frontogenesis.
Trusting the wind more, or a wider window for the motion, made the first set worse.
"""

import json
import sys
import tempfile
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

FIT = [datetime(2021, 4, 2) + timedelta(days=21 * k + k // 8, hours=(3 * k) % 24) for k in range(96)]
TEST = [t + timedelta(days=10, hours=1) for t in FIT]
AHEAD = [1, 2, 3, 4, 6]  # hours
LEVELS = [20, 35]  # dBZ
BOX_KM = 40  # neighborhood of the fractions skill score
SPREADS = [8, 15, 25, 40, 60]  # km, tried for the chances
METHODS = ["no motion", "extrapolation", "wind only", "changing flow", "HRRR", "GFS"]
BINS = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]


def gfs_echo(cycle, lead, lat, lon):
    """Composite reflectivity of the global model."""
    from herbie import Herbie

    from synoptic_charts.data.fields import _ranges, decode

    r = next(decode(_ranges(Herbie(cycle, model="gfs", product="pgrb2.0p25", fxx=lead, verbose=False), ":REFC:entire atmosphere")))
    i = np.clip(np.rint((lat - r.lat[0]) / 0.25).astype(int), 0, r.lat.size - 1)
    j = np.clip(np.rint((lon - r.lon[0]) / 0.25).astype(int), 0, r.lon.size - 1)
    return r.values[np.ix_(i, j)]


def table(forecast, truth, known, level):
    """Hits, misses and false alarms, cell by cell; and the sums of the fractions skill score."""
    f, o = (forecast >= level) & known, (truth >= level) & known
    size = int(round(BOX_KM / 4.4)) | 1
    pf, po = (uniform_filter(a.astype(np.float32), size) for a in (f, o))
    return [int((f & o).sum()), int((~f & o).sum()), int((f & ~o).sum()),
            float(((pf - po)[known] ** 2).sum()), float((pf[known] ** 2 + po[known] ** 2).sum())]


def one_date(t0, config):
    from synoptic_charts import radar as R
    from synoptic_charts.data import mrms

    wanted = [t0 + timedelta(minutes=10 * k) for k in range(-6, 1)] + [t0 + timedelta(hours=h) for h in AHEAD]
    listed = mrms.available(wanted[0] - mrms.APART, wanted[-1] + mrms.APART)
    picked = [mrms.nearest(listed, t) for t in wanted]
    if any(p is None for p in picked):
        return {"date": t0.isoformat(), "problem": "radar missing"}
    images = [mrms.fetch(p[1]) for p in picked]
    past, times = images[:7], [p[0] for p in picked[:7]]
    around = R.fetch_surroundings(times[0], t0 + timedelta(hours=AHEAD[-1]), config, now=t0)
    flow = around.flow
    motion, trust = R.motion_now(past, times, flow)
    steps = AHEAD[-1] * 6
    backs = {"extrapolation": R.trace_back(motion, flow, times[-1], steps, evolve=False),
             "changing flow": R.trace_back(motion, flow, times[-1], steps),
             "wind only": R.trace_back(flow.at(times[-1]), flow, times[-1], steps)}
    run, valid, model = R.fetch_hrrr(t0, AHEAD)
    now = R.coarser(past[-1])
    out = {"date": t0.isoformat(), "scores": {}, "sums": {}, "said": {}, "echoes": []}
    bright = {k: R.brightness(f) for k, f in (("now", past[-1]), ("half", past[3]))}
    later = {}
    for h, image in zip(AHEAD, images[7:]):
        truth = R.as_dbz(R.coarser(image))
        later[h] = R.brightness(image)
        carry = lambda back: R.as_dbz(R.look_up(now, back[6 * h - 1], R.FINE_LAT, R.FINE_LON, R.FINE))  # noqa: E731, B023
        maps = {"no motion": R.as_dbz(now), **{name: carry(back) for name, back in backs.items()},
                "HRRR": model[valid.index(t0 + timedelta(hours=h))],
                "GFS": gfs_echo(around.cycle, round((t0 - around.cycle) / timedelta(hours=1)) + h, R.FINE_LAT, R.FINE_LON)}
        known = np.isfinite(truth)
        for m in maps.values():
            known &= np.isfinite(m)
        out["scores"][h] = {name: [table(maps[name], truth, known, level) for level in LEVELS] for name in METHODS}

        spots = np.zeros_like(known)
        spots[::3, ::3] = known[::3, ::3]
        for level in LEVELS:
            o = (truth >= level)[spots].astype(float)
            share = R.share_nearby(maps["HRRR"], level, R.MODEL_SPREAD_KM)
            # Sums from which any weights, and their Brier score, follow.
            for km in SPREADS:
                a, b = R.share_nearby(maps["changing flow"], level, km)[spots], share[spots]
                out["sums"][f"{h} {level} {km}"] = [float(x) for x in (a @ a, a @ b, b @ b, a @ o, b @ o, o.sum(), o.size)]
            if h <= 3:
                for name, m in (("both", share), ("alone", None)):
                    p = R.chance(maps["changing flow"], m, level, h)[spots]
                    k = np.digitize(p, BINS)
                    n = len(BINS) + 1
                    out["said"][f"{h} {level} {name}"] = [np.bincount(k, w, n).tolist() for w in (None, p, o)] + [float(((p - o) ** 2).sum())]

    for e in R.find_echoes(bright["now"]):
        wide = R.spread_over(bright["now"].shape, e)
        path = R.trace_forward(e.lat, e.lon, motion, flow, times[-1], 18)[:, 0]
        km = [-float(R.sample(m, e.lat, e.lon)) * 1.8 for m in motion]  # in 30 minutes
        size, half = R.amount(bright["now"], wide), R.amount(bright["half"], wide, km)
        row = {"size": size, "half": half}
        for h in (1, 2, 3):
            # The footprint goes along with the flow, turning and stretching.
            back = backs["changing flow"][6 * h - 1]
            LAT, LON = np.meshgrid(R.FINE_LAT, R.FINE_LON, indexing="ij")
            i = np.floor((LAT + R._upsample(back[0]) - 20) / R.FINE).astype(int).clip(0, wide.shape[0] - 1)
            j = np.floor((LON + R._upsample(back[1]) + 130) / R.FINE).astype(int).clip(0, wide.shape[1] - 1)
            there = path[6 * h]
            lift = {k: float(R.sample(R.Flow(flow.times, v, v).at(times[-1] + timedelta(hours=h))[0], *there)) for k, v in around.lift.items()}
            row[h] = {"size": R.amount(later[h], wide[i, j]), **lift}
        out["echoes"].append(row)
    return out


def run(part, parts, folder):
    from synoptic_charts import Config

    Path(folder).mkdir(parents=True, exist_ok=True)
    for t0 in (FIT + TEST)[part::parts]:
        begun = time.time()
        with tempfile.TemporaryDirectory() as cache:
            try:
                found = one_date(t0, Config(cache_dir=Path(cache), output_dir=Path(cache)))
            except Exception:
                traceback.print_exc()
                continue
        (Path(folder) / f"{t0:%Y%m%d%H}.json").write_text(json.dumps(found))
        print(t0, found.get("problem", f"{len(found.get('echoes', []))} echo areas"), round(time.time() - begun), "s", flush=True)


def score(folder):
    found = {}
    for path in sorted(Path(folder).rglob("*.json")):
        r = json.loads(path.read_text())
        if "scores" in r:
            found[r["date"]] = r
    sets = {"fit": [found[t.isoformat()] for t in FIT if t.isoformat() in found],
            "test": [found[t.isoformat()] for t in TEST if t.isoformat() in found]}
    print("ROW dates", {k: len(v) for k, v in sets.items()})
    random = np.random.default_rng(0)
    success = lambda s: s[..., 0] / s[..., :3].sum(-1)  # noqa: E731
    fractions = lambda s: 1 - s[..., 3] / s[..., 4]  # noqa: E731
    for name, dates in sets.items():
        for n, level in enumerate(LEVELS):
            tables = np.array([[[r["scores"][str(h)][m][n] for h in AHEAD] for m in METHODS] for r in dates])
            for what, f in (("overlap", success), (f"fractions, {BOX_KM} km", fractions)):
                total = f(tables.sum(0))
                for m, row in zip(METHODS, total):
                    print(f"ROW {name} {level} dBZ {what:16} {m:14}", " ".join(f"{h} h {v:.3f} " for h, v in zip(AHEAD, row)))
            pick = random.integers(0, len(dates), (2000, len(dates)))
            again = success(tables[pick].sum(1))
            for a, b in (("changing flow", "extrapolation"), ("changing flow", "HRRR")):
                gap = again[:, METHODS.index(a)] - again[:, METHODS.index(b)]
                low, high = np.quantile(gap, [0.05, 0.95], axis=0)
                print(f"ROW {name} {level} dBZ {a} less {b}:", " ".join(f"{h} h {x:+.3f} to {y:+.3f} " for h, x, y in zip(AHEAD, low, high)))

    skill = lambda miss, hits, count: 1 - miss / (hits * (1 - hits / count))  # noqa: E731
    from synoptic_charts import radar as R

    for level in LEVELS:
        for h in AHEAD:
            tried = {}
            for km in SPREADS:
                aa, ab, bb, ao, bo, o, count = np.sum([r["sums"][f"{h} {level} {km}"] for r in sets["fit"]], axis=0)
                w = np.linalg.solve([[aa, ab], [ab, bb]], [ao, bo])
                miss = w @ [[aa, ab], [ab, bb]] @ w - 2 * w @ [ao, bo] + o
                tried[km] = f"{skill(miss, o, count):.3f} (weights {w.round(3).tolist()}, alone {ao / aa:.3f})"
            print(f"ROW fitted {level} dBZ {h} h, skill by spread in km:", "; ".join(f"{km}: {t}" for km, t in tried.items()))
        for h in (1, 2, 3):
            for kind in ("alone", "both"):
                rows = [r["said"][f"{h} {level} {kind}"] for r in sets["test"]]
                count, said, got = (np.sum([r[k] for r in rows], axis=0) for k in range(3))
                miss = sum(r[3] for r in rows)
                pairs = " ".join(f"{100 * p / c:.0f}/{100 * g / c:.0f}" for c, p, g in zip(count, said, got) if c > 500)
                print(f"ROW test {level} dBZ {h} h {kind:5}: skill {skill(miss, got.sum(), count.sum()):.3f}; percent said/happened {pairs}")

    for h in (1, 2, 3):
        rows = {name: [(e["size"], e["half"], e[str(h)]) for r in dates for e in r["echoes"] if e["size"] > 0 and e["half"] > 0] for name, dates in sets.items()}

        def growth(row):
            return np.clip(np.log(max(row[2]["size"], 1) / row[0]), -3, 2)

        fit = rows["fit"]
        x = np.array([[1, np.clip(np.log(a / b), -1.5, 1.5), np.log(a / 1000), np.clip(c["ascent"], -1.5, 1.5)] for a, b, c in fit])
        print(f"ROW growth {h} h fitted:", np.linalg.lstsq(x, np.array([growth(r) for r in fit]), rcond=None)[0].round(3).tolist())
        test = rows["test"]
        y = np.array([growth(r) for r in test])
        p = np.log([R.expected_growth(a, b, c["ascent"], h) for a, b, c in test])
        others = " ".join(f"{k} {np.corrcoef([r[2][k] for r in test], y)[0, 1]:+.2f}" for k in ("ascent", "q_vector", "frontogenesis"))
        print(f"ROW growth {h} h test, {len(test)} areas: explained {1 - ((y - p) ** 2).mean() / y.var():.2f}; correlation with growth: expected {np.corrcoef(p, y)[0, 1]:+.2f} {others}")
        if h == 2:
            before = np.log([R.expected_growth(a, b, c["ascent"], h) for a, b, c in fit])
            cuts = np.quantile(before, [0.2, 0.4, 0.6, 0.8])
            print("ROW growth 2 h, fifths of the first set at", np.exp(cuts).round(2).tolist())
            for k in range(5):
                mine = y[np.digitize(p, cuts) == k]
                print(f"ROW growth 2 h test, fifth {k + 1}: {len(mine)} areas; grew {(mine > 0).mean():.0%}, lost over half {(mine < np.log(0.5)).mean():.0%}, median {np.exp(np.median(mine)):.2f} of the size")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        score(sys.argv[2])
