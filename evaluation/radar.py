"""How far ahead can radar echoes be carried, and does letting the flow change help?

    python evaluation/radar.py run 0 16 results/     # part 0 of 16
    python evaluation/radar.py score results/

Two sets of 96 dates, April 2021 to December 2026, each about every 21 days and moving
through the hours of the day, over the whole lower 48. They were fixed in advance, so no
case was picked for its behavior. What the app uses was chosen on the first set; the
scores come from the second. Every method sees only what was out at the time.
Resampling is by date, since echoes on one date are not independent.

Result on the second set, as overlap (hits over hits, misses and false alarms) of 20 dBZ cell by cell:

    hours ahead                      1     2     3     4     5     6     8    12
    echoes left in place           0.34  0.23  0.18  0.14  0.12  0.10  0.08  0.06
    carried by the wind alone      0.38  0.26  0.20  0.16  0.13  0.11  0.09  0.06
    carried, motion fixed          0.45  0.32  0.25  0.20  0.16  0.14  0.10  0.07
    carried, flow changing         0.45  0.33  0.25  0.21  0.17  0.15  0.11  0.07
    HRRR                           0.25  0.23  0.22  0.22  0.21  0.21  0.20  0.19
    the two blended (used)         0.46  0.35  0.29  0.25  0.23  0.22  0.20  0.20

The blend beats both of its parts to 6 hours (90% range over the better one at 4 hours +0.032 to
+0.040), and equals the HRRR from 8. On the first set, averaging the last four HRRR runs, or moving the
HRRR by how far off it is now, added at most 0.008 to the skill of the chances once blended, so neither is used.

Letting the flow change is a small gain, but sure from the first hour on (90% range at 3 hours
+0.007 to +0.011). Expected growth explained a quarter of the variation in echo size 2 hours later, most of
it from the last half hour's trend; the correlation was 0.25 for the model's ascent, 0.13 for Q-vector
forcing and 0.06 for frontogenesis.

Chances of 20 dBZ came true within 4 points of what was said to 4 hours. Later, those above one half
were 5 to 15 points too high (at 8 hours 59% said, 51% happened). Those of 35 dBZ above one half were too high from 2 hours on.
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
AHEAD = [1, 2, 3, 4, 5, 6, 8, 12]  # hours
LEVELS = [20, 35]  # dBZ
BOX_KM = 40  # neighborhood of the fractions skill score
METHODS = ["no motion", "extrapolation", "wind only", "carried", "HRRR", "blend"]
BINS = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]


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
    flow, model = around.flow, R.fetch_hrrr(times[-1], AHEAD[-1])
    scene = R.work_out(past, times, around, model)
    motion, steps = scene.motion, AHEAD[-1] * 6
    backs = {"extrapolation": R.trace_back(motion, flow, times[-1], steps, evolve=False),
             "wind only": R.trace_back(flow.at(times[-1]), flow, times[-1], steps)}
    now = R.coarser(past[-1])
    axes = R.FINE_LAT, R.FINE_LON
    out = {"date": t0.isoformat(), "scores": {}, "sums": {}, "said": {}, "echoes": []}
    bright = {k: R.brightness(f) for k, f in (("now", past[-1]), ("half", past[3]))}
    later = {}
    for h, image in zip(AHEAD, images[7:]):
        n = scene.minutes.index(60 * h)
        truth = R.as_dbz(R.coarser(image))
        later[h] = R.brightness(image)
        maps = {"no motion": now, **{name: R.look_up(now, back[6 * h - 1], *axes, R.FINE) for name, back in backs.items()},
                "carried": R.look_up(now, scene.back[n], *axes, R.FINE), "HRRR": model.images[model.times.index(t0 + timedelta(hours=h))],
                "blend": scene.picture(n, *axes)}
        maps = {name: R.as_dbz(m) for name, m in maps.items()}
        # Where echo would come from outside the radar's view, a carried forecast says nothing, which scores as no echo.
        known = np.isfinite(truth) & np.isfinite(maps["HRRR"]) & np.isfinite(maps["no motion"]) & np.isfinite(maps["blend"])
        for name in ("extrapolation", "wind only", "carried"):
            maps[name] = np.nan_to_num(maps[name], nan=R.CLEAR)
        out["scores"][h] = {name: [table(maps[name], truth, known, level) for level in LEVELS] for name in METHODS}

        there = truth[: 2 * R.CHANCE_LAT.size : 2, : 2 * R.CHANCE_LON.size : 2]
        carried = R.as_dbz(R.look_up(now, scene.back[n], *axes, R.FINE))
        for level in LEVELS:
            p = scene.chances[level][n].astype(float) / 100
            a = R.share_nearby(carried, level, float(np.interp(h, R.HOURS, R.SPREAD_KM)))
            b = R.share_nearby(R.as_dbz(model.images[model.times.index(t0 + timedelta(hours=h))]), level, R.model_spread_km(h))
            spots = np.isfinite(there) & (scene.chances[level][n] != 255)
            both = spots & np.isfinite(a) & np.isfinite(b)
            o = (there >= level).astype(float)
            # Sums from which the weights, and their Brier score, follow.
            x, y, z = a[both].astype(float), b[both].astype(float), o[both]
            out["sums"][f"{h} {level}"] = [float(v) for v in (x @ x, x @ y, y @ y, x @ z, y @ z, z.sum(), z.size)]
            k, bins = np.digitize(p[spots], BINS), len(BINS) + 1
            out["said"][f"{h} {level}"] = [np.bincount(k, w, bins).tolist() for w in (None, p[spots], o[spots])] + [float(((p - o)[spots] ** 2).sum())]

    for e in R.find_echoes(bright["now"]):
        wide = R.spread_over(bright["now"].shape, e)
        path = R.trace_forward(e.lat, e.lon, motion, flow, times[-1], 18)[:, 0]
        km = [-float(R.sample(m, e.lat, e.lon)) * 1.8 for m in motion]  # in 30 minutes
        size, half = R.amount(bright["now"], wide), R.amount(bright["half"], wide, km)
        row = {"size": size, "half": half}
        for h in (1, 2, 3):
            # The footprint goes along with the flow, turning and stretching.
            back = scene.back[scene.minutes.index(60 * h)]
            LAT, LON = np.meshgrid(R.FINE_LAT, R.FINE_LON, indexing="ij")
            i = np.floor((LAT + R.spread_out(back[0], *axes) - 20) / R.FINE).astype(int).clip(0, wide.shape[0] - 1)
            j = np.floor((LON + R.spread_out(back[1], *axes) + 130) / R.FINE).astype(int).clip(0, wide.shape[1] - 1)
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
            for a, b in (("carried", "extrapolation"), ("carried", "HRRR"), ("blend", "carried"), ("blend", "HRRR")):
                gap = again[:, METHODS.index(a)] - again[:, METHODS.index(b)]
                low, high = np.quantile(gap, [0.05, 0.95], axis=0)
                print(f"ROW {name} {level} dBZ {a} less {b}:", " ".join(f"{h} h {x:+.3f} to {y:+.3f} " for h, x, y in zip(AHEAD, low, high)))

    skill = lambda miss, hits, count: 1 - miss / (hits * (1 - hits / count))  # noqa: E731
    from synoptic_charts import radar as R

    single = {}  # the best weight of either part without the other
    for level in LEVELS:
        for h in AHEAD:
            aa, ab, bb, ao, bo, o, count = np.sum([r["sums"][f"{h} {level}"] for r in sets["fit"]], axis=0)
            w = np.linalg.solve([[aa, ab], [ab, bb]], [ao, bo])
            single[level, h] = ao / aa, bo / bb
            print(f"ROW fitted {level} dBZ {h} h: weights {w.round(3).tolist()}, carried alone {ao / aa:.3f}, HRRR alone {bo / bb:.3f}")
        for h in AHEAD:
            rows = [r["said"][f"{h} {level}"] for r in sets["test"]]
            count, said, got = (np.sum([r[k] for r in rows], axis=0) for k in range(3))
            pairs = " ".join(f"{100 * p / c:.0f}/{100 * g / c:.0f}" for c, p, g in zip(count, said, got) if c > 500)
            aa, ab, bb, ao, bo, o, n = np.sum([r["sums"][f"{h} {level}"] for r in sets["test"]], axis=0)
            alone = [skill(w * w * q - 2 * w * m + o, o, n) for w, q, m in zip(single[level, h], (aa, bb), (ao, bo))]
            print(f"ROW test {level} dBZ {h} h: skill {skill(sum(r[3] for r in rows), got.sum(), count.sum()):.3f}, carried alone {alone[0]:.3f}, "
                  f"HRRR alone {alone[1]:.3f}; percent said/happened {pairs}")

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
