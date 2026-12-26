"""Score the vortex models against the reported radii of 34, 50 and 64 kt wind.

    python evaluation/radii.py collect      # downloads the storm files; writes evaluation/radii.json.gz
    python evaluation/radii.py choose       # looks at storms of 2021 to 2023 only
    python evaluation/radii.py score        # storms of 2024 to 2026, with the settings in the package

The forecasts are those of ``cyclones.json.gz``, and a storm belongs to the same sample as there. These rules were
written down before the table existed:

- A reported radius is the farthest that a wind reaches in a quadrant. The same is read off each model's wind as the app
  draws it, with inflow and the storm's motion. Error is the mean over the four quadrants, in km.
- Truth is the radius analyzed at the time. These are estimates too, mostly from satellites: good to about 20 to 40%
  where no aircraft flies. No model can be shown to be better than that.
- The shape now. The Chavas-Lin-Emanuel wind and Holland's by quadrants are told the strength and the 34 kt radii, and
  must find those of 50 and 64 kt. Holland (1980) is told the strength, the central pressure and the core radius, and must
  find all three. Beside them, the usual share: the median ratio to the 34 kt radius in the earlier storms.
- The size ahead, at 24 to 120 hours, without any official radii, as in most oceans: the outer size kept, with the strength
  from the intensity model. Beside it: radii left as they are, the GFS, HAFS-A and the official forecast.
- Settings are changed only if that lowers the error by more than 2% in years that they were not fitted to.
- Models are compared on the same cases. Ranges come from drawing whole storms again (2000 times).
- As a lenient measure, a radius is also right if within 25%, or 20 km if that is more; ahead, at some time within 12 hours.
"""

import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
TABLE = HERE / "radii.json.gz"
SOURCES = {"official": ("OFCL",), "GFS": ("AVNO", "AVNX"), "HAFS-A": ("HFSA",)}
MILE = 1.852
SHAPES = ("complete", "quadrants", "holland", "usual share")


def collect():
    from cyclones import archive

    from synoptic_charts.data.fields import DataFetchError
    from synoptic_charts.tropics import storms

    cases = json.loads(gzip.decompress((HERE / "cyclones.json.gz").read_bytes()))
    wanted = {}
    for c in cases:
        wanted.setdefault(c["code"], []).append(datetime.strptime(c["time"], "%Y%m%d%H"))
    used = {"CARQ", *(n for names in SOURCES.values() for n in names)}
    miles = lambda fix: {str(k): [round(r / MILE) for r in v] for k, v in fix.radii.items()}  # noqa: E731

    def one(code):
        try:
            text = storms.fetch_file(code, datetime(2026, 12, 25))
        except (DataFetchError, OSError) as error:
            print("SKIPPED", code, type(error).__name__, str(error)[:100], flush=True)
            return []
        rows = storms.read_lines("\n".join(line for line in text.splitlines() if line.split(",", 5)[4:5] and line.split(",", 5)[4].strip() in used))
        seen = {run: f for (run, source, tau), f in rows.items() if source == "CARQ" and tau == 0 and f.wind}
        out = []
        for cycle in wanted[code]:
            if cycle not in seen:
                print("NOT FOUND", code, cycle, flush=True)
                continue
            now, given = seen[cycle], {}
            for label, names in SOURCES.items():
                for n in names:
                    found = sorted((tau, miles(f)) for (run, source, tau), f in rows.items() if run == cycle and source == n and f.wind and tau > 0 and f.radii)
                    if found:
                        given[label] = found
                        break
            out.append({"code": code, "time": cycle.strftime("%Y%m%d%H"), "now": miles(now), "radius": now.radius and round(now.radius / MILE), "pressure": now.pressure, "around": now.around,
                        "later": [[round((t - cycle) / timedelta(hours=1)), miles(f)] for t, f in sorted(seen.items()) if timedelta(0) < t - cycle <= timedelta(hours=132)], "forecasts": given})
        return out

    with ThreadPoolExecutor(3) as pool:
        found = [c for cases in pool.map(one, sorted(wanted)) for c in cases]
    found.sort(key=lambda c: (c["time"], c["code"]))
    TABLE.write_bytes(gzip.compress(json.dumps(found, separators=(",", ":")).encode(), 9, mtime=0))
    print(len(found), "of", len(cases), "cases;", sum("34" in c["now"] for c in found), "with a 34 kt radius", flush=True)
    archive("radii", TABLE)


LEVELS = ("34", "50", "64")
LEADS = np.array([24, 48, 72, 96, 120])


def km(radii) -> np.ndarray:
    return np.array(radii, dtype=float) * MILE


class Cases:
    """The saved forecasts of one sample of storms, with their radii and what the intensity model expects."""

    def __init__(self, first: int, last: int):
        import intensity
        from synoptic_charts.tropics import intensity as fast

        table = intensity.load()
        table = [c for c, y in zip(table, intensity.year_of(table)) if first <= y <= last]
        radii = {(c["code"], c["time"]): c for c in json.loads(gzip.decompress(TABLE.read_bytes()))}
        table = [c for c in table if (c["code"], c["time"]) in radii]
        self.table, self.radii = table, [radii[c["code"], c["time"]] for c in table]
        batch = intensity.Batch(table)
        self.storm, self.year, self.basin, self.strength = batch.storm, batch.year, batch.basin, batch.run(fast.SETTINGS)
        self.end = batch.end

    def motion(self, i: int, hour: int = 0):
        """East and north, m/s, over the 6 hours around a time, or after the start."""
        from synoptic_charts.tropics.vortex import KM

        c = self.table[i]
        a, b = max(hour // 6 - 1, 0), min(hour // 6 + 1, len(c["lat"]) - 1)
        lat, lon, seconds = c["lat"], c["lon"], (b - a) * 21600
        return (lon[b] - lon[a]) * np.cos(np.radians((lat[a] + lat[b]) / 2)) * KM * 1e3 / seconds, (lat[b] - lat[a]) * KM * 1e3 / seconds

    def known(self, i: int):
        """The 34 kt radii now, if all four quadrants have one."""
        now = self.radii[i]["now"].get("34")
        return km(now) if now and all(now) else None


# ---- The shape now

def shape_now(cases: Cases, ratio) -> dict:
    """For each model the radii (case, level, quadrant) in km; NaN where it cannot be asked or nothing was reported."""
    from synoptic_charts.mixing import KNOTS
    from synoptic_charts.tropics import vortex

    n = len(cases.table)
    out = {k: np.full((n, 3, 4), np.nan) for k in ("seen", *SHAPES)}
    for i in range(n):
        far, about, c = cases.known(i), cases.radii[i], cases.table[i]
        if far is None:
            continue
        lat, wind, motion = c["lat"][0], c["wind"] / KNOTS, cases.motion(i)
        peak = vortex.circular_part(wind, motion)
        for k, level in enumerate(LEVELS):
            if level in about["now"]:
                out["seen"][i, k] = km(about["now"][level])
        shape = vortex.complete_from_edge(peak, vortex.size_from_radii(peak, lat, far, motion).edge, lat)
        out["complete"][i] = vortex.drawn_radii(lambda r, a: shape(r), peak, shape.radius, lat, motion)
        out["usual share"][i] = np.stack([far * s for s in ratio])
        if about["radius"] and about["pressure"] and about["around"]:
            radius, deficit = about["radius"] * MILE, about["around"] - about["pressure"]
            out["holland"][i] = vortex.drawn_radii(lambda r, a: vortex.holland(r, peak, radius, deficit, lat), peak, radius, lat, motion)
            bent = vortex.fit_quadrants(peak, radius, deficit, lat, vortex.usual_shares({34: tuple(far)}, wind), motion)
            out["quadrants"][i] = vortex.drawn_radii(bent, peak, radius, lat, motion)
    return out


def usual_ratio(cases: Cases):
    """Median ratio of the mean 50 and 64 kt radii to the 34 kt one."""
    ratio = [[np.mean(c["now"][k]) / np.mean(c["now"]["34"]) for c in cases.radii if k in c["now"] and all(c["now"].get("34", [0]))] for k in ("50", "64")]
    return 1.0, float(np.median(ratio[0])), float(np.median(ratio[1]))


# ---- The size ahead

def size_ahead(cases: Cases) -> dict:
    """34 kt radii (case, lead, quadrant)."""
    from synoptic_charts.mixing import KNOTS
    from synoptic_charts.tropics import vortex

    n = len(cases.table)
    out = {k: np.full((n, LEADS.size, 4), np.nan) for k in ("seen", "this app", "without lopsidedness", "left as it is", *SOURCES)}
    out["low"], out["high"] = (np.full((n, LEADS.size, 4), np.nan) for _ in range(2))
    for i in range(n):
        far, about, c = cases.known(i), cases.radii[i], cases.table[i]
        if far is None:
            continue
        lat, motion = c["lat"][0], cases.motion(i)
        peak = vortex.circular_part(c["wind"] / KNOTS, motion)
        size = vortex.size_from_radii(peak, lat, far, motion)
        later = {h: km(r["34"]) for h, r in about["later"] if "34" in r}
        for k, h in enumerate(LEADS):
            if h > cases.end[i] or h not in later:
                continue
            out["seen"][i, k], out["left as it is"][i, k] = later[h], far
            near = np.array([r for t, r in later.items() if abs(t - h) <= 12])
            out["low"][i, k], out["high"][i, k] = near.min(0), near.max(0)
            for source in SOURCES:
                told = dict((t, r) for t, r in about["forecasts"].get(source, []))
                wind = (c["forecasts"].get(source) or [None] * 10)[h // 12 - 1]
                if h in told and "34" in told[h]:
                    out[source][i, k] = km(told[h]["34"])
                elif wind is not None and wind < 34:
                    out[source][i, k] = 0  # it has no such wind then
            lat = c["lat"][h // 6]
            then, motion = size.later(h), cases.motion(i, h)
            peak = vortex.circular_part(cases.strength[i, h // 12 - 1] / KNOTS, motion)
            shape = vortex.complete_from_edge(peak, then.edge, lat)
            out["without lopsidedness"][i, k] = vortex.drawn_radii(lambda r, a: shape(r), peak, shape.radius, lat, motion, (34,))[0]
            out["this app"][i, k] = out["without lopsidedness"][i, k] * then.lopsided
    return out


# ---- Scores

def tally(cases: Cases, found: dict, names, which, low=None, high=None, draws=2000):
    """Scores by column (level or lead) on the cases that all the named models have."""
    seen = found["seen"]
    low, high = (seen if v is None else v for v in (low, high))
    good = np.isfinite(seen).all(-1) & np.asarray(which)[:, None]
    for name in names:
        good = good & np.isfinite(found[name]).all(-1)
    storms, index = np.unique(cases.storm, return_inverse=True)
    weight = np.stack([np.bincount(index[g], minlength=storms.size) for g in good.T], 1).astype(float)
    rng = np.random.default_rng(0)
    picks = np.array([np.bincount(rng.integers(0, storms.size, storms.size), minlength=storms.size) for _ in range(draws)], float)
    out = {"count": good.sum(0).tolist(), "storms": [len(set(cases.storm[g])) for g in good.T],
           "size": [float(seen[g, k].mean()) if g.any() else np.nan for k, g in enumerate(good.T)]}
    drawn = {}
    for name in names:
        f = found[name]
        error = np.where(good[..., None], np.abs(f - seen), 0).mean(-1)
        near = (f >= np.minimum(0.75 * low, low - 20)) & (f <= np.maximum(1.25 * high, high + 20))
        sums = np.stack([np.bincount(index, e, storms.size) for e in error.T], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            drawn[name] = (picks @ sums) / (picks @ weight)
            out[name] = {"error": (sums.sum(0) / weight.sum(0)).tolist(), "range": np.nanpercentile(drawn[name], [5, 95], axis=0).tolist(),
                         "bias": [float((f[g, k] - seen[g, k]).mean() / seen[g, k].mean() * 100) if g.any() else np.nan for k, g in enumerate(good.T)],
                         "near": [float(near[g, k].mean()) if g.any() else np.nan for k, g in enumerate(good.T)]}
    return out, drawn


def lines(title, scores, names, columns):
    print(f"\n{title}")
    row = lambda label, values, form: print(f"  {label:26}" + "".join(form.format(v) for v in values))  # noqa: E731
    row("", columns, "{:>9}")
    row("cases", scores["count"], "{:9d}")
    row("storms", scores["storms"], "{:9d}")
    row("mean radius seen, km", scores["size"], "{:9.0f}")
    for what, words, form in (("error", "mean error, km", "{:9.0f}"), ("bias", "mean of model less seen, %", "{:+9.0f}"), ("near", "share right, leniently", "{:9.2f}")):
        print(words)
        for name in names:
            row(name, scores[name][what], form)
    print("mean error, 5 to 95% range")
    for name in names:
        row(name, [f"{a:.0f}-{b:.0f}" for a, b in zip(*scores[name]["range"])], "{:>9}")


AMERICAN = ("AL", "EP", "CP")
FAR = ("left as it is", "GFS", "HAFS-A", "official")


def choose():
    """Storms of 2021 to 2023: the settings of ``Size``, each judged in the year that it was not chosen on."""
    import itertools

    from synoptic_charts.tropics import vortex

    cases = Cases(2021, 2023)
    found = size_ahead(cases)
    seen, years = found["seen"], cases.year
    good = np.isfinite(seen).all(-1) & np.isfinite(found["left as it is"]).all(-1)

    def error(f, years_in):
        e = np.abs(f - seen).mean(-1)
        return np.mean([e[good[:, k] & years_in, k].mean() for k in range(LEADS.size)])

    names = ("TYPICAL_OUTER_KM", "OUTER_SPREAD", "SIZE_H", "LOPSIDED_H")
    kept = [getattr(vortex, n) for n in names]
    # Lopsidedness of 0.01 h is none, and a size of 1e9 h is for good.
    families = {"size kept for good": itertools.product((900.0, 1100.0), (0.3, 0.45), (1e9,), (0.01,)),
                "and lopsidedness": itertools.product((900.0, 1100.0), (0.3, 0.45), (1e9,), (24.0, 48.0, 72.0)),
                "and size forgotten": itertools.product((900.0, 1100.0), (0.3, 0.45), (480.0, 240.0, 120.0), (24.0, 48.0, 72.0))}
    print(f"radii left as they are: {error(found['left as it is'], years > 0):.1f} km")
    for label, family in families.items():
        ran = {}
        for values in family:
            for n, v in zip(names, values):
                setattr(vortex, n, v)
            ran[values] = size_ahead(cases)["this app"]
        out = []
        for y in np.unique(years):
            best = min(ran, key=lambda v: error(ran[v], years != y))
            out.append((error(ran[best], years == y), good[years == y].sum()))
        best = min(ran, key=lambda v: error(ran[v], years > 0))
        print(f"{label:22} {error(ran[best], years > 0):.1f} km with {best}; in years left out {np.average([o[0] for o in out], weights=[o[1] for o in out]):.1f}", flush=True)
    for n, v in zip(names, kept):
        setattr(vortex, n, v)
    print("usual share of the 34 kt radius at 34, 50, 64 kt:", [round(r, 2) for r in usual_ratio(cases)], "- in the package", vortex.USUAL_SHARE)


def report(cases: Cases, ratio) -> dict:
    now, ahead = shape_now(cases, ratio), size_ahead(cases)
    west = np.isin(cases.basin, AMERICAN)
    out = {}
    for title, names, which in (("all oceans", SHAPES, west | True), ("American waters", SHAPES, west), ("elsewhere", SHAPES, ~west)):
        out["now, " + title], _ = tally(cases, now, names, which)
        lines(f"SHAPE NOW, {title}: radii of 34, 50 and 64 kt (the 34 kt radius is given, except to holland)", out["now, " + title], names, LEVELS)
    own = ("this app", "without lopsidedness")
    for title, names, which in (("all oceans", own + FAR[:1], west | True), ("elsewhere", own + FAR[:1], ~west), ("all oceans, with the GFS", own + FAR[:2], west | True),
                                ("American waters, with the official forecast", own + ("left as it is", "GFS", "official"), west),
                                ("American waters, with HAFS-A", own + FAR, west)):
        out["ahead, " + title], drawn = tally(cases, ahead, names, which, ahead["low"], ahead["high"])
        lines(f"SIZE AHEAD, {title}: radius of 34 kt, by hours", out["ahead, " + title], names, LEADS)
        print("mean error of this app less the other's, 5 to 95% range")
        for name in names[1:]:
            d = np.nanpercentile(drawn["this app"] - drawn[name], [5, 95], axis=0)
            print(f"  {name:26}" + "".join(f"{f'{a:+.0f} to {b:+.0f}':>13}" for a, b in d.T))
    return out


def score():
    """Storms of 2024 to 2026, once."""
    ratio = usual_ratio(Cases(2021, 2023))
    out = report(Cases(2024, 2026), ratio)
    clean = lambda v: {k: clean(x) for k, x in v.items()} if isinstance(v, dict) else [clean(x) for x in v] if isinstance(v, list) else round(v, 3) if v == v else None  # noqa: E731
    (HERE / "scores" / "radii.json").write_text(json.dumps(clean(out), indent=1) + "\n")


if __name__ == "__main__":
    {"collect": collect, "choose": choose, "score": score}[sys.argv[1]]()
