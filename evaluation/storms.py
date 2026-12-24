"""Score the wind mixing estimate on past windstorms.

    python evaluation/storms.py run 2024-12-11 results/
    python evaluation/storms.py score results/

FIRST holds the three storms that shaped the method. NEW was listed before any
of its results were seen, and is the fair test. Do not tune anything to NEW: if
the method changes because of these scores, add fresh storms.
"""

import json
import sys
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# Start of the 24-hour period scored; the forecast run is 24 hours earlier.
FIRST = {
    "2022-12-23": datetime(2022, 12, 23, 0),
    "2023-12-18": datetime(2023, 12, 18, 0),
    "2024-01-10": datetime(2024, 1, 9, 18),
}
NEW = {
    "2022-01-17": datetime(2022, 1, 17, 0),
    "2022-02-18": datetime(2022, 2, 18, 0),
    "2022-11-30": datetime(2022, 11, 30, 12),
    "2023-12-11": datetime(2023, 12, 10, 18),
    "2024-01-13": datetime(2024, 1, 13, 0),
    "2024-12-11": datetime(2024, 12, 11, 12),
    "2025-03-06": datetime(2025, 3, 5, 18),
    "2025-12-19": datetime(2025, 12, 19, 0),
}
# Montauk is left out: it reported below every estimate at all 25 times in FIRST.
STATIONS = ["KISP", "KJFK", "KLGA", "KEWR", "KBDR", "KGON", "KPVD", "KBOS"]
# Median observed peak over strongest wind aloft in FIRST: a rival with no physics in it.
JET_SHARE = 0.56
JET_KT = 35.0


def run(storm: str, folder: str) -> None:
    from synoptic_charts import Config
    from synoptic_charts.check import collect, write_check_page

    start = {**FIRST, **NEW}[storm]
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    config = Config(cache_dir=out / "cache", output_dir=out)
    rows = collect("GFS", start - timedelta(hours=24), STATIONS, start, start + timedelta(hours=24), config)
    write_check_page(rows, f"GFS wind mixing against observations, {storm}", out / f"{storm}.html")
    (out / f"{storm}.json").write_text(json.dumps([{**asdict(r), "time": r.time.isoformat()} for r in rows]))
    print(storm, len(rows), "comparisons")


def score(folder: str) -> dict:
    """Print a table for each group of storms, and return the errors."""
    data = {p.stem: json.loads(p.read_text()) for p in sorted(Path(folder).rglob("*.json")) if p.stem in {**FIRST, **NEW}}

    def line(name, rows):
        rows = [r for r in rows if r["jet"] >= JET_KT and r["gust"] is not None]
        if not rows:
            print(f"{name:24s} nothing with {JET_KT:.0f} kt aloft")
            return {}
        seen = np.array([r["observed"] for r in rows])
        guesses = {"estimate": [r["estimate"] for r in rows], "model gust": [r["gust"] for r in rows],
                   "share of jet": [JET_SHARE * r["jet"] for r in rows]}
        result = {k: np.asarray(v, dtype=float) - seen for k, v in guesses.items()}
        print(f"{name:24s} n={len(rows):3d} " + "  ".join(
            f"{k} {np.abs(d).mean():5.1f} ({d.mean():+5.1f})" for k, d in result.items()))
        return result

    print("Average error in kt, with bias in brackets")
    totals = {}
    for group, storms in (("FIRST", FIRST), ("NEW", NEW)):
        have = [s for s in storms if s in data]
        for s in have:
            line(s, data[s])
        rows = [r for s in have for r in data[s]]
        totals[group] = line(f"{group}, all", rows)
        for low, high in ((35, 50), (50, 65), (65, 200)):
            line(f"{group}, {low}-{high} kt aloft", [r for r in rows if low <= r["jet"] < high])
        for station in STATIONS:
            line(f"{group}, {station[1:]}", [r for r in rows if r["station"] == station[1:]])
        if totals[group]:
            d = totals[group]["estimate"]
            print(f"{group}: observed minus estimate, 10/50/90%:", np.percentile(-d, [10, 50, 90]).round(1))
        both = [r for r in rows if r["jet"] >= JET_KT and r["corrected"] is not None]
        if both:
            print(f"{group}: at the observed temperature the estimate's error is",
                  round(np.mean([abs(r["corrected"] - r["observed"]) for r in both]), 1), "instead of",
                  round(np.mean([abs(r["estimate"] - r["observed"]) for r in both]), 1))
        # Peak of each storm at each station, whatever its timing.
        peaks = []
        for s in have:
            for station in {r["station"] for r in data[s]}:
                at = [r for r in data[s] if r["station"] == station and r["gust"] is not None]
                if at and max(r["jet"] for r in at) >= JET_KT:
                    peaks.append([max(r[k] for r in at) for k in ("observed", "estimate", "gust", "jet")])
        if peaks:
            o, e, g, j = np.array(peaks).T
            print(f"{group}: storm peaks n={len(o)}", *(f"{n} {np.abs(v - o).mean():.1f} ({(v - o).mean():+.1f})" for n, v in (
                ("estimate", e), ("model gust", g), ("share of jet", JET_SHARE * j))))
        # Times within a storm are not independent, so resample whole storms.
        if len(have) >= 3 and totals[group]:
            gains = {s: [abs(r["gust"] - r["observed"]) - abs(r["estimate"] - r["observed"]) for r in data[s]
                         if r["jet"] >= JET_KT and r["gust"] is not None] for s in have}
            pools = [g for g in gains.values() if g]
            rng = np.random.default_rng(0)
            draws = [np.mean(np.concatenate([pools[i] for i in rng.integers(len(pools), size=len(pools))])) for _ in range(4000)]
            print(f"{group}: estimate better than model gust by {np.mean(np.concatenate(pools)):+.1f} kt,"
                  f" 90% interval {np.percentile(draws, 5):+.1f} to {np.percentile(draws, 95):+.1f},"
                  f" better in {sum(np.mean(p) > 0 for p in pools)} of {len(pools)} storms")
    return totals


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "run":
        run(*sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        sys.exit(__doc__)
