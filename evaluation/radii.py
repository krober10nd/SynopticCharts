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


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect()
