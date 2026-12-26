"""Collect past forecasts of tropical cyclones, with what the intensity model needs to repeat them.

    python evaluation/cyclones.py run 0 16 results/      # part 0 of 16
    python evaluation/cyclones.py join results/          # writes evaluation/cyclones.json.gz

A forecast is taken every 30 hours from April 2021 to December 2026, so that all four hours of the day are met
equally. At each, every numbered storm in the world of 34 kt or more is a case, if there is a track to follow
for a day: the official one, or else that of the American model (GFS). The sea, air and shear along it come from
the GFS run of the same hour. From early 2026 the files for most oceans no longer hold the GFS track; there the
control run of its ensemble (AC00) is followed. What then happened is the wind analyzed at the time by the responsible center, not
the later best track, since only the former is public for all oceans in one place.

Nothing is scored here. ``intensity.py`` does that from the saved table, without downloading anything.
"""

import gzip
import json
import logging
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TABLE = HERE / "cyclones.json.gz"
CYCLES = [datetime(2021, 4, 1) + timedelta(hours=30 * k) for k in range(1670)]  # to 16 December 2026
LEADS = list(range(12, 121, 12))
SOURCES = {"official": ("OFCL",), "CHIPS": ("CHIP",), "GFS": ("AVNO", "AVNX"), "HAFS-A": ("HFSA",), "HWRF": ("HWRF",), "COAMPS-TC": ("CTCX",),
           "SHIPS with land": ("DSHP",), "LGEM": ("LGEM",), "climate and persistence": ("OCD5",)}
USED = {"CARQ", "OFCL", "AVNO", "AVNX", "AC00", *(n for names in SOURCES.values() for n in names)}


def candidates(first: datetime, last: datetime):
    """Codes and addresses of the storms that may have lived between two times."""
    from synoptic_charts.data.fields import DataFetchError, _get
    from synoptic_charts.tropics import storms

    found = {}
    for year in range(first.year, last.year + 2):  # southern seasons are named for the year they end in
        for folder in (f"{storms.EVERYWHERE}{year}/", storms.EVERYWHERE):
            try:
                page = storms._read(folder)
            except DataFetchError:
                continue
            for code in re.findall(r'href="a((?:al|ep|cp|wp|io|sh|sl)\d{6})\.dat"', page):
                if int(code[4:]) == year and int(code[2:4]) < 50:
                    found.setdefault(code.upper(), f"{folder}a{code}.dat")

    def lives(item):
        code, address = item
        try:
            head = _get(address, {"Range": "bytes=0-600"}, tries=2, patience=20, limit=60).decode("latin-1")
            begin = re.search(r"^\w\w, *\d+, *(\d{10}),", head, re.M)
            end = storms.newest_run(address)
        except DataFetchError as error:
            print("SKIPPED", code, error, flush=True)
            return None
        begin = datetime.strptime(begin[1], "%Y%m%d%H") if begin else None
        return item if begin is None or end is None or (begin <= last and end >= first) else None

    with ThreadPoolExecutor(3) as pool:
        return dict(filter(None, pool.map(lives, sorted(found.items()))))


def read(address: str):
    """A storm's lines, only of the sources used here."""
    from synoptic_charts.tropics import storms

    text = "\n".join(line for line in storms._read(address).splitlines() if line.split(",", 5)[4:5] and line.split(",", 5)[4].strip() in USED)
    return storms.read_name(text), storms.read_lines(text)


def rounded(values, digits=1):
    return [None if v is None or not np.isfinite(v) else round(float(v), digits) for v in values]


def one_case(code, name, lines, cycle, air, land):
    """Everything about one storm at one time, or why it is left out."""
    from synoptic_charts.data.fields import DataFetchError
    from synoptic_charts.mixing import KNOTS
    from synoptic_charts.tropics import scene, storms

    near = {k: f for k, f in lines.items() if cycle - timedelta(hours=96) <= k[0] <= cycle}
    if not near:
        return None
    storm = storms.storm_at(code, name, near, cycle)
    if storm.now.time != cycle or not storm.now.wind or storm.now.wind * KNOTS < 33.5:
        return None
    if storm.now.kind in ("EX", "LO", "WV", "DB", "PT"):
        return None
    try:
        who, fixes = scene.choose_track(storm, {}, cycle)
    except DataFetchError:
        ahead = storm.members.get("AC00", [])
        if not ahead or ahead[-1].time < cycle + timedelta(hours=24):
            raise
        who, fixes = "GFS ensemble control", storms.join(storm.now, ahead)
    track = storms.make_track(fixes, cycle, storm.now.lon)
    fields = scene.Fields(cycle, {}, air, land)
    path, met, at = scene.meet([track], 0.0, fields)[0]
    truth = {(f.time - cycle).total_seconds() / 3600: f for (run, source, tau), f in lines.items() if source == "CARQ" and tau == 0 and run > cycle and f.wind}
    end = min(track.hours[-1], 120)

    def given(names):
        for n in names:
            rows = sorted((tau, f.wind * KNOTS) for (run, source, tau), f in near.items() if source == n and run == cycle and f.wind)
            if len(rows) > 1 and rows[-1][0] >= 12:
                t, w = zip(*rows)
                return rounded([np.interp(h, t, w) if h <= t[-1] else np.nan for h in LEADS], 0)
        return None

    six, two = np.arange(0, end + 0.1, 6), np.arange(0, end + 0.1, 2)
    y, x = track.at(six)
    return {
        "code": code, "name": name, "time": cycle.strftime("%Y%m%d%H"), "followed": who, "wind": round(storm.now.wind * KNOTS), "kind": storm.now.kind,
        "past": [[round((cycle - f.time).total_seconds() / 3600), round((f.wind or 0) * KNOTS)] for f in storm.history if timedelta(0) < cycle - f.time <= timedelta(hours=48)],
        "seen": [[int(h), round(f.wind * KNOTS), f.kind] for h, f in sorted(truth.items()) if 0 < h <= 132],
        "forecasts": {label: g for label, names in SOURCES.items() if (g := given(names))},
        "lat": rounded(y, 2), "lon": rounded(x, 2), "motion": rounded([np.hypot(*track.motion(h)) for h in six], 2), "land": rounded(np.interp(two, path.hours, path.land), 2),
        "at": [int(h) for h in at], "potential": rounded(met.potential), "sea": rounded(met.sea - 273.15), "shear": rounded(met.shear),
        "humidity": rounded(met.humidity, 2), "deficit": rounded(met.deficit, 2), "outflow": rounded(met.outflow, 0),
    }


def run(part: int, parts: int, folder: Path):
    from synoptic_charts import Config
    from synoptic_charts.data.fields import DataFetchError
    from synoptic_charts.tropics import environment

    logging.disable(logging.INFO)
    size = -(-len(CYCLES) // parts)
    mine = CYCLES[part * size : (part + 1) * size]
    if not mine:
        return
    folder.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    files = {}
    for code, address in candidates(mine[0], mine[-1]).items():
        try:
            files[code] = read(address)
        except DataFetchError as error:
            print("SKIPPED", code, error, flush=True)
    print(f"{mine[0]} to {mine[-1]}: {len(files)} storms read in {time.time() - begun:.0f} s", flush=True)
    land, cases = None, []
    for cycle in mine:
        now = [c for c, (_, lines) in files.items() if (f := lines.get((cycle, "CARQ", 0))) and f.wind and f.wind > 17.2]
        if not now:
            continue
        begun = time.time()
        with tempfile.TemporaryDirectory() as cache:
            config = Config(cache_dir=Path(cache))
            try:
                if land is None:
                    whole = environment.fetch_surface("GFS", cycle, 0, config, land=True)
                    land = environment.Grid(whole.lat, whole.lon, {"land": whole.values["land"]})
                air = environment.fetch_many(lambda lead: environment.fetch_around(cycle, lead, config), list(range(0, 121, 12)), 4)
            except Exception as error:  # a missing file must not end the part
                print("NO FIELDS", cycle, type(error).__name__, str(error)[:100], flush=True)
                continue
        for code in now:
            try:
                case = one_case(code, *files[code], cycle, air, land)
            except DataFetchError as error:
                print("LEFT OUT", code, cycle, error, flush=True)
                continue
            if case:
                cases.append(case)
        print(f"{cycle:%Y%m%d%H} {len(now)} storms, fields to {max(air)} h, {time.time() - begun:.0f} s", flush=True)
    (folder / f"cyclones-{part:02d}.json").write_text(json.dumps(cases, separators=(",", ":")))
    print(f"{len(cases)} cases", flush=True)


def join(folder: Path):
    """One table from all parts, and the same in the log for whoever cannot download it."""
    cases = [case for path in sorted(folder.rglob("cyclones-*.json")) for case in json.loads(path.read_text())]
    cases.sort(key=lambda c: (c["time"], c["code"]))
    TABLE.write_bytes(gzip.compress(json.dumps(cases, separators=(",", ":")).encode(), 9, mtime=0))
    archive("cyclones", TABLE)
    print(len(cases), "cases of", len({c["code"] for c in cases}), "storms")


def archive(name: str, path: Path):
    import base64
    import hashlib

    text = base64.b64encode(path.read_bytes()).decode()
    lines = [text[k : k + 3000] for k in range(0, len(text), 3000)]
    for k, line in enumerate(lines):
        print(f"ARCHIVE {name} {k} {line}")
    print(f"ARCHIVE-END {name} {len(lines)} {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
    elif sys.argv[1] == "join":
        join(Path(sys.argv[2]))
    else:
        archive(Path(sys.argv[2]).stem, Path(sys.argv[2]))
