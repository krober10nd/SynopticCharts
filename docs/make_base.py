"""Remake the base map in synoptic_charts/base from Natural Earth, 1:10 million (public domain).

    python docs/make_base.py [folder of a natural-earth-vector clone]
    python docs/make_base.py [folder] world    # only the world map, for tropical cyclones

Three files: ``coarse`` for all of North America, ``fine`` for the area the maps
can show, and ``world`` (1:50 million). Each layer is a list of lines; a line is whole thousandths of a degree,
longitude then latitude, the first point followed by steps from point to point.
Roads are pairs of a route number and a line.
"""

import collections
import gzip
import json
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent.parent / "synoptic_charts" / "base"
SOURCE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
WIDE, SHOWN = (-172, -48, 16, 67), (-135, -57, 17, 57)  # west, east, south, north


def read(name):
    if len(sys.argv) > 1:
        return (Path(sys.argv[1]) / name).read_bytes()
    return urllib.request.urlopen(SOURCE + name, timeout=300).read()


def shapes(name):
    """(attributes, [points of each part]) of every line or polygon in a shapefile."""
    table, data = read(name + ".dbf"), read(name + ".shp")
    count, head, size = struct.unpack("<IHH", table[4:12])
    fields, at = [], 1
    for k in range(32, head - 1, 32):
        fields.append((table[k : k + 11].split(b"\0")[0].decode().lower(), at, table[k + 16]))
        at += table[k + 16]
    where = 100
    for n in range(count):
        length = struct.unpack(">i", data[where + 4 : where + 8])[0] * 2
        body, where = data[where + 8 : where + 8 + length], where + 8 + length
        row = table[head + n * size : head + (n + 1) * size]
        about = {f: row[a : a + w].decode("utf-8", "replace").strip("\0 ") for f, a, w in fields}
        kind = struct.unpack("<i", body[:4])[0]
        if kind == 1:  # one point
            yield about, []
            continue
        if kind == 0:
            continue
        parts, total = struct.unpack("<ii", body[36:44])
        starts = [*struct.unpack(f"<{parts}i", body[44 : 44 + 4 * parts]), total]
        points = np.frombuffer(body, "<f8", 2 * total, 44 + 4 * parts).reshape(-1, 2)
        yield about, [points[a:b] for a, b in zip(starts, starts[1:])]


def join(lines):
    """Lines that meet end to end, where only two meet, made into one."""
    lines = [np.asarray(line) for line in lines if len(line) > 1]
    name = lambda p: (round(float(p[0]), 5), round(float(p[1]), 5))  # noqa: E731
    ends = collections.defaultdict(list)
    for n, line in enumerate(lines):
        for p in (line[0], line[-1]):
            ends[name(p)].append(n)
    used, out = set(), []

    def follow(line):
        while True:
            free = [n for n in ends[name(line[-1])] if n not in used]
            if len(ends[name(line[-1])]) != 2 or not free:
                return line
            used.add(free[0])
            more = lines[free[0]]
            line = np.concatenate([line, (more if name(more[0]) == name(line[-1]) else more[::-1])[1:]])

    for n, line in enumerate(lines):
        if n not in used:
            used.add(n)
            out.append(follow(follow(line)[::-1]))
    return out


def simplify(points, tolerance):
    """Douglas and Peucker: drop points closer than the tolerance to the line that is left."""
    keep, todo = np.zeros(len(points), bool), [(0, len(points) - 1)]
    keep[[0, -1]] = True
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        along, away = points[b] - points[a], points[a + 1 : b] - points[a]
        length = along @ along
        t = np.clip(away @ along / length, 0, 1) if length else np.zeros(len(away))
        gap = np.hypot(*(away - t[:, None] * along).T)
        k = int(gap.argmax())
        if gap[k] > tolerance:
            keep[a + 1 + k] = True
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return points[keep]


def split(points, longest=0.8):
    """Add points along long stretches: a parallel is a curve on the map, not a straight line."""
    out = [points[:1]]
    for a, b in zip(points, points[1:]):
        n = int(np.ceil(np.abs(b - a).max() / longest))
        out.append(a + (b - a) * np.arange(1, n + 1)[:, None] / n if n else b[None])
    return np.concatenate(out)


def encode(lines, window, tolerance, shortest):
    west, east, south, north = window
    out = []
    for line in lines:
        inside = (line[:, 0] > west) & (line[:, 0] < east) & (line[:, 1] > south) & (line[:, 1] < north)
        edges = np.flatnonzero(np.diff(np.r_[0, inside, 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            part = line[a:b]
            if len(part) < 2 or np.hypot(*np.diff(part, axis=0).T).sum() < shortest:
                continue
            whole = np.rint(split(simplify(part, tolerance)) * 1000).astype(int)
            whole = whole[np.r_[True, np.any(np.diff(whole, axis=0) != 0, axis=1)]]
            if len(whole) > 1:
                out.append(np.concatenate([whole[:1], np.diff(whole, axis=0)]).ravel().tolist())
    return out


def shared(polygons):
    """Edges between two counties of one state. The others are coast or state lines."""
    owners = collections.defaultdict(list)
    for state, rings in polygons:
        for ring in rings:
            points = [tuple(p) for p in np.round(ring, 5).tolist()]
            for a, b in zip(points, points[1:]):
                if a != b:
                    owners[(min(a, b), max(a, b))].append(state)
    return join(np.array(edge) for edge, states in owners.items() if len(states) == 2 and states[0] == states[1])


def area(ring):
    x, y = ring.T
    return abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])) / 2


def write(name, layers):
    text = json.dumps(layers, separators=(",", ":"), ensure_ascii=False).encode()
    (FOLDER / f"{name}.json.gz").write_bytes(gzip.compress(text, 9, mtime=0))
    print(name, len(text) // 1000, "kB,", (FOLDER / f"{name}.json.gz").stat().st_size // 1000, "kB packed",
          {k: len(v) for k, v in layers.items()})


def world():
    everywhere = (-181, 181, -61, 71)
    coast = [line for _, parts in shapes("50m_physical/ne_50m_coastline") for line in parts]
    nations = join(line for _, parts in shapes("50m_cultural/ne_50m_admin_0_boundary_lines_land") for line in parts)
    # Name, latitude and longitude in thousandths, and rank: 0 is the best known.
    cities = sorted(([a["name"], round(float(a["latitude"]) * 1000), round(float(a["longitude"]) * 1000), int(float(a["scalerank"]))]
                     for a, _ in shapes("50m_cultural/ne_50m_populated_places_simple") if abs(float(a["latitude"])) < 60), key=lambda c: c[3])
    write("world", {"coast": encode(coast, everywhere, 0.01, 0.1), "nations": encode(nations, everywhere, 0.02, 0.05), "cities": cities})


def main():
    if "world" in sys.argv[2:]:
        world()
        return
    physical, cultural = "10m_physical/ne_10m_", "10m_cultural/ne_10m_"
    coast = [line for _, parts in shapes(physical + "coastline") for line in parts]
    lakes = [ring for name in ("lakes", "lakes_north_america") for _, rings in shapes(physical + name) for ring in rings]
    rivers = [line for a, parts in shapes(physical + "rivers_lake_centerlines")
              if a["featurecla"] == "River" and float(a["scalerank"]) <= 6 for line in parts]
    nations = join(line for _, parts in shapes(cultural + "admin_0_boundary_lines_land") for line in parts)
    states = join(line for a, parts in shapes(cultural + "admin_1_states_provinces_lines")
                  if a["adm0_a3"] in ("USA", "CAN", "MEX") for line in parts)
    counties = shared((a["region"], rings) for a, rings in shapes(cultural + "admin_2_counties"))
    roads = collections.defaultdict(list)
    for a, parts in shapes(cultural + "roads_north_america"):
        freeway = a["type"] in ("Freeway", "Tollway")
        if a["class"] == "Interstate" or (freeway and a["country"] == "Canada"):
            roads[("Interstate", a["number"])] += parts
        elif a["class"] == "Federal" or freeway:
            roads[("Federal", a["number"])] += parts

    def routes(kind, tolerance):
        return [[number, line] for (k, number), parts in sorted(roads.items()) if k == kind
                for line in encode(join(parts), SHOWN, tolerance, 0.03)]

    files = {
        "coarse": {
            "coast": encode(coast, WIDE, 0.012, 0.15), "lakes": encode([r for r in lakes if area(r) > 0.12], WIDE, 0.012, 0.15),
            "nations": encode(nations, WIDE, 0.012, 0.05), "states": encode(states, WIDE, 0.012, 0.05),
        },
        "fine": {
            "coast": encode(coast, SHOWN, 0.0012, 0.02), "lakes": encode([r for r in lakes if area(r) > 0.002], SHOWN, 0.0012, 0.02),
            "nations": encode(nations, SHOWN, 0.0012, 0.01), "states": encode(states, SHOWN, 0.0012, 0.01),
            "counties": encode(counties, SHOWN, 0.003, 0.01), "rivers": encode(rivers, SHOWN, 0.003, 0.05),
            "interstates": routes("Interstate", 0.002), "highways": routes("Federal", 0.004),
        },
    }
    FOLDER.mkdir(exist_ok=True)
    for name, layers in files.items():
        write(name, layers)
    world()


if __name__ == "__main__":
    main()
