"""The base map must be where things are, and there without a connection."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import synoptic_charts
from synoptic_charts import base


def nearest_km(layer, lat, lon, name="fine", number=None):
    best = np.inf
    for item in base.load(name)[layer]:
        if isinstance(item[0], str):
            if number and item[0] != number:
                continue
            item = item[1]
        x, y = base.degrees(item).T
        # Halfway points too, since straight stretches keep only their ends.
        x, y = np.interp(np.linspace(0, x.size - 1, 8 * x.size), np.arange(x.size), x), np.interp(np.linspace(0, y.size - 1, 8 * y.size), np.arange(y.size), y)
        best = min(best, np.hypot((y - lat) * 111.2, (x - lon) * 111.2 * np.cos(np.radians(lat))).min())
    return best


@pytest.mark.parametrize("layer, lat, lon, number", [
    ("coast", 41.071, -71.857, None),  # Montauk Point
    ("lakes", 42.88, -78.89, None),  # Lake Erie at Buffalo
    ("lakes", 41.89, -87.61, None),  # Lake Michigan at Chicago
    ("states", 41.0, -109.05, None),  # where Colorado, Utah and Wyoming meet
    ("counties", 40.75, -73.73, None),  # Queens and Nassau
    ("interstates", 40.79, -73.79, "495"),  # the Long Island Expressway in Queens
    ("nations", 49.0, -100.0, None),
])
def test_things_are_where_they_are(layer, lat, lon, number):
    assert nearest_km(layer, lat, lon, number=number) < 6


def test_the_wide_map_has_the_great_lakes_and_stays_small():
    for lat, lon in ((43.3, -87.88), (42.88, -78.89), (46.75, -92.05), (43.26, -79.05)):
        assert nearest_km("lakes", lat, lon, "coarse") < 8
    assert sum(len(base.packed(n)) for n in base.NAMES) < 1_000_000


def test_long_straight_borders_bend_with_the_map():
    for name in base.NAMES:
        for layer in ("states", "nations"):
            assert max(np.abs(np.diff(base.degrees(line), axis=0)).max() for line in base.load(name)[layer]) < 0.81


def test_cropping_keeps_whole_lines_that_reach_the_region():
    cut = base.crop("fine", [-74, -72, 40, 41.5])
    assert set(cut) == set(base.load("fine")) and 0 < len(cut["counties"]) < 200
    assert all(line in base.load("fine")["coast"] for line in cut["coast"])
    assert any(number == "95" for number, _ in cut["interstates"])


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_the_browser_puts_lines_where_python_does():
    line = base.load("coarse")["states"][0]
    code = f"""const M = require({json.dumps(str(Path(synoptic_charts.__path__[0]) / "map.js"))});
      const m = Object.create(M.ChartMap.prototype); m.view = M.lambert(M.fit({{extent: [-125, -66, 24, 50], center: -96, parallels: [33, 45]}}));
      m.base = {{coarse: {{states: [{json.dumps(line)}]}}, fine: {{interstates: [["495", {json.dumps(line)}], ["", {json.dumps(line)}]]}}}};
      const l = m.layer("coarse", "states")[0], r = m.layer("fine", "interstates"), out = [];
      for (let i = 0; i < l.path.length; i += 2) out.push(m.view.inverse(l.path[i], l.path[i + 1]));
      console.log(JSON.stringify({{out, box: l.box, numbers: r.map(x => x.number), same: r.every(x => x.path.length === l.path.length)}}));"""
    done = subprocess.run(["node", "-e", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    np.testing.assert_allclose(np.array(got["out"])[:, ::-1], base.degrees(line), atol=1e-3)
    assert got["numbers"] == ["495", ""] and got["same"]
