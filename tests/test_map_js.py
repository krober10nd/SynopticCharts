"""The drawing code, run in Node on fields with a known answer."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import synoptic_charts
from synoptic_charts.constants import REGIONS
from synoptic_charts.viewer import LambertMap, projection

SOURCE = Path(synoptic_charts.__path__[0]) / "map.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def node(script, data):
    code = f"const M = require({json.dumps(str(SOURCE))}), D = JSON.parse(require('fs').readFileSync(0));{script}"
    done = subprocess.run(["node", "-e", code], input=json.dumps(data), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def trace(field, levels):
    return node("console.log(JSON.stringify(M.contours(Int16Array.from(D.raw), D.columns, D.rows, D.levels)))",
                {"raw": field.astype(int).ravel().tolist(), "rows": field.shape[0], "columns": field.shape[1], "levels": levels})


def test_projection_matches_python():
    view = LambertMap(REGIONS["CONUS"])
    points = [[25, -120], [40, -96], [49, -67]]
    got = node("const p = M.lambert(D.p); console.log(JSON.stringify(D.points.map(q => [p.forward(...q), p.inverse(...p.forward(...q))])))",
               {"p": projection(view), "points": points})
    for (lat, lon), (xy, back) in zip(points, got):
        x, y = view.forward(lat, lon)
        np.testing.assert_allclose(xy, [x, 1 - y], atol=1e-9)
        np.testing.assert_allclose(back, [lat, lon], atol=1e-9)


@pytest.mark.parametrize("name", list(REGIONS))
def test_a_region_is_fitted_as_in_python(name):
    region = REGIONS[name]
    p = region["projection_params"]
    got = node("console.log(JSON.stringify(M.fit(D)))", {"extent": region["extent"], "center": p["central_longitude"],
                                                         "parallels": p["standard_parallels"]})
    assert got == pytest.approx(projection(LambertMap(region)), rel=1e-9)


def test_a_cone_gives_closed_circles():
    y, x = np.mgrid[0:61, 0:81]
    distance = np.hypot(x - 40, y - 30) * 100
    for lines, radius in zip(trace(distance, [500.5, 1500.5, 2500.5]), (5, 15, 25)):
        assert len(lines) == 1
        line = np.reshape(lines[0], (-1, 2))
        np.testing.assert_allclose(np.hypot(line[:, 0] - 40, line[:, 1] - 30), radius, atol=0.15)
        np.testing.assert_allclose(line[0], line[-1])
        assert np.hypot(*np.diff(line, axis=0).T).max() < 1.5


def test_lines_stop_at_missing_data():
    field = np.tile(np.arange(40) * 100, (30, 1))
    field[10:20, 15:25] = -32768
    (lines,) = trace(field, [2050.5])
    assert len(lines) == 2
    rows = [np.reshape(line, (-1, 2))[:, 1] for line in lines]
    assert all(r.max() <= 9 or r.min() >= 20 for r in rows)


def test_a_saddle_does_not_cross():
    y, x = np.mgrid[0:21, 0:21]
    (lines,) = trace((x - 10.3) * (y - 9.7) * 50, [0.5])
    points = np.concatenate([np.reshape(line, (-1, 2)) for line in lines])
    assert len(lines) == 2 and len(points) > 30


def test_the_less_sure_the_paler():
    washed = node("console.log(JSON.stringify(D.map(M.veiled)))", [0, 10, 30, 50, 70, 90, 100])
    assert washed == sorted(washed, reverse=True) and washed[-1] == 0 and washed[-2] == 0
    assert 0.6 < washed[0] <= 0.8  # even the least sure can still be seen
